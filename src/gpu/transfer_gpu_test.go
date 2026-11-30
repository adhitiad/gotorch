//go:build gotorch_gpu

package gpu_test

import (
	"context"
	"errors"
	"reflect"
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/gpu"
	"github.com/adhitiad/gotorch/src/tensor"
)

func newTransferer(t *testing.T, config gpu.Config) *gpu.Transferer {
	t.Helper()
	transferer, err := gpu.NewTransferer(context.Background(), config)
	if err != nil {
		t.Fatal(err)
	}
	return transferer
}

func TestToDeviceToHostRoundTrip(t *testing.T) {
	config := testConfig()
	transferer := newTransferer(t, config)
	source, err := tensor.From([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer source.Close()

	buffer, receipt, err := transferer.ToDevice(context.Background(), source)
	if err != nil {
		t.Fatal(err)
	}
	if buffer == nil {
		t.Fatal("host-to-device returned no buffer")
	}
	defer buffer.Close()
	if receipt.FallbackUsed {
		t.Fatal("fallback must not be used implicitly")
	}
	if !receipt.Effective.Placement.Device.Equal(config.Device) {
		t.Fatalf("effective placement = %s", receipt.Effective.Placement)
	}
	if !buffer.Descriptor().Placement.Device.Equal(config.Device) {
		t.Fatalf("buffer placement = %s", buffer.Placement())
	}
	usage := transferer.Usage()
	if usage.Buffers != 1 || usage.Bytes != buffer.Bytes() || usage.Operations != 0 {
		t.Fatalf("usage = %+v", usage)
	}

	restored, receipt, err := transferer.ToHost(context.Background(), buffer)
	if err != nil {
		t.Fatal(err)
	}
	defer restored.Close()
	if receipt.FallbackUsed || !receipt.Effective.Placement.Device.Equal(gpu.HostDevice) {
		t.Fatalf("device-to-host receipt = %+v", receipt)
	}
	values, err := tensor.Read[float64](restored)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(values, []float64{1, 2, 3, 4, 5, 6}) {
		t.Fatalf("restored values = %v", values)
	}
	if usage := transferer.Usage(); usage.Buffers != 1 || usage.Operations != 0 {
		t.Fatalf("usage after read = %+v", usage)
	}
}

func TestCloseReleasesBudgetAndIsIdempotent(t *testing.T) {
	transferer := newTransferer(t, testConfig())
	source, err := tensor.From([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer source.Close()

	buffer, _, err := transferer.ToDevice(context.Background(), source)
	if err != nil {
		t.Fatal(err)
	}
	if err := buffer.Close(); err != nil {
		t.Fatal(err)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("second close: %v", err)
	}
	if usage := transferer.Usage(); usage != (accelerator.ResourceUsage{}) {
		t.Fatalf("usage after close = %+v", usage)
	}
	if _, _, err := transferer.ToHost(context.Background(), buffer); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("closed buffer read error = %v", err)
	}
}

func TestToDeviceExplicitFallbackCopiesNoBytes(t *testing.T) {
	config := testConfig()
	config.Transfer.Fallback = accelerator.FallbackPureGo
	transferer := newTransferer(t, config)
	source, err := tensor.From([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer source.Close()

	buffer, receipt, err := transferer.ToDevice(context.Background(), source)
	if err != nil {
		t.Fatal(err)
	}
	if buffer != nil {
		t.Fatal("Pure Go fallback must not create a device buffer")
	}
	if !receipt.FallbackUsed || !receipt.Effective.Placement.Device.Equal(gpu.HostDevice) {
		t.Fatalf("fallback receipt = %+v", receipt)
	}
	if usage := transferer.Usage(); usage != (accelerator.ResourceUsage{}) {
		t.Fatalf("usage after fallback = %+v", usage)
	}
}

func TestTransferRejectsLimitsCancellationAndForeignBuffers(t *testing.T) {
	config := testConfig()
	config.Transfer.Limits.MaxBytes = 32
	limited := newTransferer(t, config)
	source, err := tensor.From([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer source.Close()
	if _, _, err := limited.ToDevice(context.Background(), source); !errors.Is(err, accelerator.ErrAllocationLimit) {
		t.Fatalf("limit error = %v", err)
	}

	canceled, cancel := context.WithCancel(context.Background())
	cancel()
	transferer := newTransferer(t, testConfig())
	if _, _, err := transferer.ToDevice(canceled, source); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled transfer error = %v", err)
	}

	buffer, _, err := transferer.ToDevice(context.Background(), source)
	if err != nil {
		t.Fatal(err)
	}
	defer buffer.Close()
	other := newTransferer(t, testConfig())
	if _, _, err := other.ToHost(context.Background(), buffer); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("foreign buffer error = %v", err)
	}
}
