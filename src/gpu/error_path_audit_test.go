package gpu_test

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/gpu"
)

func testGpuConfig() gpu.Config {
	config := gpu.DefaultConfig()
	config.Enabled = true
	config.Device = accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:0"}
	return config
}

// TestGpuNewTransfererNilContext memastikan NewTransferer menolak konteks nol
// sebelum melakukan discovery.
func TestGpuNewTransfererNilContext(t *testing.T) {
	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
	if _, err := gpu.NewTransferer(nil, testGpuConfig()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil context: %v", err)
	}
}

// TestGpuNewTransfererInvalidConfig memastikan NewTransferer menolak konfigurasi
// tidak valid sebelum discovery.
func TestGpuNewTransfererInvalidConfig(t *testing.T) {
	if _, err := gpu.NewTransferer(context.Background(), gpu.Config{}); err == nil {
		t.Fatal("zero config: expected error")
	}
	wrongKind := testGpuConfig()
	wrongKind.Device = gpu.HostDevice
	if _, err := gpu.NewTransferer(context.Background(), wrongKind); err == nil {
		t.Fatal("wrong device kind: expected error")
	}
}

// TestGpuNewTransfererNoGPUDevice memastikan NewTransferer mengembalikan
// ErrUnsupportedBackend saat tidak ada GPU tersedia (build tag tidak aktif).
func TestGpuNewTransfererNoGPUDevice(t *testing.T) {
	cfg := testGpuConfig()
	result, discoverErr := gpu.Discover(context.Background(), cfg)
	if discoverErr == nil && len(result.Backends) > 0 {
		t.Skip("build tag gotorch_gpu aktif; discovery mengembalikan backend")
	}
	_, err := gpu.NewTransferer(context.Background(), cfg)
	if err == nil {
		t.Fatal("expected error when no GPU device available")
	}
	if !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("no GPU: %v, want ErrUnsupportedBackend", err)
	}
}

// TestGpuTransfererNilReceiver memastikan metode Transferer pada receiver nol
// tidak panik dan mengembalikan nilai nol.
func TestGpuTransfererNilReceiver(t *testing.T) {
	var tr *gpu.Transferer
	if d := tr.Device(); d.Kind != accelerator.DeviceKind(0) {
		t.Fatalf("nil Device = %v, want zero", d)
	}
	if u := tr.Usage(); u.Bytes != 0 || u.Buffers != 0 || u.Operations != 0 {
		t.Fatalf("nil Usage = %v, want zero", u)
	}
}

// TestGpuCopyCheckedPanjangSalah dan TestGpuCopyCheckedKonteksDibatalkan
// dipindahkan ke uji internal package gpu (copyChecked tidak diekspor).

// TestGpuDiscoverNilContext memastikan Discover menolak konteks nol.
func TestGpuDiscoverNilContext(t *testing.T) {
	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
	if _, err := gpu.Discover(nil, testGpuConfig()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil context: %v", err)
	}
}

// TestGpuDiscoverKonteksDibatalkan memastikan Discover menghormasi pembatalan.
func TestGpuDiscoverKonteksDibatalkan(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := gpu.Discover(ctx, testGpuConfig()); err == nil {
		t.Fatal("canceled context: expected error")
	}
}

// TestGpuSelectNilRequest memastikan Select menolak request nol.
func TestGpuSelectNilRequest(t *testing.T) {
	var req accelerator.Request
	if _, err := gpu.Select(context.Background(), testGpuConfig(), req); err == nil {
		t.Fatal("nil request: expected error")
	}
}

// TestGpuSelectNonGPUKind memastiman Select menolak perangkat bukan GPU.
func TestGpuSelectNonGPUKind(t *testing.T) {
	req := accelerator.Request{Device: accelerator.Device{Kind: accelerator.DeviceKindCPU}}
	if _, err := gpu.Select(context.Background(), testGpuConfig(), req); err == nil {
		t.Fatal("non-GPU kind: expected error")
	}
}

// TestGpuConfigValidateEdgeCases memastikan Config.Validate menangani edge case
// batas timeout dan capability invalid.
func TestGpuConfigValidateEdgeCases(t *testing.T) {
	// Timeout nol.
	config := testGpuConfig()
	config.Transfer.Timeout = 0
	if err := config.Validate(); err == nil {
		t.Fatal("zero timeout: expected error")
	}
	// Timeout melebihi batas maksimum (15 menit).
	config = testGpuConfig()
	config.Transfer.Timeout = time.Hour
	if err := config.Validate(); err == nil {
		t.Fatal("excessive timeout: expected error")
	}
	// Capability invalid.
	config = testGpuConfig()
	config.Capabilities = accelerator.Capabilities(999)
	if err := config.Validate(); err == nil {
		t.Fatal("invalid capabilities: expected error")
	}
}
