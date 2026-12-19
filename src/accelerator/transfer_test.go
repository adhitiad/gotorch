package accelerator_test

import (
	"context"
	"fmt"
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
)

type stubTransferer struct {
	receipt accelerator.Receipt
	err     error
	calls   int
}

func (s *stubTransferer) Transfer(_ context.Context, _ accelerator.TransferRequest) (accelerator.Receipt, error) {
	s.calls++
	return s.receipt, s.err
}

func secondGPUDevice() accelerator.Device {
	return accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:1"}
}

func secondDeviceBuffer(bytes int64) accelerator.BufferDescriptor {
	return accelerator.BufferDescriptor{
		Placement: accelerator.Placement{Device: secondGPUDevice(), Kind: accelerator.PlacementDevice},
		Ownership: accelerator.OwnershipAdapter,
		Bytes:     bytes,
	}
}

func hostToDeviceRequest(bytes int64, fallback accelerator.Fallback) accelerator.TransferRequest {
	return accelerator.TransferRequest{
		Kind:        accelerator.HostToDevice,
		Source:      hostBuffer(bytes),
		Destination: deviceBuffer(bytes),
		Fallback:    fallback,
	}
}

func TestTransferKindAndFallbackStrings(t *testing.T) {
	kinds := map[accelerator.TransferKind]string{
		accelerator.HostToDevice:   "host-to-device",
		accelerator.DeviceToHost:   "device-to-host",
		accelerator.DeviceToDevice: "device-to-device",
	}
	for kind, name := range kinds {
		if !kind.Valid() || kind.String() != name {
			t.Errorf("TransferKind(%d) = %q, want %q", kind, kind.String(), name)
		}
	}
	if accelerator.TransferInvalid.Valid() || accelerator.TransferInvalid.String() != "invalid" {
		t.Fatal("invalid transfer kind must be reported as invalid")
	}
	if accelerator.FallbackNone.String() != "none" || accelerator.FallbackPureGo.String() != "pure-go" {
		t.Fatal("fallback String() values are unstable")
	}
	if !accelerator.FallbackNone.Valid() || !accelerator.FallbackPureGo.Valid() || accelerator.Fallback(9).Valid() {
		t.Fatal("fallback Valid() reported an undeclared value")
	}
}

func TestTransferRequestValidation(t *testing.T) {
	valid := []accelerator.TransferRequest{
		hostToDeviceRequest(64, accelerator.FallbackNone),
		hostToDeviceRequest(64, accelerator.FallbackPureGo),
		{
			Kind:        accelerator.HostToDevice,
			Source:      pinnedHostBuffer(64),
			Destination: deviceBuffer(64),
		},
		{
			Kind:        accelerator.DeviceToHost,
			Source:      deviceBuffer(64),
			Destination: hostBuffer(64),
		},
		{
			Kind:        accelerator.DeviceToHost,
			Source:      deviceBuffer(64),
			Destination: pinnedHostBuffer(64),
		},
		{
			Kind:        accelerator.DeviceToDevice,
			Source:      deviceBuffer(64),
			Destination: secondDeviceBuffer(64),
		},
	}
	for _, request := range valid {
		if err := request.Validate(); err != nil {
			t.Errorf("Validate(%s) = %v, want nil", request.Kind, err)
		}
	}

	invalid := []accelerator.TransferRequest{
		{},
		{
			Kind:        accelerator.HostToDevice,
			Source:      hostBuffer(32),
			Destination: deviceBuffer(64),
		},
		{
			Kind:        accelerator.HostToDevice,
			Source:      deviceBuffer(64),
			Destination: hostBuffer(64),
		},
		{
			Kind:        accelerator.DeviceToHost,
			Source:      hostBuffer(64),
			Destination: deviceBuffer(64),
		},
		{
			Kind:        accelerator.DeviceToDevice,
			Source:      hostBuffer(64),
			Destination: secondDeviceBuffer(64),
		},
		{
			Kind:        accelerator.DeviceToHost,
			Source:      deviceBuffer(64),
			Destination: hostBuffer(64),
			Fallback:    accelerator.FallbackPureGo,
		},
		{
			Kind:        accelerator.HostToDevice,
			Source:      pinnedHostBuffer(64),
			Destination: deviceBuffer(64),
			Fallback:    accelerator.FallbackPureGo,
		},
		hostToDeviceRequest(64, accelerator.Fallback(9)),
	}
	for _, request := range invalid {
		wantError(t, request.Validate(), errs.ErrInvalidArgument)
	}
}

func TestReceiptValidation(t *testing.T) {
	directRequest := hostToDeviceRequest(32, accelerator.FallbackNone)
	direct := accelerator.Receipt{Effective: deviceBuffer(32), Bytes: 32}
	if err := direct.ValidateFor(directRequest); err != nil {
		t.Fatalf("direct receipt rejected: %v", err)
	}

	fallbackRequest := hostToDeviceRequest(32, accelerator.FallbackPureGo)
	fallback := accelerator.Receipt{Effective: hostBuffer(32), Bytes: 32, FallbackUsed: true}
	if err := fallback.ValidateFor(fallbackRequest); err != nil {
		t.Fatalf("fallback receipt rejected: %v", err)
	}

	invalid := []struct {
		name    string
		receipt accelerator.Receipt
		request accelerator.TransferRequest
		target  error
	}{
		{
			name:    "inconsistent bytes",
			receipt: accelerator.Receipt{Effective: deviceBuffer(16), Bytes: 32},
			request: directRequest,
			target:  errs.ErrInvalidArgument,
		},
		{
			name:    "fallback to device",
			receipt: accelerator.Receipt{Effective: deviceBuffer(32), Bytes: 32, FallbackUsed: true},
			request: fallbackRequest,
			target:  errs.ErrInvalidState,
		},
		{
			name:    "fallback not permitted",
			receipt: fallback,
			request: directRequest,
			target:  errs.ErrUnsupportedOperation,
		},
		{
			name: "fallback changed host buffer",
			receipt: accelerator.Receipt{
				Effective: accelerator.BufferDescriptor{
					Placement: accelerator.Placement{
						Device: accelerator.Device{Kind: accelerator.DeviceKindCPU, ID: "cpu:1"},
						Kind:   accelerator.PlacementHost,
					},
					Ownership: accelerator.OwnershipCaller,
					Bytes:     32,
				},
				Bytes:        32,
				FallbackUsed: true,
			},
			request: fallbackRequest,
			target:  errs.ErrInvalidState,
		},
		{
			name:    "direct receipt changed device",
			receipt: accelerator.Receipt{Effective: secondDeviceBuffer(32), Bytes: 32},
			request: directRequest,
			target:  errs.ErrInvalidState,
		},
		{
			name:    "receipt byte count differs from request",
			receipt: accelerator.Receipt{Effective: deviceBuffer(16), Bytes: 16},
			request: directRequest,
			target:  errs.ErrInvalidArgument,
		},
	}
	for _, test := range invalid {
		t.Run(test.name, func(t *testing.T) {
			wantError(t, test.receipt.ValidateFor(test.request), test.target)
		})
	}
}

func TestPureGoFallbackReceipt(t *testing.T) {
	request := hostToDeviceRequest(48, accelerator.FallbackPureGo)
	receipt, err := accelerator.PureGoFallbackReceipt(request)
	if err != nil {
		t.Fatal(err)
	}
	if !receipt.FallbackUsed || receipt.Effective != request.Source || receipt.Bytes != request.Source.Bytes {
		t.Fatalf("unexpected fallback receipt: %+v", receipt)
	}

	_, err = accelerator.PureGoFallbackReceipt(hostToDeviceRequest(48, accelerator.FallbackNone))
	wantError(t, err, errs.ErrUnsupportedOperation)

	deviceToHost := accelerator.TransferRequest{
		Kind:        accelerator.DeviceToHost,
		Source:      deviceBuffer(48),
		Destination: hostBuffer(48),
		Fallback:    accelerator.FallbackPureGo,
	}
	_, err = accelerator.PureGoFallbackReceipt(deviceToHost)
	wantError(t, err, errs.ErrInvalidArgument)

	_, err = accelerator.PureGoFallbackReceipt(accelerator.TransferRequest{})
	wantError(t, err, errs.ErrInvalidArgument)
}

func TestExecuteTransfer(t *testing.T) {
	request := hostToDeviceRequest(24, accelerator.FallbackNone)
	want := accelerator.Receipt{Effective: deviceBuffer(24), Bytes: 24}
	transferer := &stubTransferer{receipt: want}
	got, err := accelerator.ExecuteTransfer(context.Background(), transferer, request)
	if err != nil {
		t.Fatal(err)
	}
	if got != want || transferer.calls != 1 {
		t.Fatalf("ExecuteTransfer() = %+v, calls = %d", got, transferer.calls)
	}

	invalidTransferer := &stubTransferer{receipt: want}
	_, err = accelerator.ExecuteTransfer(context.Background(), invalidTransferer, accelerator.TransferRequest{})
	wantError(t, err, errs.ErrInvalidArgument)
	if invalidTransferer.calls != 0 {
		t.Fatalf("adapter called for invalid request: %d", invalidTransferer.calls)
	}

	var nilTransferer *stubTransferer
	_, err = accelerator.ExecuteTransfer(context.Background(), nilTransferer, request)
	wantError(t, err, errs.ErrInvalidArgument)

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	canceledTransferer := &stubTransferer{receipt: want}
	_, err = accelerator.ExecuteTransfer(ctx, canceledTransferer, request)
	wantError(t, err, context.Canceled)
	if canceledTransferer.calls != 0 {
		t.Fatalf("adapter called after cancellation: %d", canceledTransferer.calls)
	}

	failedTransferer := &stubTransferer{err: fmt.Errorf("adapter: %w", errs.ErrUnsupportedBackend)}
	_, err = accelerator.ExecuteTransfer(context.Background(), failedTransferer, request)
	wantError(t, err, errs.ErrUnsupportedBackend)

	badReceiptTransferer := &stubTransferer{receipt: accelerator.Receipt{Effective: hostBuffer(24), Bytes: 24}}
	_, err = accelerator.ExecuteTransfer(context.Background(), badReceiptTransferer, request)
	wantError(t, err, errs.ErrInvalidState)
}
