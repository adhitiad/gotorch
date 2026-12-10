package gpu

import (
	"context"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

const (
	hostToDeviceOperation = "host-to-device"
	deviceToHostOperation = "device-to-host"
	copyChunkBytes        = 1 << 20
)

// Transferer owns one bounded budget for one explicitly configured GPU device.
// It is created only after discovery succeeds under the opt-in build tag.
type Transferer struct {
	config Config
	budget *accelerator.Budget
}

// NewTransferer validates the config and proves the opt-in path with a
// discovery pass before creating an instance-local resource budget.
func NewTransferer(ctx context.Context, config Config) (*Transferer, error) {
	if isNilValue(ctx) {
		return nil, fmt.Errorf("%w: context is required", errs.ErrInvalidArgument)
	}
	if err := config.Validate(); err != nil {
		return nil, err
	}
	result, err := Discover(ctx, config)
	if err != nil {
		return nil, err
	}
	if !hasGPUDevice(result) {
		return nil, fmt.Errorf("%w: gpu device %s is not available", errs.ErrUnsupportedBackend, config.Device)
	}
	budget, err := accelerator.NewBudget(config.Transfer.Limits)
	if err != nil {
		return nil, err
	}
	return &Transferer{config: config, budget: budget}, nil
}

func hasGPUDevice(result accelerator.DiscoveryResult) bool {
	for _, backend := range result.Backends {
		if len(backend.Devices) > 0 {
			return true
		}
	}
	return false
}

// Device returns the explicit GPU device bound to this transferer.
func (t *Transferer) Device() accelerator.Device {
	if t == nil {
		return accelerator.Device{}
	}
	return t.config.Device
}

// Usage returns a snapshot of the transferer's resource usage.
func (t *Transferer) Usage() accelerator.ResourceUsage {
	if t == nil {
		return accelerator.ResourceUsage{}
	}
	return t.budget.Usage()
}

func (t *Transferer) begin(ctx context.Context) (context.Context, context.CancelFunc, error) {
	if t == nil {
		return nil, nil, errs.ErrInvalidArgument
	}
	if isNilValue(ctx) {
		return nil, nil, fmt.Errorf("%w: context is required", errs.ErrInvalidArgument)
	}
	return accelerator.BeginOperation(ctx, accelerator.OperationPolicy{
		Limits:  t.config.Transfer.Limits,
		Timeout: t.config.Transfer.Timeout,
	})
}

func (t *Transferer) hostBuffer(bytes int64) accelerator.BufferDescriptor {
	return accelerator.BufferDescriptor{
		Placement: accelerator.Placement{Device: HostDevice, Kind: accelerator.PlacementHost},
		Ownership: accelerator.OwnershipCaller,
		Bytes:     bytes,
	}
}

func (t *Transferer) deviceBuffer(bytes int64) accelerator.BufferDescriptor {
	return accelerator.BufferDescriptor{
		Placement: accelerator.Placement{Device: t.config.Device, Kind: accelerator.PlacementDevice},
		Ownership: accelerator.OwnershipAdapter,
		Bytes:     bytes,
	}
}

// ToDevice serializes a host tensor into a bounded adapter-owned DeviceTensor.
// With FallbackPureGo it copies nothing and returns a nil buffer with a fallback
// receipt; callers must then stay on the Pure Go reference path.
func (t *Transferer) ToDevice(ctx context.Context, source *tensor.Tensor) (*DeviceTensor, accelerator.Receipt, error) {
	if t == nil || source == nil {
		return nil, accelerator.Receipt{}, errs.ErrInvalidArgument
	}
	bounded, cancel, err := t.begin(ctx)
	if err != nil {
		return nil, accelerator.Receipt{}, err
	}
	defer cancel()

	payload, err := source.MarshalBinary()
	if err != nil {
		return nil, accelerator.Receipt{}, fmt.Errorf("serialize host tensor: %w", err)
	}
	if err := bounded.Err(); err != nil {
		return nil, accelerator.Receipt{}, err
	}
	bytes := int64(len(payload))
	if bytes > t.config.Transfer.Limits.MaxBytes {
		return nil, accelerator.Receipt{}, fmt.Errorf("%w: transfer bytes %d", accelerator.ErrAllocationLimit, bytes)
	}

	adapter := &hostToDeviceAdapter{transferer: t, payload: payload}
	request := accelerator.TransferRequest{
		Kind:        accelerator.HostToDevice,
		Source:      t.hostBuffer(bytes),
		Destination: t.deviceBuffer(bytes),
		Fallback:    t.config.Transfer.Fallback,
	}
	receipt, err := accelerator.ExecuteTransfer(bounded, adapter, request)
	if err != nil {
		if adapter.created != nil {
			_ = adapter.created.Close()
		}
		return nil, receipt, err
	}
	if adapter.created == nil {
		return nil, receipt, nil
	}
	return adapter.created, receipt, nil
}

// ToHost copies a DeviceTensor into a newly owned caller tensor. The source
// buffer remains owned by the caller of this method and is not closed here.
func (t *Transferer) ToHost(ctx context.Context, buffer *DeviceTensor) (*tensor.Tensor, accelerator.Receipt, error) {
	if t == nil || buffer == nil {
		return nil, accelerator.Receipt{}, errs.ErrInvalidArgument
	}
	if buffer.owner != t {
		return nil, accelerator.Receipt{}, fmt.Errorf("%w: gpu buffer belongs to another transferer", errs.ErrInvalidArgument)
	}
	descriptor := buffer.Descriptor()
	if err := descriptor.Validate(); err != nil {
		return nil, accelerator.Receipt{}, err
	}
	if !descriptor.Placement.Device.Equal(t.config.Device) {
		return nil, accelerator.Receipt{}, fmt.Errorf("%w: gpu buffer device %s", errs.ErrInvalidArgument, descriptor.Placement.Device)
	}

	bounded, cancel, err := t.begin(ctx)
	if err != nil {
		return nil, accelerator.Receipt{}, err
	}
	defer cancel()

	adapter := &deviceToHostAdapter{transferer: t, buffer: buffer}
	request := accelerator.TransferRequest{
		Kind:        accelerator.DeviceToHost,
		Source:      descriptor,
		Destination: t.hostBuffer(descriptor.Bytes),
		Fallback:    accelerator.FallbackNone,
	}
	receipt, err := accelerator.ExecuteTransfer(bounded, adapter, request)
	if err != nil {
		if adapter.created != nil {
			_ = adapter.created.Close()
		}
		return nil, receipt, err
	}
	if adapter.created == nil {
		return nil, receipt, nil
	}
	return adapter.created, receipt, nil
}

// AllocateDeviceBuffer creates a device buffer for raw element data (no
// serialization header). This is intended for kernel operations that need
// direct access to element bytes. The caller owns the buffer and must Close it.
func (t *Transferer) AllocateDeviceBuffer(ctx context.Context, dt dtype.DType, numel int64) (*DeviceTensor, accelerator.Receipt, error) {
	if t == nil {
		return nil, accelerator.Receipt{}, errs.ErrInvalidArgument
	}
	if numel <= 0 {
		return nil, accelerator.Receipt{}, fmt.Errorf("%w: numel must be positive", errs.ErrInvalidArgument)
	}
	if isNilValue(ctx) {
		return nil, accelerator.Receipt{}, fmt.Errorf("%w: context is required", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, accelerator.Receipt{}, err
	}
	width, err := dt.Size()
	if err != nil {
		return nil, accelerator.Receipt{}, err
	}
	if width > 0 && numel > math.MaxInt64/width {
		return nil, accelerator.Receipt{}, fmt.Errorf("%w: allocation numel %d x width %d overflows", accelerator.ErrAllocationLimit, numel, width)
	}
	bytes := numel * width
	if bytes > t.config.Transfer.Limits.MaxBytes {
		return nil, accelerator.Receipt{}, fmt.Errorf("%w: allocation bytes %d", accelerator.ErrAllocationLimit, bytes)
	}

	operation := accelerator.ResourceRequest{Operations: 1}
	if err := t.budget.Reserve(operation); err != nil {
		return nil, accelerator.Receipt{}, t.resourceError("allocate", accelerator.TransferRequest{}, err)
	}
	defer func() { _ = t.budget.Release(operation) }()

	bufferReservation := accelerator.ResourceRequest{Bytes: bytes, Buffers: 1}
	if err := t.budget.Reserve(bufferReservation); err != nil {
		return nil, accelerator.Receipt{}, t.resourceError("allocate", accelerator.TransferRequest{}, err)
	}

	descriptor := accelerator.BufferDescriptor{
		Placement: accelerator.Placement{Device: t.config.Device, Kind: accelerator.PlacementDevice},
		Ownership: accelerator.OwnershipAdapter,
		Bytes:     bytes,
	}
	buffer := &DeviceTensor{
		descriptor:  descriptor,
		reservation: bufferReservation,
		owner:       t,
		alloc:       &deviceTensorAlloc{data: make([]byte, bytes)},
	}
	return buffer, accelerator.Receipt{Effective: descriptor, Bytes: bytes}, nil
}

// WriteDeviceBuffer writes raw element data (no serialization header) to a new device buffer.
// This is intended for kernel operations that need direct access to element bytes.
// The caller owns the buffer and must Close it.
func (t *Transferer) WriteDeviceBuffer(ctx context.Context, dt dtype.DType, data []byte) (*DeviceTensor, accelerator.Receipt, error) {
	if t == nil {
		return nil, accelerator.Receipt{}, errs.ErrInvalidArgument
	}
	if isNilValue(ctx) {
		return nil, accelerator.Receipt{}, fmt.Errorf("%w: context is required", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, accelerator.Receipt{}, err
	}
	if len(data) == 0 {
		return nil, accelerator.Receipt{}, fmt.Errorf("%w: data must not be empty", errs.ErrInvalidArgument)
	}
	bytes := int64(len(data))
	if bytes > t.config.Transfer.Limits.MaxBytes {
		return nil, accelerator.Receipt{}, fmt.Errorf("%w: data bytes %d", accelerator.ErrAllocationLimit, bytes)
	}

	operation := accelerator.ResourceRequest{Operations: 1}
	if err := t.budget.Reserve(operation); err != nil {
		return nil, accelerator.Receipt{}, t.resourceError("write", accelerator.TransferRequest{}, err)
	}
	defer func() { _ = t.budget.Release(operation) }()

	bufferReservation := accelerator.ResourceRequest{Bytes: bytes, Buffers: 1}
	if err := t.budget.Reserve(bufferReservation); err != nil {
		return nil, accelerator.Receipt{}, t.resourceError("write", accelerator.TransferRequest{}, err)
	}

	descriptor := accelerator.BufferDescriptor{
		Placement: accelerator.Placement{Device: t.config.Device, Kind: accelerator.PlacementDevice},
		Ownership: accelerator.OwnershipAdapter,
		Bytes:     bytes,
	}
	buffer := &DeviceTensor{
		descriptor:  descriptor,
		reservation: bufferReservation,
		owner:       t,
		alloc:       &deviceTensorAlloc{data: make([]byte, bytes)},
	}
	if err := copyChecked(ctx, buffer.alloc.data, data); err != nil {
		_ = buffer.Close()
		return nil, accelerator.Receipt{}, err
	}
	return buffer, accelerator.Receipt{Effective: descriptor, Bytes: bytes}, nil
}

type hostToDeviceAdapter struct {
	transferer *Transferer
	payload    []byte
	created    *DeviceTensor
}

func (a *hostToDeviceAdapter) Transfer(ctx context.Context, request accelerator.TransferRequest) (accelerator.Receipt, error) {
	if request.Fallback == accelerator.FallbackPureGo {
		return accelerator.PureGoFallbackReceipt(request)
	}
	if isNilValue(ctx) {
		return accelerator.Receipt{}, fmt.Errorf("%w: context is required", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return accelerator.Receipt{}, err
	}
	if request.Source.Bytes != int64(len(a.payload)) {
		return accelerator.Receipt{}, fmt.Errorf("%w: source bytes %d, payload bytes %d",
			errs.ErrInvalidArgument, request.Source.Bytes, len(a.payload))
	}

	operation := accelerator.ResourceRequest{Operations: 1}
	if err := a.transferer.budget.Reserve(operation); err != nil {
		return accelerator.Receipt{}, a.transferer.resourceError(hostToDeviceOperation, request, err)
	}
	defer func() { _ = a.transferer.budget.Release(operation) }()

	bufferReservation := accelerator.ResourceRequest{Bytes: request.Destination.Bytes, Buffers: 1}
	if err := a.transferer.budget.Reserve(bufferReservation); err != nil {
		return accelerator.Receipt{}, a.transferer.resourceError(hostToDeviceOperation, request, err)
	}
	buffer := &DeviceTensor{
		descriptor:  request.Destination,
		reservation: bufferReservation,
		owner:       a.transferer,
		alloc:       &deviceTensorAlloc{data: make([]byte, len(a.payload))},
	}
	if err := copyChecked(ctx, buffer.alloc.data, a.payload); err != nil {
		_ = buffer.Close()
		return accelerator.Receipt{}, err
	}
	a.created = buffer
	return accelerator.Receipt{Effective: request.Destination, Bytes: request.Destination.Bytes}, nil
}

type deviceToHostAdapter struct {
	transferer *Transferer
	buffer     *DeviceTensor
	created    *tensor.Tensor
}

func (a *deviceToHostAdapter) Transfer(ctx context.Context, request accelerator.TransferRequest) (accelerator.Receipt, error) {
	if isNilValue(ctx) {
		return accelerator.Receipt{}, fmt.Errorf("%w: context is required", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return accelerator.Receipt{}, err
	}
	descriptor := a.buffer.Descriptor()
	if request.Source != descriptor || request.Destination.Bytes != descriptor.Bytes {
		return accelerator.Receipt{}, fmt.Errorf("%w: device-to-host request does not match buffer", errs.ErrInvalidState)
	}
	operation := accelerator.ResourceRequest{Operations: 1}
	if err := a.transferer.budget.Reserve(operation); err != nil {
		return accelerator.Receipt{}, a.transferer.resourceError(deviceToHostOperation, request, err)
	}
	defer func() { _ = a.transferer.budget.Release(operation) }()

	data, err := a.buffer.snapshotBytes(ctx)
	if err != nil {
		return accelerator.Receipt{}, err
	}
	var restored tensor.Tensor
	if err := restored.UnmarshalBinary(data); err != nil {
		return accelerator.Receipt{}, fmt.Errorf("restore device tensor: %w", err)
	}
	a.created = &restored
	return accelerator.Receipt{Effective: request.Destination, Bytes: request.Destination.Bytes}, nil
}

func (t *Transferer) resourceError(operation string, request accelerator.TransferRequest, cause error) error {
	err := accelerator.NewOperationError(
		accelerator.ErrorClassResourceExhausted,
		BackendName,
		request.Destination.Placement.Device,
		operation,
		cause,
	)
	if err != nil {
		return err
	}
	return err
}

func copyChecked(ctx context.Context, dst, src []byte) error {
	if len(dst) != len(src) {
		return fmt.Errorf("%w: copy length mismatch", errs.ErrInvalidState)
	}
	for offset := 0; offset < len(src); {
		if err := ctx.Err(); err != nil {
			return err
		}
		end := offset + copyChunkBytes
		if end > len(src) {
			end = len(src)
		}
		copy(dst[offset:end], src[offset:end])
		offset = end
	}
	return nil
}
