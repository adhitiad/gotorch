package gpu

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/shape"
)

// KernelSet executes the reference GPU operation set over adapter-owned device
// buffers. Kernels mirror the Pure Go reference math but run against explicit
// device placement, validate operand shapes through the compute contract, and
// honor context cancellation at safe boundaries. They do not allocate real
// device memory; buffers are the adapter-owned reference byte buffers.
type KernelSet struct{}

// NewKernelSet returns the reference GPU kernel set.
func NewKernelSet() *KernelSet { return &KernelSet{} }

// Elementwise executes one unary or binary elementwise reference GPU kernel.
func (k *KernelSet) Elementwise(ctx context.Context, operation string, computeDType dtype.DType, input *DeviceTensor, inputShape shape.Shape, second *DeviceTensor, secondShape shape.Shape, output *DeviceTensor, outputShape shape.Shape) error {
	if isNilValue(ctx) {
		return fmt.Errorf("%w: context is required", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if !computeDType.IsFloat() {
		return fmt.Errorf("%w: %s", errs.ErrUnsupportedDType, computeDType)
	}
	switch operation {
	case compute.OpAdd, compute.OpSub, compute.OpMul, compute.OpDiv, compute.OpNeg, compute.OpExp, compute.OpLog, compute.OpReLU:
	default:
		return fmt.Errorf("%w: unsupported operation %q", errs.ErrUnsupportedOperation, operation)
	}
	binary := operation == compute.OpAdd || operation == compute.OpSub || operation == compute.OpMul || operation == compute.OpDiv
	if binary {
		if second == nil {
			return fmt.Errorf("%w: operation %q requires two inputs", errs.ErrInvalidArgument, operation)
		}
		if !secondShape.Equal(inputShape) {
			return fmt.Errorf("%w: elementwise shape mismatch for %q", errs.ErrInvalidArgument, operation)
		}
	}
	if !inputShape.Equal(outputShape) {
		return fmt.Errorf("%w: elementwise shape mismatch for %q", errs.ErrInvalidArgument, operation)
	}
	count, err := outputShape.Numel()
	if err != nil {
		return err
	}
	if err := k.checkOpen(input); err != nil {
		return err
	}
	if binary {
		if err := k.checkOpen(second); err != nil {
			return err
		}
	}
	if err := k.checkOpen(output); err != nil {
		return err
	}
	if output.Bytes() != count*elementSize(computeDType) {
		return fmt.Errorf("%w: output bytes %d for %d elements of %s", errs.ErrInvalidArgument, output.Bytes(), count, computeDType)
	}
	if input.Bytes() != count*elementSize(computeDType) {
		return fmt.Errorf("%w: input bytes %d for %d elements of %s", errs.ErrInvalidArgument, input.Bytes(), count, computeDType)
	}
	if binary && second.Bytes() != count*elementSize(computeDType) {
		return fmt.Errorf("%w: second input bytes %d for %d elements of %s", errs.ErrInvalidArgument, second.Bytes(), count, computeDType)
	}
	inputData, err := input.snapshotBytes(ctx)
	if err != nil {
		return err
	}
	var secondData []byte
	if binary {
		secondData, err = second.snapshotBytes(ctx)
		if err != nil {
			return err
		}
	}
	for index := int64(0); index < count; index++ {
		if index&1023 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		value, err := deviceFloat(inputData, computeDType, index)
		if err != nil {
			return err
		}
		next := value
		if binary {
			right, err := deviceFloat(secondData, computeDType, index)
			if err != nil {
				return err
			}
			switch operation {
			case compute.OpAdd:
				next = value + right
			case compute.OpSub:
				next = value - right
			case compute.OpMul:
				next = value * right
			case compute.OpDiv:
				next = value / right
			}
		} else {
			next = 0 // default for unary ops; OpReLU keeps 0 for negative values
			switch operation {
			case compute.OpNeg:
				next = -value
			case compute.OpExp:
				next = math.Exp(value)
			case compute.OpLog:
				next = math.Log(value)
			case compute.OpReLU:
				if math.IsNaN(value) || value > 0 {
					next = value
				}
			}
		}
		if err := k.writeValue(ctx, output, computeDType, index, next); err != nil {
			return err
		}
	}
	return nil
}

// Reduce executes the sum or mean reference GPU kernel on one device buffer.
func (k *KernelSet) Reduce(ctx context.Context, operation string, computeDType dtype.DType, input *DeviceTensor, inputShape shape.Shape, output *DeviceTensor, outputShape shape.Shape) error {
	if isNilValue(ctx) {
		return fmt.Errorf("%w: context is required", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if !computeDType.IsFloat() {
		return fmt.Errorf("%w: %s", errs.ErrUnsupportedDType, computeDType)
	}
	if operation != compute.OpSum && operation != compute.OpMean {
		return fmt.Errorf("%w: unsupported operation %q", errs.ErrUnsupportedOperation, operation)
	}
	if outputShape.Rank() != 0 {
		return fmt.Errorf("%w: reduction output must be scalar", errs.ErrInvalidArgument)
	}
	numel, err := inputShape.Numel()
	if err != nil {
		return err
	}
	if err := k.checkOpen(input); err != nil {
		return err
	}
	if err := k.checkOpen(output); err != nil {
		return err
	}
	if output.Bytes() != elementSize(computeDType) {
		return fmt.Errorf("%w: reduction output bytes %d", errs.ErrInvalidArgument, output.Bytes())
	}
	if input.Bytes() != numel*elementSize(computeDType) {
		return fmt.Errorf("%w: reduction input bytes %d for %d elements of %s", errs.ErrInvalidArgument, input.Bytes(), numel, computeDType)
	}
	inputData, err := input.snapshotBytes(ctx)
	if err != nil {
		return err
	}
	var total float64
	for index := int64(0); index < numel; index++ {
		if index&1023 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		value, err := deviceFloat(inputData, computeDType, index)
		if err != nil {
			return err
		}
		total += value
	}
	if operation == compute.OpMean {
		if numel == 0 {
			return fmt.Errorf("%w: mean of empty tensor", errs.ErrInvalidArgument)
		}
		total /= float64(numel)
	}
	return k.writeValue(ctx, output, computeDType, 0, total)
}

// MatMul executes the reference GPU matrix multiplication kernel on device buffers.
func (k *KernelSet) MatMul(ctx context.Context, computeDType dtype.DType, left *DeviceTensor, leftShape shape.Shape, right *DeviceTensor, rightShape shape.Shape, output *DeviceTensor, outputShape shape.Shape) error {
	if isNilValue(ctx) {
		return fmt.Errorf("%w: context is required", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if !computeDType.IsFloat() {
		return fmt.Errorf("%w: %s", errs.ErrUnsupportedDType, computeDType)
	}
	if leftShape.Rank() != 2 || rightShape.Rank() != 2 || outputShape.Rank() != 2 {
		return fmt.Errorf("%w: matmul requires rank-2 inputs and output", errs.ErrInvalidArgument)
	}
	leftDims, rightDims, outDims := leftShape.Dims(), rightShape.Dims(), outputShape.Dims()
	if leftDims[1] != rightDims[0] || outDims[0] != leftDims[0] || outDims[1] != rightDims[1] {
		return fmt.Errorf("%w: matmul shape mismatch", errs.ErrInvalidArgument)
	}
	if err := k.checkOpen(left); err != nil {
		return err
	}
	if err := k.checkOpen(right); err != nil {
		return err
	}
	if err := k.checkOpen(output); err != nil {
		return err
	}
	if output.Bytes() != outDims[0]*outDims[1]*elementSize(computeDType) {
		return fmt.Errorf("%w: matmul output bytes %d", errs.ErrInvalidArgument, output.Bytes())
	}
	if left.Bytes() != leftDims[0]*leftDims[1]*elementSize(computeDType) {
		return fmt.Errorf("%w: matmul left input bytes %d", errs.ErrInvalidArgument, left.Bytes())
	}
	if right.Bytes() != rightDims[0]*rightDims[1]*elementSize(computeDType) {
		return fmt.Errorf("%w: matmul right input bytes %d", errs.ErrInvalidArgument, right.Bytes())
	}
	leftData, err := left.snapshotBytes(ctx)
	if err != nil {
		return err
	}
	rightData, err := right.snapshotBytes(ctx)
	if err != nil {
		return err
	}
	for row := int64(0); row < outDims[0]; row++ {
		for col := int64(0); col < outDims[1]; col++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			var total float64
			for inner := int64(0); inner < leftDims[1]; inner++ {
				if err := ctx.Err(); err != nil {
					return err
				}
				x, err := deviceFloat(leftData, computeDType, row*leftDims[1]+inner)
				if err != nil {
					return err
				}
				y, err := deviceFloat(rightData, computeDType, inner*outDims[1]+col)
				if err != nil {
					return err
				}
				total += x * y
			}
			if err := k.writeValue(ctx, output, computeDType, row*outDims[1]+col, total); err != nil {
				return err
			}
		}
	}
	return nil
}

func (k *KernelSet) checkOpen(buffer *DeviceTensor) error {
	if buffer == nil {
		return errs.ErrInvalidArgument
	}
	buffer.mu.RLock()
	defer buffer.mu.RUnlock()
	if buffer.closed {
		return errs.ErrInvalidState
	}
	return nil
}

func (k *KernelSet) writeValue(ctx context.Context, buffer *DeviceTensor, computeDType dtype.DType, linear int64, value float64) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if buffer == nil {
		return errs.ErrInvalidArgument
	}
	// Kunci handle (closed) lalu alloc bersama (data), urutan yang sama
	// dengan metode buffer: tidak ada akses data tanpa kunci.
	buffer.mu.RLock()
	defer buffer.mu.RUnlock()
	if buffer.closed {
		return errs.ErrInvalidArgument
	}
	buffer.alloc.mu.Lock()
	defer buffer.alloc.mu.Unlock()
	width := elementSize(computeDType)
	if width == 0 || linear < 0 || linear >= int64(len(buffer.alloc.data))/width {
		return errs.ErrOutOfBounds
	}
	offset := linear * width
	if offset+width > int64(len(buffer.alloc.data)) {
		return errs.ErrOutOfBounds
	}
	raw := make([]byte, int(width))
	if computeDType == dtype.Float32 {
		binary.LittleEndian.PutUint32(raw, math.Float32bits(float32(value)))
	} else {
		binary.LittleEndian.PutUint64(raw, math.Float64bits(value))
	}
	start := int(offset)
	end := start + int(width)
	copy(buffer.alloc.data[start:end], raw)
	return nil
}

func deviceFloat(data []byte, computeDType dtype.DType, linear int64) (float64, error) {
	width := elementSize(computeDType)
	if width == 0 || linear < 0 || linear >= int64(len(data))/width {
		return 0, errs.ErrOutOfBounds
	}
	offset := linear * width
	raw := make([]byte, int(width))
	copy(raw, data[int(offset):int(offset)+int(width)])
	if computeDType == dtype.Float32 {
		return float64(math.Float32frombits(binary.LittleEndian.Uint32(raw))), nil
	}
	return math.Float64frombits(binary.LittleEndian.Uint64(raw)), nil
}

func elementSize(computeDType dtype.DType) int64 {
	size, err := computeDType.Size()
	if err != nil {
		return 0
	}
	return size
}
