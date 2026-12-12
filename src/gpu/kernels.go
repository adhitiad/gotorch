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

// checkKernelDType membatasi kernel referensi pada float32/float64:
// jalur decode/encode langsung pada slice pinjaman hanya terdefinisi
// untuk kedua dtype itu (f16/bf16 ditolak eksplisit, bukan panic).
func checkKernelDType(computeDType dtype.DType) error {
	if computeDType != dtype.Float32 && computeDType != dtype.Float64 {
		return fmt.Errorf("%w: %s", errs.ErrUnsupportedDType, computeDType)
	}
	return nil
}

// Elementwise executes one unary or binary elementwise reference GPU kernel.
func (k *KernelSet) Elementwise(ctx context.Context, operation string, computeDType dtype.DType, input *DeviceTensor, inputShape shape.Shape, second *DeviceTensor, secondShape shape.Shape, output *DeviceTensor, outputShape shape.Shape) error {
	if isNilValue(ctx) {
		return fmt.Errorf("%w: context is required", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := checkKernelDType(computeDType); err != nil {
		return err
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
	reads := []*DeviceTensor{input}
	if binary {
		reads = append(reads, second)
	}
	borrowed, err := borrowBuffers(ctx, reads, output)
	if err != nil {
		return err
	}
	defer borrowed.done()
	inputData := borrowed.readData[0]
	var secondData []byte
	if binary {
		secondData = borrowed.readData[1]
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
		if err := putDeviceFloat(borrowed.writeData, computeDType, index, next); err != nil {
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
	if err := checkKernelDType(computeDType); err != nil {
		return err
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
	borrowed, err := borrowBuffers(ctx, []*DeviceTensor{input}, output)
	if err != nil {
		return err
	}
	defer borrowed.done()
	inputData := borrowed.readData[0]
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
	return putDeviceFloat(borrowed.writeData, computeDType, 0, total)
}

// MatMul executes the reference GPU matrix multiplication kernel on device buffers.
// Output must not share an allocation with either input: the borrowed
// path reads inputs in place while writing output, so aliased matmul
// would corrupt operands mid-computation and is rejected explicitly.
func (k *KernelSet) MatMul(ctx context.Context, computeDType dtype.DType, left *DeviceTensor, leftShape shape.Shape, right *DeviceTensor, rightShape shape.Shape, output *DeviceTensor, outputShape shape.Shape) error {
	if isNilValue(ctx) {
		return fmt.Errorf("%w: context is required", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := checkKernelDType(computeDType); err != nil {
		return err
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
	if output.alloc != nil && (output.alloc == left.alloc || output.alloc == right.alloc) {
		return fmt.Errorf("%w: matmul output must not alias its inputs (in-place matmul is not supported by the borrowed kernel path)", errs.ErrInvalidArgument)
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
	borrowed, err := borrowBuffers(ctx, []*DeviceTensor{left, right}, output)
	if err != nil {
		return err
	}
	defer borrowed.done()
	leftData := borrowed.readData[0]
	rightData := borrowed.readData[1]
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
			if err := putDeviceFloat(borrowed.writeData, computeDType, row*outDims[1]+col, total); err != nil {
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

// deviceFloat membaca satu elemen float langsung dari slice pinjaman
// tanpa alokasi perantara. Hanya float32/float64 yang terdefinisi;
// dtype lain mengembalikan ErrUnsupportedDType, tidak pernah panic.
func deviceFloat(data []byte, computeDType dtype.DType, linear int64) (float64, error) {
	switch computeDType {
	case dtype.Float32:
		if linear < 0 || linear >= int64(len(data))/4 || int(linear)*4+4 > len(data) {
			return 0, errs.ErrOutOfBounds
		}
		return float64(math.Float32frombits(binary.LittleEndian.Uint32(data[int(linear)*4:]))), nil
	case dtype.Float64:
		if linear < 0 || linear >= int64(len(data))/8 || int(linear)*8+8 > len(data) {
			return 0, errs.ErrOutOfBounds
		}
		return math.Float64frombits(binary.LittleEndian.Uint64(data[int(linear)*8:])), nil
	default:
		return 0, fmt.Errorf("%w: %s", errs.ErrUnsupportedDType, computeDType)
	}
}

func elementSize(computeDType dtype.DType) int64 {
	size, err := computeDType.Size()
	if err != nil {
		return 0
	}
	return size
}
