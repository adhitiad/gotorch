package compute

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

const (
	OpAdd    = "add"
	OpSub    = "sub"
	OpMul    = "mul"
	OpDiv    = "div"
	OpNeg    = "neg"
	OpExp    = "exp"
	OpLog    = "log"
	OpReLU   = "relu"
	OpSum    = "sum"
	OpMean   = "mean"
	OpMatMul = "matmul"
)

// ReferenceCPUBackend is the mandatory Pure Go scalar reference implementation.
// It supports float32/float64, strided inputs and contiguous outputs.
// Workers mengontrol parallel execution elementwise/matmul; 0 atau 1 berarti serial.
type ReferenceCPUBackend struct {
	workers int
}

func NewReferenceCPUBackend() *ReferenceCPUBackend { return &ReferenceCPUBackend{workers: 1} }

// NewReferenceCPUBackendWithWorkers membuat backend reference dengan batas worker paralel.
// workers < 1 dinormalisasi menjadi 1. Nilai tidak memutasi GOMAXPROCS global.
func NewReferenceCPUBackendWithWorkers(workers int) *ReferenceCPUBackend {
	if workers < 1 {
		workers = 1
	}
	return &ReferenceCPUBackend{workers: workers}
}

// NewReferenceCPUBackendWithPolicy membuat backend reference dengan anggaran worker dari ExecutionPolicy.
func NewReferenceCPUBackendWithPolicy(policy ExecutionPolicy) (*ReferenceCPUBackend, error) {
	if err := policy.Validate(); err != nil {
		return nil, err
	}
	return &ReferenceCPUBackend{workers: policy.GoWorkers}, nil
}

func (*ReferenceCPUBackend) Name() string      { return "purego-reference" }
func (*ReferenceCPUBackend) Kind() BackendKind { return BackendReference }

func (*ReferenceCPUBackend) Supports(spec KernelSpec, call Invocation) bool {
	if (spec.DType != dtype.Float32 && spec.DType != dtype.Float64) ||
		spec.Layout != tensor.LayoutContiguous || len(call.Outputs) != 1 {
		return false
	}
	out := call.Outputs[0].Metadata
	if out.DType() != spec.DType || out.Layout() != tensor.LayoutContiguous {
		return false
	}
	for _, in := range call.Inputs {
		if in.Metadata.DType() != spec.DType {
			return false
		}
	}
	switch spec.Operation {
	case OpAdd, OpSub, OpMul, OpDiv:
		return len(call.Inputs) == 2 && sameShape(call.Inputs[0].Metadata, call.Inputs[1].Metadata) && sameShape(call.Inputs[0].Metadata, out)
	case OpNeg, OpExp, OpLog, OpReLU:
		return len(call.Inputs) == 1 && sameShape(call.Inputs[0].Metadata, out)
	case OpSum, OpMean:
		return len(call.Inputs) == 1 && out.Shape().Rank() == 0
	case OpMatMul:
		if len(call.Inputs) != 2 || call.Inputs[0].Metadata.Shape().Rank() != 2 || call.Inputs[1].Metadata.Shape().Rank() != 2 || out.Shape().Rank() != 2 {
			return false
		}
		a, b, c := call.Inputs[0].Metadata.Shape().Dims(), call.Inputs[1].Metadata.Shape().Dims(), out.Shape().Dims()
		return a[1] == b[0] && c[0] == a[0] && c[1] == b[1]
	default:
		return false
	}
}

func (b *ReferenceCPUBackend) Execute(ctx context.Context, spec KernelSpec, call Invocation) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if !b.Supports(spec, call) {
		return errs.ErrUnsupportedBackend
	}
	out := call.Outputs[0]
	count, err := out.Metadata.Numel()
	if err != nil {
		return err
	}
	switch spec.Operation {
	case OpAdd, OpSub, OpMul, OpDiv, OpNeg, OpExp, OpLog, OpReLU:
		return b.executeElementwise(ctx, spec, call, out, count)
	case OpSum, OpMean:
		return b.executeReduction(ctx, spec, call, out)
	case OpMatMul:
		return b.executeMatMul(ctx, spec, call, out)
	default:
		return errs.ErrUnsupportedOperation
	}
}

func (b *ReferenceCPUBackend) executeElementwise(ctx context.Context, spec KernelSpec, call Invocation, out Argument, count int64) error {
	width := dtBytes(spec.DType)
	in0Dims := call.Inputs[0].Metadata.Shape().Dims()
	outDims := out.Metadata.Shape().Dims()
	in0Strides := call.Inputs[0].Metadata.Strides()
	outStrides := out.Metadata.Strides()
	isBinary := len(call.Inputs) == 2
	var in1Dims []int64
	var in1Strides []int64
	if isBinary {
		in1Dims = call.Inputs[1].Metadata.Shape().Dims()
		in1Strides = call.Inputs[1].Metadata.Strides()
	}
	return b.parallelFor(ctx, count, func(start, end int64) error {
		var in0CoordsStack, in1CoordsStack, outCoordsStack [8]int64
		in0Coords, in0Heap := scratchCoords(in0CoordsStack[:], len(in0Dims))
		if in0Heap != nil {
			defer putScratchCoords(in0Heap)
		}
		outCoords, outHeap := scratchCoords(outCoordsStack[:], len(outDims))
		if outHeap != nil {
			defer putScratchCoords(outHeap)
		}
		var in1Coords []int64
		var in1Heap []int64
		if isBinary {
			in1Coords, in1Heap = scratchCoords(in1CoordsStack[:], len(in1Dims))
			if in1Heap != nil {
				defer putScratchCoords(in1Heap)
			}
		}
		var in0RawBuf, in1RawBuf, outRawBuf [8]byte
		in0Raw := in0RawBuf[:width]
		outRaw := outRawBuf[:width]
		var in1Raw []byte
		if isBinary {
			in1Raw = in1RawBuf[:width]
		}
		for i := start; i < end; i++ {
			if (i-start)&1023 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			if err := linearToCoords(in0Dims, i, in0Coords); err != nil {
				return err
			}
			x, err := readFloatAt(call.Inputs[0], in0Strides, in0Coords, spec.DType, in0Raw)
			if err != nil {
				return err
			}
			var y float64
			if isBinary {
				if err := linearToCoords(in1Dims, i, in1Coords); err != nil {
					return err
				}
				z, err := readFloatAt(call.Inputs[1], in1Strides, in1Coords, spec.DType, in1Raw)
				if err != nil {
					return err
				}
				switch spec.Operation {
				case OpAdd:
					y = x + z
				case OpSub:
					y = x - z
				case OpMul:
					y = x * z
				case OpDiv:
					y = x / z
				}
			} else {
				switch spec.Operation {
				case OpNeg:
					y = -x
				case OpExp:
					y = math.Exp(x)
				case OpLog:
					y = math.Log(x)
				case OpReLU:
					if math.IsNaN(x) || x > 0 {
						y = x
					}
				}
			}
			if err := linearToCoords(outDims, i, outCoords); err != nil {
				return err
			}
			if spec.DType == dtype.Float32 {
				binary.LittleEndian.PutUint32(outRaw, math.Float32bits(float32(y)))
			} else {
				binary.LittleEndian.PutUint64(outRaw, math.Float64bits(y))
			}
			if err := writeFloatAt(out, outStrides, outCoords, outRaw); err != nil {
				return err
			}
		}
		return nil
	})
}

func (b *ReferenceCPUBackend) executeReduction(ctx context.Context, spec KernelSpec, call Invocation, out Argument) error {
	n, _ := call.Inputs[0].Metadata.Numel()
	var total float64
	inDims := call.Inputs[0].Metadata.Shape().Dims()
	inStrides := call.Inputs[0].Metadata.Strides()
	var inCoordsStack [8]int64
	inCoords, inHeap := scratchCoords(inCoordsStack[:], len(inDims))
	if inHeap != nil {
		defer putScratchCoords(inHeap)
	}
	var rawBuf [8]byte
	raw := rawBuf[:dtBytes(spec.DType)]
	for i := int64(0); i < n; i++ {
		if i&1023 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		if err := linearToCoords(inDims, i, inCoords); err != nil {
			return err
		}
		x, err := readFloatAt(call.Inputs[0], inStrides, inCoords, spec.DType, raw)
		if err != nil {
			return err
		}
		total += x
	}
	if spec.Operation == OpMean {
		if n == 0 {
			return fmt.Errorf("%w: mean of empty tensor", errs.ErrInvalidArgument)
		}
		total /= float64(n)
	}
	return writeFloat(out, 0, spec.DType, total)
}

func (b *ReferenceCPUBackend) executeMatMul(ctx context.Context, spec KernelSpec, call Invocation, out Argument) error {
	aDims, bDims := call.Inputs[0].Metadata.Shape().Dims(), call.Inputs[1].Metadata.Shape().Dims()
	aStrides := call.Inputs[0].Metadata.Strides()
	bStrides := call.Inputs[1].Metadata.Strides()
	width := dtBytes(spec.DType)
	nCols := bDims[1]
	nK := aDims[1]
	return b.parallelFor(ctx, aDims[0], func(rowStart, rowEnd int64) error {
		var aRawBuf, bRawBuf [8]byte
		aRaw := aRawBuf[:width]
		bRaw := bRawBuf[:width]
		aCoords := [2]int64{}
		bCoords := [2]int64{}
		acc := make([]float64, nCols)
		for row := rowStart; row < rowEnd; row++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			for i := range acc {
				acc[i] = 0
			}
			aCoords[0] = row
			for k := int64(0); k < nK; k++ {
				if k&1023 == 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				aCoords[1] = k
				bCoords[0] = k
				x, err := readFloatAt(call.Inputs[0], aStrides, aCoords[:], spec.DType, aRaw)
				if err != nil {
					return err
				}
				for col := int64(0); col < nCols; col++ {
					bCoords[1] = col
					y, err := readFloatAt(call.Inputs[1], bStrides, bCoords[:], spec.DType, bRaw)
					if err != nil {
						return err
					}
					acc[col] += x * y
				}
			}
			base := row * nCols
			for col := int64(0); col < nCols; col++ {
				if err := writeFloat(out, base+col, spec.DType, acc[col]); err != nil {
					return err
				}
			}
		}
		return nil
	})
}

func sameShape(a, b tensor.Metadata) bool { return a.Shape().Equal(b.Shape()) }

func readFloat(arg Argument, linear int64, dt dtype.DType) (float64, error) {
	var coordsStack [8]int64
	coords, heap := scratchCoords(coordsStack[:], arg.Metadata.Shape().Rank())
	if heap != nil {
		defer putScratchCoords(heap)
	}
	dims := arg.Metadata.Shape().Dims()
	if err := linearToCoords(dims, linear, coords); err != nil {
		return 0, err
	}
	strides := arg.Metadata.Strides()
	var raw [8]byte
	return readFloatAt(arg, strides, coords, dt, raw[:dtBytes(dt)])
}

func readFloatAt(arg Argument, strides []int64, coords []int64, dt dtype.DType, raw []byte) (float64, error) {
	elem := elementOffset(strides, coords)
	offset, err := byteOffset(arg.Offset, elem, int64(len(raw)))
	if err != nil {
		return 0, err
	}
	n, err := arg.Storage.ReadAt(raw, offset)
	if err != nil {
		return 0, fmt.Errorf("compute read: %w", err)
	}
	if n != len(raw) {
		return 0, errs.ErrInvalidState
	}
	if dt == dtype.Float32 {
		return float64(math.Float32frombits(binary.LittleEndian.Uint32(raw))), nil
	}
	return math.Float64frombits(binary.LittleEndian.Uint64(raw)), nil
}

func writeFloat(arg Argument, linear int64, dt dtype.DType, value float64) error {
	var coordsStack [8]int64
	coords, heap := scratchCoords(coordsStack[:], arg.Metadata.Shape().Rank())
	if heap != nil {
		defer putScratchCoords(heap)
	}
	dims := arg.Metadata.Shape().Dims()
	if err := linearToCoords(dims, linear, coords); err != nil {
		return err
	}
	strides := arg.Metadata.Strides()
	var rawBuf [8]byte
	raw := rawBuf[:dtBytes(dt)]
	if dt == dtype.Float32 {
		binary.LittleEndian.PutUint32(raw, math.Float32bits(float32(value)))
	} else {
		binary.LittleEndian.PutUint64(raw, math.Float64bits(value))
	}
	return writeFloatAt(arg, strides, coords, raw)
}

func writeFloatAt(arg Argument, strides []int64, coords []int64, raw []byte) error {
	elem := elementOffset(strides, coords)
	offset, err := byteOffset(arg.Offset, elem, int64(len(raw)))
	if err != nil {
		return err
	}
	n, err := arg.Storage.WriteAt(raw, offset)
	if err != nil {
		return fmt.Errorf("compute write: %w", err)
	}
	if n != len(raw) {
		return errs.ErrInvalidState
	}
	return nil
}

func elementOffset(strides []int64, coords []int64) int64 {
	var offset int64
	for axis, index := range coords {
		offset += index * strides[axis]
	}
	return offset
}

func dtBytes(dt dtype.DType) int {
	if dt == dtype.Float32 {
		return 4
	}
	return 8
}

func linearToCoords(dims []int64, linear int64, coords []int64) error {
	remaining := linear
	for axis := len(dims) - 1; axis >= 0; axis-- {
		if dims[axis] == 0 {
			return errs.ErrOutOfBounds
		}
		coords[axis] = remaining % dims[axis]
		remaining /= dims[axis]
	}
	return nil
}

func scratchCoords(stack []int64, rank int) ([]int64, []int64) {
	if rank <= len(stack) {
		return stack[:rank], nil
	}
	heap := make([]int64, rank)
	return heap, heap
}

func putScratchCoords([]int64) {}

func byteOffset(base, element, width int64) (int64, error) {
	if base < 0 || element < 0 || width <= 0 || element > (math.MaxInt64-base)/width {
		return 0, errs.ErrShapeOverflow
	}
	delta := element * width
	if base > math.MaxInt64-delta {
		return 0, errs.ErrShapeOverflow
	}
	return base + delta, nil
}

func (b *ReferenceCPUBackend) parallelFor(ctx context.Context, total int64, fn func(int64, int64) error) error {
	if total <= 0 {
		return nil
	}
	workers := b.workers
	if workers < 1 {
		workers = 1
	}
	procs := runtime.GOMAXPROCS(0)
	if workers > procs {
		workers = procs
	}
	if workers == 1 || total == 1 {
		return fn(0, total)
	}
	if int64(workers) > total {
		workers = int(total)
	}
	chunk := (total + int64(workers) - 1) / int64(workers)
	if chunk < 1 {
		chunk = 1
	}
	var (
		wg       sync.WaitGroup
		mu       sync.Mutex
		firstErr error
	)
	setErr := func(err error) {
		if err == nil {
			return
		}
		mu.Lock()
		if firstErr == nil {
			firstErr = err
		}
		mu.Unlock()
	}
	for start := int64(0); start < total; start += chunk {
		end := start + chunk
		if end > total {
			end = total
		}
		if err := ctx.Err(); err != nil {
			setErr(err)
			break
		}
		s, e := start, end
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := ctx.Err(); err != nil {
				setErr(err)
				return
			}
			setErr(fn(s, e))
		}()
	}
	wg.Wait()
	return firstErr
}
