//go:build goexperiment.simd && (amd64 || arm64)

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

const simdMinElements = 32

type simdCPUBackend struct {
	workers int
}

func (*simdCPUBackend) Name() string      { return "archsimd-cpu" }
func (*simdCPUBackend) Kind() BackendKind { return BackendSIMD }

func NewSIMDCPUBackend() Backend {
	features := DetectCPUFeatures()
	switch features.Architecture {
	case "amd64":
		if features.Initialized && features.AVX2 {
			return &simdCPUBackend{workers: 1}
		}
	case "arm64":
		if features.Initialized && features.ASIMD {
			return &simdCPUBackend{workers: 1}
		}
	}
	return nil
}

// NewSIMDCPUBackendWithWorkers membuat backend SIMD dengan batas worker paralel.
// Mengembalikan nil jika SIMD tidak tersedia pada CPU/build saat ini.
func NewSIMDCPUBackendWithWorkers(workers int) Backend {
	if workers < 1 {
		workers = 1
	}
	backend := NewSIMDCPUBackend()
	if backend == nil {
		return nil
	}
	if b, ok := backend.(*simdCPUBackend); ok {
		b.workers = workers
	}
	return backend
}

func simdBinaryOp(op string) bool {
	return op == OpAdd || op == OpSub || op == OpMul || op == OpDiv
}

func simdUnaryOp(op string) bool {
	return op == OpNeg || op == OpReLU || op == OpExp || op == OpLog
}

func simdReductionOp(op string) bool {
	return op == OpSum || op == OpMean
}

func simdMatMulOp(op string) bool {
	return op == OpMatMul
}

func (*simdCPUBackend) Supports(spec KernelSpec, call Invocation) bool {
	if spec.Layout != tensor.LayoutContiguous ||
		(spec.DType != dtype.Float32 && spec.DType != dtype.Float64) ||
		len(call.Outputs) != 1 {
		return false
	}
	binary := simdBinaryOp(spec.Operation)
	unary := simdUnaryOp(spec.Operation)
	reduction := simdReductionOp(spec.Operation)
	matmul := simdMatMulOp(spec.Operation)
	if !binary && !unary && !reduction && !matmul {
		return false
	}
	if (binary || matmul) && len(call.Inputs) != 2 {
		return false
	}
	if (unary || reduction) && len(call.Inputs) != 1 {
		return false
	}
	out := call.Outputs[0].Metadata
	if out.DType() != spec.DType || out.Layout() != tensor.LayoutContiguous {
		return false
	}
	if reduction {
		outNumel, err := out.Numel()
		if err != nil || outNumel != 1 {
			return false
		}
		in := call.Inputs[0].Metadata
		if in.DType() != spec.DType || in.Layout() != tensor.LayoutContiguous {
			return false
		}
		count, err := in.Numel()
		if err != nil || count < simdMinElements {
			return false
		}
		return true
	}
	if matmul {
		a, b := call.Inputs[0].Metadata, call.Inputs[1].Metadata
		if a.DType() != spec.DType || b.DType() != spec.DType || a.Layout() != tensor.LayoutContiguous || b.Layout() != tensor.LayoutContiguous {
			return false
		}
		if a.Shape().Rank() != 2 || b.Shape().Rank() != 2 || out.Shape().Rank() != 2 {
			return false
		}
		ad, bd, od := a.Shape().Dims(), b.Shape().Dims(), out.Shape().Dims()
		if ad[1] != bd[0] || od[0] != ad[0] || od[1] != bd[1] {
			return false
		}
		count, err := out.Numel()
		if err != nil || count < simdMinElements {
			return false
		}
		return true
	}
	for _, in := range call.Inputs {
		if in.Metadata.DType() != spec.DType ||
			in.Metadata.Layout() != tensor.LayoutContiguous ||
			!sameShape(in.Metadata, out) {
			return false
		}
	}
	count, err := out.Numel()
	if err != nil || count < simdMinElements {
		return false
	}
	return true
}

func (backend *simdCPUBackend) Execute(ctx context.Context, spec KernelSpec, call Invocation) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if !backend.Supports(spec, call) {
		return errs.ErrUnsupportedBackend
	}
	if simdReductionOp(spec.Operation) {
		count, err := call.Inputs[0].Metadata.Numel()
		if err != nil {
			return err
		}
		if count < simdMinElements {
			return (&ReferenceCPUBackend{}).Execute(ctx, spec, call)
		}
		if spec.DType == dtype.Float32 {
			a, err := readSIMDFloat32(call.Inputs[0], count)
			if err != nil {
				return err
			}
			sum, err := simdReduceSumFloat32(ctx, a)
			if err != nil {
				return err
			}
			if spec.Operation == OpMean {
				sum /= float32(len(a))
			}
			return writeSIMDFloat32(call.Outputs[0], []float32{sum})
		}
		a, err := readSIMDFloat64(call.Inputs[0], count)
		if err != nil {
			return err
		}
		sum, err := simdReduceSumFloat64(ctx, a)
		if err != nil {
			return err
		}
		if spec.Operation == OpMean {
			sum /= float64(len(a))
		}
		return writeSIMDFloat64(call.Outputs[0], []float64{sum})
	}
	if simdMatMulOp(spec.Operation) {
		m, k, n := call.Inputs[0].Metadata.Shape().Dims()[0], call.Inputs[0].Metadata.Shape().Dims()[1], call.Inputs[1].Metadata.Shape().Dims()[1]
		outCount, err := call.Outputs[0].Metadata.Numel()
		if err != nil {
			return err
		}
		if outCount < simdMinElements {
			return (&ReferenceCPUBackend{}).Execute(ctx, spec, call)
		}
		if spec.DType == dtype.Float32 {
			a, err := readSIMDFloat32(call.Inputs[0], m*k)
			if err != nil {
				return err
			}
			bb, err := readSIMDFloat32(call.Inputs[1], k*n)
			if err != nil {
				return err
			}
			dst := make([]float32, int(m*n))
			if err := backend.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
				return simdMatMulFloat32(ctx, dst, a, bb, rowStart, rowEnd, m, k, n)
			}); err != nil {
				return err
			}
			return writeSIMDFloat32(call.Outputs[0], dst)
		}
		a, err := readSIMDFloat64(call.Inputs[0], m*k)
		if err != nil {
			return err
		}
		bb, err := readSIMDFloat64(call.Inputs[1], k*n)
		if err != nil {
			return err
		}
		dst := make([]float64, int(m*n))
		if err := backend.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
			return simdMatMulFloat64(ctx, dst, a, bb, rowStart, rowEnd, m, k, n)
		}); err != nil {
			return err
		}
		return writeSIMDFloat64(call.Outputs[0], dst)
	}
	count, err := call.Outputs[0].Metadata.Numel()
	if err != nil {
		return err
	}
	if count < simdMinElements {
		return (&ReferenceCPUBackend{}).Execute(ctx, spec, call)
	}
	if spec.DType == dtype.Float32 {
		a, err := readSIMDFloat32(call.Inputs[0], count)
		if err != nil {
			return err
		}
		dst := make([]float32, int(count))
		if simdUnaryOp(spec.Operation) {
			if err := backend.parallelFor(ctx, count, func(start, end int64) error {
				return simdUnaryFloat32(ctx, dst[start:end], a[start:end], spec.Operation)
			}); err != nil {
				return err
			}
		} else {
			bb, err := readSIMDFloat32(call.Inputs[1], count)
			if err != nil {
				return err
			}
			if err := backend.parallelFor(ctx, count, func(start, end int64) error {
				return simdBinaryFloat32(ctx, dst[start:end], a[start:end], bb[start:end], spec.Operation)
			}); err != nil {
				return err
			}
		}
		return writeSIMDFloat32(call.Outputs[0], dst)
	}
	a, err := readSIMDFloat64(call.Inputs[0], count)
	if err != nil {
		return err
	}
	dst := make([]float64, int(count))
	if simdUnaryOp(spec.Operation) {
		if err := backend.parallelFor(ctx, count, func(start, end int64) error {
			return simdUnaryFloat64(ctx, dst[start:end], a[start:end], spec.Operation)
		}); err != nil {
			return err
		}
	} else {
		bb, err := readSIMDFloat64(call.Inputs[1], count)
		if err != nil {
			return err
		}
		if err := backend.parallelFor(ctx, count, func(start, end int64) error {
			return simdBinaryFloat64(ctx, dst[start:end], a[start:end], bb[start:end], spec.Operation)
		}); err != nil {
			return err
		}
	}
	return writeSIMDFloat64(call.Outputs[0], dst)
}

func simdByteSize(count, width int64) (int, error) {
	if count < 0 || width <= 0 || count > int64(int(^uint(0)>>1))/width {
		return 0, errs.ErrShapeOverflow
	}
	return int(count * width), nil
}

func readSIMDBytes(arg Argument, count, width int64) ([]byte, error) {
	size, err := simdByteSize(count, width)
	if err != nil {
		return nil, err
	}
	if err := storageRange(arg, int64(size)); err != nil {
		return nil, err
	}
	buf := make([]byte, size)
	if size == 0 {
		return buf, nil
	}
	n, err := arg.Storage.ReadAt(buf, arg.Offset)
	if err != nil {
		return nil, fmt.Errorf("SIMD input read: %w", err)
	}
	if n != size {
		return nil, errs.ErrInvalidState
	}
	return buf, nil
}

func storageRange(arg Argument, length int64) error {
	if arg.Offset < 0 || length < 0 || arg.Offset > arg.Storage.Size() || length > arg.Storage.Size()-arg.Offset {
		return errs.ErrOutOfBounds
	}
	return nil
}

func readSIMDFloat32(arg Argument, count int64) ([]float32, error) {
	raw, err := readSIMDBytes(arg, count, 4)
	if err != nil {
		return nil, err
	}
	values := make([]float32, int(count))
	for i := range values {
		values[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
	}
	return values, nil
}

func readSIMDFloat64(arg Argument, count int64) ([]float64, error) {
	raw, err := readSIMDBytes(arg, count, 8)
	if err != nil {
		return nil, err
	}
	values := make([]float64, int(count))
	for i := range values {
		values[i] = math.Float64frombits(binary.LittleEndian.Uint64(raw[i*8:]))
	}
	return values, nil
}

func writeSIMDBytes(arg Argument, raw []byte) error {
	if err := storageRange(arg, int64(len(raw))); err != nil {
		return err
	}
	n, err := arg.Storage.WriteAt(raw, arg.Offset)
	if err != nil {
		return fmt.Errorf("SIMD output write: %w", err)
	}
	if n != len(raw) {
		return errs.ErrInvalidState
	}
	return nil
}

func writeSIMDFloat32(arg Argument, values []float32) error {
	raw := make([]byte, len(values)*4)
	for i, value := range values {
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(value))
	}
	return writeSIMDBytes(arg, raw)
}

func writeSIMDFloat64(arg Argument, values []float64) error {
	raw := make([]byte, len(values)*8)
	for i, value := range values {
		binary.LittleEndian.PutUint64(raw[i*8:], math.Float64bits(value))
	}
	return writeSIMDBytes(arg, raw)
}

func (b *simdCPUBackend) parallelFor(ctx context.Context, total int64, fn func(int64, int64) error) error {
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
