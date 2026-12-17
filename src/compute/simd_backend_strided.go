//go:build goexperiment.simd && (amd64 || arm64)

package compute

import (
	"context"

	"github.com/adhitiad/gotorch/src/dtype"
)

func executeStridedElementwiseFloat32(ctx context.Context, spec KernelSpec, call Invocation) error {
	backend := &simdCPUBackend{}
	count, err := call.Outputs[0].Metadata.Numel()
	if err != nil {
		return err
	}
	// Baca semua elemen input strided ke buffer kontigu float32 dengan staging
	// tanpa alokasi per elemen (metadata disalin sekali di dalam helper).
	a := make([]float32, count)
	if err := stageStridedFloat32(call.Inputs[0], count, a); err != nil {
		return err
	}
	var bb []float32
	if simdBinaryOp(spec.Operation) {
		bb = make([]float32, count)
		if err := stageStridedFloat32(call.Inputs[1], count, bb); err != nil {
			return err
		}
	}
	dst := make([]float32, count)
	if simdUnaryOp(spec.Operation) {
		if err := backend.parallelFor(ctx, count, func(start, end int64) error {
			s, e := int(start), int(end)
			return simdUnaryFloat32(ctx, dst[s:e], a[s:e], spec.Operation)
		}); err != nil {
			return err
		}
	} else {
		if err := backend.parallelFor(ctx, count, func(start, end int64) error {
			s, e := int(start), int(end)
			return simdBinaryFloat32(ctx, dst[s:e], a[s:e], bb[s:e], spec.Operation)
		}); err != nil {
			return err
		}
	}
	// Tulis hasil kembali dengan stride asli (staging tanpa alokasi per elemen).
	return storeStridedFloat32(call.Outputs[0], count, dst)
}

// executeStridedElementwiseFloat64 adalah pasangan float64 dari
// executeStridedElementwiseFloat32.
func executeStridedElementwiseFloat64(ctx context.Context, spec KernelSpec, call Invocation) error {
	backend := &simdCPUBackend{}
	count, err := call.Outputs[0].Metadata.Numel()
	if err != nil {
		return err
	}
	a := make([]float64, count)
	if err := stageStridedFloat64(call.Inputs[0], count, a); err != nil {
		return err
	}
	var bb []float64
	if simdBinaryOp(spec.Operation) {
		bb = make([]float64, count)
		if err := stageStridedFloat64(call.Inputs[1], count, bb); err != nil {
			return err
		}
	}
	dst := make([]float64, count)
	if simdUnaryOp(spec.Operation) {
		if err := backend.parallelFor(ctx, count, func(start, end int64) error {
			s, e := int(start), int(end)
			return simdUnaryFloat64(ctx, dst[s:e], a[s:e], spec.Operation)
		}); err != nil {
			return err
		}
	} else {
		if err := backend.parallelFor(ctx, count, func(start, end int64) error {
			s, e := int(start), int(end)
			return simdBinaryFloat64(ctx, dst[s:e], a[s:e], bb[s:e], spec.Operation)
		}); err != nil {
			return err
		}
	}
	return storeStridedFloat64(call.Outputs[0], count, dst)
}

// executeStridedReductionFloat32 menjalankan reduksi sum/mean pada input
// dengan layout strided. Elemen dibaca via staging tanpa alokasi per elemen,
// komputasi dilakukan di buffer kontigu float32 dengan kernel SIMD, lalu
// hasil skalar ditulis kembali melalui writeFloat.
func executeStridedReductionFloat32(ctx context.Context, spec KernelSpec, call Invocation) error {
	count, err := call.Inputs[0].Metadata.Numel()
	if err != nil {
		return err
	}
	a := make([]float32, count)
	if err := stageStridedFloat32(call.Inputs[0], count, a); err != nil {
		return err
	}
	sum, err := simdReduceSumFloat32(ctx, a)
	if err != nil {
		return err
	}
	if spec.Operation == OpMean {
		sum /= float32(len(a))
	}
	if err := writeFloat(call.Outputs[0], 0, dtype.Float32, float64(sum)); err != nil {
		return err
	}
	return nil
}

// executeMatMulStrided menjalankan matmul rank-2 dengan input strided:
// input di-stage ke buffer kontigu (tanpa alokasi per elemen) lalu kernel
// matmul SIMD kontigu yang sama dipakai. Output tetap kontigu.

func executeStridedReductionFloat64(ctx context.Context, spec KernelSpec, call Invocation) error {
	count, err := call.Inputs[0].Metadata.Numel()
	if err != nil {
		return err
	}
	a := make([]float64, count)
	if err := stageStridedFloat64(call.Inputs[0], count, a); err != nil {
		return err
	}
	sum, err := simdReduceSumFloat64(ctx, a)
	if err != nil {
		return err
	}
	if spec.Operation == OpMean {
		sum /= float64(len(a))
	}
	if err := writeFloat(call.Outputs[0], 0, dtype.Float64, sum); err != nil {
		return err
	}
	return nil
}
