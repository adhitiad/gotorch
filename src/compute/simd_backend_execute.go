//go:build goexperiment.simd && (amd64 || arm64)

package compute

import (
	"context"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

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
		// Strided input layout: read elements individually via readFloat
		// (which honors stride), compute in contiguous SIMD buffer, write
		// scalar result back with output stride.
		if call.Inputs[0].Metadata.Layout() != tensor.LayoutContiguous {
			if spec.DType == dtype.Float32 {
				return executeStridedReductionFloat32(ctx, spec, call)
			}
			return executeStridedReductionFloat64(ctx, spec, call)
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
		if call.Inputs[0].Metadata.Shape().Rank() == 3 {
			return executeBatchedMatMul(ctx, spec, call)
		}
		m, k, n := call.Inputs[0].Metadata.Shape().Dims()[0], call.Inputs[0].Metadata.Shape().Dims()[1], call.Inputs[1].Metadata.Shape().Dims()[1]
		outCount, err := call.Outputs[0].Metadata.Numel()
		if err != nil {
			return err
		}
		if outCount < simdMinElements {
			return (&ReferenceCPUBackend{}).Execute(ctx, spec, call)
		}
		// Pola transposed-B: kernel dot-product SIMD atas storage
		// di balik view (baris [n,k] contiguous), bias opsional
		// sebagai input ketiga.
		if simdTransposedMatMulAvailable {
			if _, _, _, transposed := transposedBDims(call.Inputs[0], call.Inputs[1], call.Outputs[0]); transposed {
				return backend.executeMatMulTransposed(ctx, spec, call, m, k, n)
			}
		}
		// Tiga input non-transposed: matmul + bias rank-1 (kontigu atau strided).
		if len(call.Inputs) == 3 {
			return executeMatMulWithBias(ctx, spec, call, m, k, n)
		}
		// Input strided non-transposed: staging ke buffer kontigu lalu kernel
		// matmul kontigu (bukan jalur generik per elemen reference).
		if call.Inputs[0].Metadata.Layout() != tensor.LayoutContiguous ||
			call.Inputs[1].Metadata.Layout() != tensor.LayoutContiguous {
			return executeMatMulStrided(ctx, spec, call, m, k, n)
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
			// Direct-output untuk matmul (TASK_48 T48.2): hindari alokasi dst+copy
			// saat span output contiguous dapat dipinjam dan tidak overlap input.
			if outView, ok := float32DirectView(call.Outputs[0], m*n); ok && !storagesOverlap(call.Outputs[0].Storage, call.Inputs[0].Storage) && !storagesOverlap(call.Outputs[0].Storage, call.Inputs[1].Storage) {
				return backend.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
					return simdMatMulFloat32(ctx, outView, a, bb, rowStart, rowEnd, m, k, n)
				})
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
		if outView, ok := float64DirectView(call.Outputs[0], m*n); ok && !storagesOverlap(call.Outputs[0].Storage, call.Inputs[0].Storage) && !storagesOverlap(call.Outputs[0].Storage, call.Inputs[1].Storage) {
			return backend.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
				return simdMatMulFloat64(ctx, outView, a, bb, rowStart, rowEnd, m, k, n)
			})
		}
		dst := make([]float64, int(m*n))
		if err := backend.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
			return simdMatMulFloat64(ctx, dst, a, bb, rowStart, rowEnd, m, k, n)
		}); err != nil {
			return err
		}
		return writeSIMDFloat64(call.Outputs[0], dst)
	}
	if simdFusedAddReluOp(spec.Operation) {
		if spec.DType == dtype.Float32 {
			return executeFusedAddReluFloat32(ctx, spec, call)
		}
		return executeFusedAddReluFloat64(ctx, spec, call)
	}
	if spec.Operation == OpConv2D {
		return executeConv2DSIMD(ctx, spec, call, backend.workers)
	}
	if simdFusedAddSigmoidOp(spec.Operation) {
		if spec.DType == dtype.Float32 {
			return executeFusedAddSigmoidFloat32(ctx, spec, call)
		}
		return executeFusedAddSigmoidFloat64(ctx, spec, call)
	}
	if simdFusedArithOp(spec.Operation) {
		if spec.DType == dtype.Float32 {
			return executeFusedArithFloat32(ctx, spec, call)
		}
		return executeFusedArithFloat64(ctx, spec, call)
	}
	count, err := call.Outputs[0].Metadata.Numel()
	if err != nil {
		return err
	}
	if count < simdMinElements {
		return (&ReferenceCPUBackend{}).Execute(ctx, spec, call)
	}
	// Strided input layout: baca elemen secara individu, komputasi di buffer
	// kontigu, lalu tulis kembali dengan stride asli.
	inputLayoutsStrided := false
	for _, in := range call.Inputs {
		if in.Metadata.Layout() != tensor.LayoutContiguous {
			inputLayoutsStrided = true
		}
	}
	if inputLayoutsStrided {
		if spec.DType == dtype.Float32 {
			return executeStridedElementwiseFloat32(ctx, spec, call)
		}
		return executeStridedElementwiseFloat64(ctx, spec, call)
	}
	if spec.DType == dtype.Float32 {
		a, err := readSIMDFloat32(call.Inputs[0], count)
		if err != nil {
			return err
		}
		// Jalur langsung ke output (TASK_48 T48.1): bila span output dapat
		// dipinjam sebagai view bertipe dan tidak overlap dengan input, kernel
		// menulis langsung ke sana sehingga alokasi dst + copy balik hilang.
		// Overlap storage (termasuk in-place identik) memakai jalur dst+copy
		// lama karena readSIMDFloat32 dapat mengembalikan borrowed view ke
		// storage yang sama; menulis output sambil membaca view input yang
		// overlap parsial akan korup.
		if outView, ok := float32DirectView(call.Outputs[0], count); ok {
			outOverlapsInput := storagesOverlap(call.Outputs[0].Storage, call.Inputs[0].Storage)
			if !outOverlapsInput {
				if simdUnaryOp(spec.Operation) {
					return backend.runElementwise(ctx, count, func(start, end int64) error {
						return simdUnaryFloat32(ctx, outView[start:end], a[start:end], spec.Operation)
					})
				}
				bb, err := readSIMDFloat32(call.Inputs[1], count)
				if err != nil {
					return err
				}
				if !storagesOverlap(call.Outputs[0].Storage, call.Inputs[1].Storage) {
					return backend.runElementwise(ctx, count, func(start, end int64) error {
						return simdBinaryFloat32(ctx, outView[start:end], a[start:end], bb[start:end], spec.Operation)
					})
				}
			}
		}
		dst := make([]float32, int(count))
		if simdUnaryOp(spec.Operation) {
			if err := backend.runElementwise(ctx, count, func(start, end int64) error {
				return simdUnaryFloat32(ctx, dst[start:end], a[start:end], spec.Operation)
			}); err != nil {
				return err
			}
		} else {
			bb, err := readSIMDFloat32(call.Inputs[1], count)
			if err != nil {
				return err
			}
			if err := backend.runElementwise(ctx, count, func(start, end int64) error {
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
	// Jalur langsung ke output float64 (TASK_48 T48.1); lihat komentar pada
	// cabang float32 untuk kontrak aliasing dan pembatalan.
	if outView, ok := float64DirectView(call.Outputs[0], count); ok {
		outOverlapsInput := storagesOverlap(call.Outputs[0].Storage, call.Inputs[0].Storage)
		if !outOverlapsInput {
			if simdUnaryOp(spec.Operation) {
				return backend.runElementwise(ctx, count, func(start, end int64) error {
					return simdUnaryFloat64(ctx, outView[start:end], a[start:end], spec.Operation)
				})
			}
			bb, err := readSIMDFloat64(call.Inputs[1], count)
			if err != nil {
				return err
			}
			if !storagesOverlap(call.Outputs[0].Storage, call.Inputs[1].Storage) {
				return backend.runElementwise(ctx, count, func(start, end int64) error {
					return simdBinaryFloat64(ctx, outView[start:end], a[start:end], bb[start:end], spec.Operation)
				})
			}
		}
	}
	dst := make([]float64, int(count))
	if simdUnaryOp(spec.Operation) {
		if err := backend.runElementwise(ctx, count, func(start, end int64) error {
			return simdUnaryFloat64(ctx, dst[start:end], a[start:end], spec.Operation)
		}); err != nil {
			return err
		}
	} else {
		bb, err := readSIMDFloat64(call.Inputs[1], count)
		if err != nil {
			return err
		}
		if err := backend.runElementwise(ctx, count, func(start, end int64) error {
			return simdBinaryFloat64(ctx, dst[start:end], a[start:end], bb[start:end], spec.Operation)
		}); err != nil {
			return err
		}
	}
	return writeSIMDFloat64(call.Outputs[0], dst)
}

// executeMatMulTransposed menjalankan matmul B tertranspos pada
// kernel SIMD per arsitektur. Storage B dibaca sebagai contiguous
// [n,k] di balik view (jumlah elemen sama) sehingga tidak ada
// materialisasi transpos. Bias, bila ada, adalah input ketiga
// rank-1 contiguous dan dibaca lewat jalur decode yang sama.
