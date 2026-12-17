//go:build goexperiment.simd && (amd64 || arm64)

package compute

import (
	"context"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func (backend *simdCPUBackend) executeMatMulTransposed(ctx context.Context, spec KernelSpec, call Invocation, m, k, n int64) error {
	overlapBias := len(call.Inputs) == 3 && storagesOverlap(call.Outputs[0].Storage, call.Inputs[2].Storage)
	if spec.DType == dtype.Float32 {
		a, err := readSIMDFloat32(call.Inputs[0], m*k)
		if err != nil {
			return err
		}
		bb, err := readSIMDFloat32(call.Inputs[1], k*n)
		if err != nil {
			return err
		}
		var bias []float32
		if len(call.Inputs) == 3 {
			bias, err = readSIMDFloat32(call.Inputs[2], n)
			if err != nil {
				return err
			}
		}
		if outView, ok := float32DirectView(call.Outputs[0], m*n); ok && !overlapBias &&
			!storagesOverlap(call.Outputs[0].Storage, call.Inputs[0].Storage) &&
			!storagesOverlap(call.Outputs[0].Storage, call.Inputs[1].Storage) {
			return backend.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
				return simdMatMulTransposedPackedFloat32(ctx, outView, a, bb, bias, rowStart, rowEnd, k, n)
			})
		}
		dst := make([]float32, int(m*n))
		if err := backend.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
			return simdMatMulTransposedPackedFloat32(ctx, dst, a, bb, bias, rowStart, rowEnd, k, n)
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
	var bias []float64
	if len(call.Inputs) == 3 {
		bias, err = readSIMDFloat64(call.Inputs[2], n)
		if err != nil {
			return err
		}
	}
	if outView, ok := float64DirectView(call.Outputs[0], m*n); ok && !overlapBias &&
		!storagesOverlap(call.Outputs[0].Storage, call.Inputs[0].Storage) &&
		!storagesOverlap(call.Outputs[0].Storage, call.Inputs[1].Storage) {
		return backend.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
			return simdMatMulTransposedPackedFloat64(ctx, outView, a, bb, bias, rowStart, rowEnd, k, n)
		})
	}
	dst := make([]float64, int(m*n))
	if err := backend.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
		return simdMatMulTransposedPackedFloat64(ctx, dst, a, bb, bias, rowStart, rowEnd, k, n)
	}); err != nil {
		return err
	}
	return writeSIMDFloat64(call.Outputs[0], dst)
}

func executeMatMulStrided(ctx context.Context, spec KernelSpec, call Invocation, m, k, n int64) error {
	backend := &simdCPUBackend{}
	if spec.DType == dtype.Float32 {
		a := make([]float32, m*k)
		if err := stageStridedFloat32(call.Inputs[0], m*k, a); err != nil {
			return err
		}
		bb := make([]float32, k*n)
		if err := stageStridedFloat32(call.Inputs[1], k*n, bb); err != nil {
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
	a := make([]float64, m*k)
	if err := stageStridedFloat64(call.Inputs[0], m*k, a); err != nil {
		return err
	}
	bb := make([]float64, k*n)
	if err := stageStridedFloat64(call.Inputs[1], k*n, bb); err != nil {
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

// readMatMulOperandFloat32 membaca operand matmul ke buffer float32 kontigu:
// langsung dari storage kontigu, atau staging dari layout strided.
func readMatMulOperandFloat32(arg Argument, count int64) ([]float32, error) {
	if arg.Metadata.Layout() == tensor.LayoutContiguous {
		return readSIMDFloat32(arg, count)
	}
	buf := make([]float32, count)
	if err := stageStridedFloat32(arg, count, buf); err != nil {
		return nil, err
	}
	return buf, nil
}

// readMatMulOperandFloat64 adalah pasangan float64 dari
// readMatMulOperandFloat32.
func readMatMulOperandFloat64(arg Argument, count int64) ([]float64, error) {
	if arg.Metadata.Layout() == tensor.LayoutContiguous {
		return readSIMDFloat64(arg, count)
	}
	buf := make([]float64, count)
	if err := stageStridedFloat64(arg, count, buf); err != nil {
		return nil, err
	}
	return buf, nil
}

// executeMatMulWithBias menjalankan matmul rank-2 dua operand (kontigu atau
// strided via staging) lalu menambahkan bias rank-1 [n] per kolom. Untuk
// float64 hasil identik dengan reference (akumulasi float64 + bias float64);
// untuk float32 matmul dibulatkan ke float32 sebelum bias ditambahkan,
// selisih paling besar ~1 ulp terhadap reference yang membulatkan sekali
// (dalam toleransi matmul terdokumentasi).
func executeMatMulWithBias(ctx context.Context, spec KernelSpec, call Invocation, m, k, n int64) error {
	backend := &simdCPUBackend{}
	if spec.DType == dtype.Float32 {
		a, err := readMatMulOperandFloat32(call.Inputs[0], m*k)
		if err != nil {
			return err
		}
		bb, err := readMatMulOperandFloat32(call.Inputs[1], k*n)
		if err != nil {
			return err
		}
		bias, err := readSIMDFloat32(call.Inputs[2], n)
		if err != nil {
			return err
		}
		dst := make([]float32, int(m*n))
		if err := backend.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
			return simdMatMulFloat32(ctx, dst, a, bb, rowStart, rowEnd, m, k, n)
		}); err != nil {
			return err
		}
		for i := int64(0); i < m; i++ {
			row := dst[i*n : (i+1)*n]
			for j := range row {
				row[j] += bias[j]
			}
		}
		return writeSIMDFloat32(call.Outputs[0], dst)
	}
	a, err := readMatMulOperandFloat64(call.Inputs[0], m*k)
	if err != nil {
		return err
	}
	bb, err := readMatMulOperandFloat64(call.Inputs[1], k*n)
	if err != nil {
		return err
	}
	bias, err := readSIMDFloat64(call.Inputs[2], n)
	if err != nil {
		return err
	}
	dst := make([]float64, int(m*n))
	if err := backend.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
		return simdMatMulFloat64(ctx, dst, a, bb, rowStart, rowEnd, m, k, n)
	}); err != nil {
		return err
	}
	for i := int64(0); i < m; i++ {
		row := dst[i*n : (i+1)*n]
		for j := range row {
			row[j] += bias[j]
		}
	}
	return writeSIMDFloat64(call.Outputs[0], dst)
}

// executeBatchedMatMul menjalankan matmul rank-3 sederhana per batch dengan
// kernel matmul SIMD yang sama: [B,m,k] x [B,k,n] -> [B,m,n], batch sama
// (tanpa broadcast), kontigu. Hasil dihitung ke buffer dst lalu ditulis sekali.
func executeBatchedMatMul(ctx context.Context, spec KernelSpec, call Invocation) error {
	ad := call.Inputs[0].Metadata.Shape().Dims()
	bd := call.Inputs[1].Metadata.Shape().Dims()
	batch, m, k, n := ad[0], ad[1], ad[2], bd[2]
	backend := &simdCPUBackend{}
	if spec.DType == dtype.Float32 {
		a, err := readSIMDFloat32(call.Inputs[0], batch*m*k)
		if err != nil {
			return err
		}
		bb, err := readSIMDFloat32(call.Inputs[1], batch*k*n)
		if err != nil {
			return err
		}
		dst := make([]float32, int(batch*m*n))
		for bi := int64(0); bi < batch; bi++ {
			aOff, bOff, oOff := bi*m*k, bi*k*n, bi*m*n
			if err := backend.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
				return simdMatMulFloat32(ctx, dst[oOff:oOff+m*n], a[aOff:aOff+m*k], bb[bOff:bOff+k*n], rowStart, rowEnd, m, k, n)
			}); err != nil {
				return err
			}
		}
		return writeSIMDFloat32(call.Outputs[0], dst)
	}
	a, err := readSIMDFloat64(call.Inputs[0], batch*m*k)
	if err != nil {
		return err
	}
	bb, err := readSIMDFloat64(call.Inputs[1], batch*k*n)
	if err != nil {
		return err
	}
	dst := make([]float64, int(batch*m*n))
	for bi := int64(0); bi < batch; bi++ {
		aOff, bOff, oOff := bi*m*k, bi*k*n, bi*m*n
		if err := backend.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
			return simdMatMulFloat64(ctx, dst[oOff:oOff+m*n], a[aOff:aOff+m*k], bb[bOff:bOff+k*n], rowStart, rowEnd, m, k, n)
		}); err != nil {
			return err
		}
	}
	return writeSIMDFloat64(call.Outputs[0], dst)
}

// executeFusedBinaryFloat32 menjalankan pola fused biner (relu(a+b) atau
// sigmoid(a+b)) kontigu dalam satu lintasan SIMD tanpa tensor intermediate.
// Penulisan langsung ke view output hanya bila output tidak overlap dengan
// kedua input; bila overlap, hasil dihitung ke buffer dst lalu ditulis
// setelah semua pembacaan selesai.
