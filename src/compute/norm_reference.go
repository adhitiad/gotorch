package compute

import (
	"context"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// validLayerNormEpsilon melaporkan epsilon normalisasi yang dapat dieksekusi:
// positif dan finite. Nilai nol/negatif/NaN/Inf ditolak backend.
func validLayerNormEpsilon(epsilon float64) bool {
	return epsilon > 0 && !math.IsNaN(epsilon) && !math.IsInf(epsilon, 0)
}

// layerNormParams menghitung mean dan inverse standard deviation (varian
// biased) satu baris, persis rumus eager nn.layerNormData: mean lalu
// mean((x-mean)^2), inverse = 1/sqrt(var+epsilon). Baris kosong menghasilkan
// NaN seperti pembagian 0/0 eager.
func layerNormParams(row []float64, epsilon float64) (mean, inverse float64) {
	var sum float64
	for _, value := range row {
		sum += value
	}
	mean = sum / float64(len(row))
	var variance float64
	for _, value := range row {
		difference := value - mean
		variance += difference * difference
	}
	variance /= float64(len(row))
	inverse = 1 / math.Sqrt(variance+epsilon)
	return mean, inverse
}

// roundToStorage membulatkan nilai float64 ke presisi dtype storage lalu
// mengembalikannya sebagai float64. Kernel fused memakai ini agar hasil antara
// identik dengan output layer_norm yang dimaterialisasi sebelum matmul.
func roundToStorage(dt dtype.DType, value float64) float64 {
	if dt == dtype.Float64 {
		return value
	}
	var raw [8]byte
	buf := raw[:dtBytes(dt)]
	encodeFloat(dt, value, buf)
	rounded, err := decodeFloat(dt, buf)
	if err != nil {
		return value
	}
	return rounded
}

// contiguousRowMajorStrides melaporkan apakah strides persis row-major
// contiguous untuk dims, sehingga staging linear atas storage aman dipakai.
func contiguousRowMajorStrides(strides, dims []int64) bool {
	expected := int64(1)
	for i := len(dims) - 1; i >= 0; i-- {
		if strides[i] != expected {
			return false
		}
		expected *= dims[i]
	}
	return true
}

// readRank1 menyalin parameter rank-1 (gamma/beta) ke []float64 sekali per
// invokasi; nilainya tidak bergantung baris.
func readRank1(arg Argument, count int64, dt dtype.DType, raw []byte) ([]float64, error) {
	strides := arg.Metadata.Strides()
	values := make([]float64, count)
	coords := []int64{0}
	for i := int64(0); i < count; i++ {
		coords[0] = i
		value, err := readFloatAt(arg, strides, coords, dt, raw)
		if err != nil {
			return nil, err
		}
		values[i] = value
	}
	return values, nil
}

// executeLayerNorm menjalankan layer_norm reference: normalisasi atas sumbu
// terakhir dengan gamma/beta rank-1, output berbentuk sama dengan input.
func (b *ReferenceCPUBackend) executeLayerNorm(ctx context.Context, spec KernelSpec, call Invocation, out Argument) error {
	if outputAliasesAnyInput(out, call.Inputs) {
		return fmt.Errorf("%w: in-place aliased layer_norm output is not supported; use a separate output storage", errs.ErrInvalidArgument)
	}
	x := call.Inputs[0]
	dims := x.Metadata.Shape().Dims()
	rank := len(dims)
	features := dims[rank-1]
	rows := int64(1)
	for _, dim := range dims[:rank-1] {
		rows *= dim
	}
	var raw [8]byte
	buf := raw[:dtBytes(spec.DType)]
	gamma, err := readRank1(call.Inputs[1], features, spec.DType, buf)
	if err != nil {
		return fmt.Errorf("layer_norm gamma: %w", err)
	}
	beta, err := readRank1(call.Inputs[2], features, spec.DType, buf)
	if err != nil {
		return fmt.Errorf("layer_norm beta: %w", err)
	}
	xStrides := x.Metadata.Strides()
	outStrides := out.Metadata.Strides()
	return b.parallelFor(ctx, rows, func(start, end int64) error {
		row := make([]float64, features)
		coords := make([]int64, rank)
		var workerRaw [8]byte
		workerBuf := workerRaw[:dtBytes(spec.DType)]
		for r := start; r < end; r++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			if rank > 1 {
				if err := linearToCoords(dims[:rank-1], r, coords[:rank-1]); err != nil {
					return err
				}
			}
			for k := int64(0); k < features; k++ {
				coords[rank-1] = k
				value, err := readFloatAt(x, xStrides, coords, spec.DType, workerBuf)
				if err != nil {
					return err
				}
				row[k] = value
			}
			mean, inverse := layerNormParams(row, spec.Epsilon)
			for k := int64(0); k < features; k++ {
				coords[rank-1] = k
				value := gamma[k]*((row[k]-mean)*inverse) + beta[k]
				encodeFloat(spec.DType, value, workerBuf)
				if err := writeFloatAt(out, outStrides, coords, workerBuf); err != nil {
					return err
				}
			}
		}
		return nil
	})
}

// executeFusedLayerNormMatMul menjalankan fused_layer_norm_matmul reference:
// layer_norm(x, gamma, beta) lalu matmul dengan bobot rank-2. Nilai ternormalisasi
// dibulatkan ke dtype storage sebelum dikalikan, sehingga hasilnya identik
// dengan mengeksekusi layer_norm lalu matmul sebagai dua kernel terpisah.
func (b *ReferenceCPUBackend) executeFusedLayerNormMatMul(ctx context.Context, spec KernelSpec, call Invocation, out Argument) error {
	if outputAliasesAnyInput(out, call.Inputs) {
		return fmt.Errorf("%w: in-place aliased fused_layer_norm_matmul output is not supported; use a separate output storage", errs.ErrInvalidArgument)
	}
	x := call.Inputs[0]
	weight := call.Inputs[3]
	xDims := x.Metadata.Shape().Dims()
	wDims := weight.Metadata.Shape().Dims()
	rows, features, cols := xDims[0], xDims[1], wDims[1]
	var raw [8]byte
	buf := raw[:dtBytes(spec.DType)]
	gamma, err := readRank1(call.Inputs[1], features, spec.DType, buf)
	if err != nil {
		return fmt.Errorf("fused_layer_norm_matmul gamma: %w", err)
	}
	beta, err := readRank1(call.Inputs[2], features, spec.DType, buf)
	if err != nil {
		return fmt.Errorf("fused_layer_norm_matmul beta: %w", err)
	}
	// Staging bobot sekali menukar satu salinan float64 dengan pembacaan
	// storage berulang per elemen pada loop akumulasi. Hanya dipakai bila
	// layout benar-benar row-major contiguous dan ukurannya di bawah ambang.
	var weights []float64
	if weight.Metadata.Layout() == tensor.LayoutContiguous &&
		contiguousRowMajorStrides(weight.Metadata.Strides(), wDims) {
		if staged, ok := readStageFloats(weight, spec.DType); ok {
			weights = staged
		}
	}
	xStrides := x.Metadata.Strides()
	wStrides := weight.Metadata.Strides()
	outStrides := out.Metadata.Strides()
	return b.parallelFor(ctx, rows, func(start, end int64) error {
		row := make([]float64, features)
		normalized := make([]float64, features)
		accumulator := make([]float64, cols)
		var workerRaw [8]byte
		workerBuf := workerRaw[:dtBytes(spec.DType)]
		for r := start; r < end; r++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			for k := int64(0); k < features; k++ {
				value, err := readFloatAt(x, xStrides, []int64{r, k}, spec.DType, workerBuf)
				if err != nil {
					return err
				}
				row[k] = value
			}
			mean, inverse := layerNormParams(row, spec.Epsilon)
			for k := int64(0); k < features; k++ {
				normalized[k] = roundToStorage(spec.DType, gamma[k]*((row[k]-mean)*inverse)+beta[k])
			}
			for c := range accumulator {
				accumulator[c] = 0
			}
			for k := int64(0); k < features; k++ {
				value := normalized[k]
				if weights != nil {
					base := k * cols
					for c := int64(0); c < cols; c++ {
						accumulator[c] += value * weights[base+c]
					}
					continue
				}
				for c := int64(0); c < cols; c++ {
					w, err := readFloatAt(weight, wStrides, []int64{k, c}, spec.DType, workerBuf)
					if err != nil {
						return err
					}
					accumulator[c] += value * w
				}
			}
			for c := int64(0); c < cols; c++ {
				encodeFloat(spec.DType, accumulator[c], workerBuf)
				if err := writeFloatAt(out, outStrides, []int64{r, c}, workerBuf); err != nil {
					return err
				}
			}
		}
		return nil
	})
}
