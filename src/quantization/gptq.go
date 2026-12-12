package quantization

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// GPTQConfig mendeskripsikan subset GPTQ yang didekode DequantizeGPTQWeight.
// Bits yang didukung adalah 2, 4, dan 8; group size harus membagi dimensi
// input (nilai umum 16/32/64/128 didukung oleh konstruksi yang sama).
// Konfigurasi di luar subset ini ditolak secara eksplisit.
type GPTQConfig struct {
	Bits      int  `json:"bits"`
	GroupSize int  `json:"group_size"`
	DescAct   bool `json:"desc_act"`
	// Sparse menyatakan varian GPTQ sparse terstruktur (mis. 2:4). Varian
	// itu memakai packing bitmask yang berbeda dan tidak didukung;
	// menyetelnya adalah error eksplisit, bukan tebakan tafsir.
	Sparse bool `json:"sparse,omitempty"`
	// QzerosPackedAlongOutput menyatakan varian producer kedua untuk
	// qzeros: terpaket sepanjang sumbu output sebagai
	// [groups, out/packFactor] (sensus fixture terpin T41.2:
	// Qwen2.5-0.5B-Instruct-GPTQ-Int4). Default false adalah layout
	// kelompok-grup [ceil(groups/packFactor), out]. Konvensi nilai
	// tersimpan (zero_point-1) sama untuk kedua varian; yang berbeda
	// hanya sumbu packing kata-nya. Varian dipilih eksplisit oleh
	// pemanggil — bentuk tensor yang ambigu tidak pernah ditebak.
	QzerosPackedAlongOutput bool `json:"qzeros_packed_along_output,omitempty"`
}

// DequantizeGPTQWeight mendekode satu bobot Linear GPTQ menjadi tensor
// float32 dalam tata letak nn.Linear [out, in].
//
// Tata letak penyimpanan subset ini (sesuai checkpoint GPTQ/AutoGPTQ):
//   - qweight int32 [in/packFactor, out] dengan packFactor = 32/bits:
//     nilai-nilai per int32 tersusun sepanjang sumbu input, nilai terendah
//     lebih dulu (baris packFactor*blok+k ada di slot k).
//   - scales float16/float32 [groups, out] dengan groups = in/groupSize.
//   - qzeros int32 dengan nilai tersimpan zero_point-1 (dekompresi
//     menambah kembali 1) dalam salah satu dari dua layout producer:
//     [ceil(groups/packFactor), out] terpaket sepanjang sumbu grup
//     (default), atau [groups, out/packFactor] terpaket sepanjang sumbu
//     output bila QzerosPackedAlongOutput. qzeros nil berarti simetris
//     dengan zero point 2^(bits-1).
//   - gidx int32 [in] opsional: indeks grup per baris input. Wajib ada bila
//     DescAct aktif; tanpa gidx grup dihitung sebagai baris/groupSize.
//
// Hasil adalah (q - zero) * scale per elemen, ditranspos ke [out, in].
// Ownership: hasil adalah owned (pemanggil menutupnya tepat sekali);
// tensor input adalah borrowed (tidak pernah ditutup fungsi ini dan
// tidak boleh disimpan melewati masa pakai pemiliknya). Bila error,
// tidak ada tensor yang dikembalikan dan tidak ada state yang ter-commit.
func DequantizeGPTQWeight(qweight, qzeros, scales, gidx *tensor.Tensor, cfg GPTQConfig) (*tensor.Tensor, error) {
	if cfg.Sparse {
		return nil, fmt.Errorf("%w: GPTQ sparse variant is unsupported; only the dense packed subset is implemented", errs.ErrUnsupportedOperation)
	}
	if cfg.Bits != 2 && cfg.Bits != 4 && cfg.Bits != 8 {
		return nil, fmt.Errorf("%w: GPTQ bits %d is unsupported; only 2/4/8-bit subset is implemented", errs.ErrUnsupportedOperation, cfg.Bits)
	}
	packFactor := int64(32 / cfg.Bits)
	valueMask := uint32(1<<uint(cfg.Bits) - 1)
	if qweight == nil || scales == nil {
		return nil, fmt.Errorf("%w: GPTQ qweight and scales are required", errs.ErrInvalidArgument)
	}
	if cfg.DescAct && gidx == nil {
		return nil, fmt.Errorf("%w: GPTQ desc_act requires g_idx", errs.ErrInvalidArgument)
	}
	if !cfg.DescAct && gidx != nil {
		return nil, fmt.Errorf("%w: GPTQ g_idx is present but desc_act is false; refusing to apply activation-order grouping implicitly (set DescAct=true to use g_idx)", errs.ErrInvalidArgument)
	}

	qDims, err := gptqTensorDims("qweight", qweight)
	if err != nil {
		return nil, err
	}
	if len(qDims) != 2 {
		return nil, fmt.Errorf("%w: GPTQ qweight rank %d, want 2", errs.ErrInvalidArgument, len(qDims))
	}
	packedIn, outFeatures := qDims[0], qDims[1]
	inFeatures := packedIn * packFactor
	if packedIn <= 0 || outFeatures <= 0 {
		return nil, fmt.Errorf("%w: GPTQ qweight shape [%d %d] is invalid", errs.ErrInvalidArgument, packedIn, outFeatures)
	}
	groupSize := int64(cfg.GroupSize)
	if cfg.GroupSize == -1 {
		groupSize = inFeatures
	}
	if groupSize <= 0 || inFeatures%groupSize != 0 {
		return nil, fmt.Errorf("%w: GPTQ group size %d does not divide input features %d", errs.ErrInvalidArgument, cfg.GroupSize, inFeatures)
	}
	groups := inFeatures / groupSize

	scaleValues, err := gptqScaleValues("GPTQ", scales, groups, outFeatures)
	if err != nil {
		return nil, err
	}
	qValues, err := tensor.Read[int32](qweight)
	if err != nil {
		return nil, fmt.Errorf("GPTQ qweight: %w", err)
	}
	var zeroValues []int32
	if qzeros != nil {
		zDims, err := gptqTensorDims("qzeros", qzeros)
		if err != nil {
			return nil, err
		}
		if cfg.QzerosPackedAlongOutput {
			if outFeatures%packFactor != 0 {
				return nil, fmt.Errorf("%w: GPTQ qzeros packed along output requires out features %d divisible by pack factor %d", errs.ErrInvalidArgument, outFeatures, packFactor)
			}
			if len(zDims) != 2 || zDims[0] != groups || zDims[1] != outFeatures/packFactor {
				return nil, fmt.Errorf("%w: GPTQ qzeros shape %v, want [%d %d]", errs.ErrInvalidArgument, zDims, groups, outFeatures/packFactor)
			}
		} else {
			wantRows := (groups + packFactor - 1) / packFactor
			if len(zDims) != 2 || zDims[0] != wantRows || zDims[1] != outFeatures {
				return nil, fmt.Errorf("%w: GPTQ qzeros shape %v, want [%d %d]", errs.ErrInvalidArgument, zDims, wantRows, outFeatures)
			}
		}
		zeroValues, err = tensor.Read[int32](qzeros)
		if err != nil {
			return nil, fmt.Errorf("GPTQ qzeros: %w", err)
		}
	}
	var groupIndex []int32
	if gidx != nil {
		gDims, err := gptqTensorDims("g_idx", gidx)
		if err != nil {
			return nil, err
		}
		if len(gDims) != 1 || gDims[0] != inFeatures {
			return nil, fmt.Errorf("%w: GPTQ g_idx shape %v, want [%d]", errs.ErrInvalidArgument, gDims, inFeatures)
		}
		groupIndex, err = tensor.Read[int32](gidx)
		if err != nil {
			return nil, fmt.Errorf("GPTQ g_idx: %w", err)
		}
		for row, g := range groupIndex {
			if g < 0 || int64(g) >= groups {
				return nil, fmt.Errorf("%w: GPTQ g_idx[%d]=%d is outside [0,%d)", errs.ErrInvalidArgument, row, g, groups)
			}
		}
	}

	outCount, err := checkedFloat32Count(outFeatures, inFeatures, "GPTQ dequantize")
	if err != nil {
		return nil, err
	}
	out := make([]float32, outCount)
	for col := int64(0); col < outFeatures; col++ {
		for row := int64(0); row < inFeatures; row++ {
			packedRow := row / packFactor
			nibble := (uint32(qValues[packedRow*outFeatures+col]) >> (uint(cfg.Bits) * uint(row%packFactor))) & valueMask
			group := row / groupSize
			if groupIndex != nil {
				group = int64(groupIndex[row])
			}
			zeroPoint := int32(1 << uint(cfg.Bits-1))
			if zeroValues != nil {
				var stored uint32
				if cfg.QzerosPackedAlongOutput {
					stored = (uint32(zeroValues[group*(outFeatures/packFactor)+col/packFactor]) >> (uint(cfg.Bits) * uint(col%packFactor))) & valueMask
				} else {
					stored = (uint32(zeroValues[(group/packFactor)*outFeatures+col]) >> (uint(cfg.Bits) * uint(group%packFactor))) & valueMask
				}
				zeroPoint = int32(stored) + 1
			}
			scale := scaleValues[group*outFeatures+col]
			out[col*inFeatures+row] = float32(int32(nibble)-zeroPoint) * scale
		}
	}
	result, err := tensor.From(out, outFeatures, inFeatures)
	if err != nil {
		return nil, err
	}
	return result, nil
}

func gptqTensorDims(name string, value *tensor.Tensor) ([]int64, error) {
	metadata, err := value.Metadata()
	if err != nil {
		return nil, fmt.Errorf("GPTQ %s: %w", name, err)
	}
	return metadata.Shape().Dims(), nil
}

func gptqScaleValues(scheme string, scales *tensor.Tensor, groups, outFeatures int64) ([]float32, error) {
	dims, err := gptqTensorDims("scales", scales)
	if err != nil {
		return nil, err
	}
	if len(dims) != 2 || dims[0] != groups || dims[1] != outFeatures {
		return nil, fmt.Errorf("%w: %s scales shape %v, want [%d %d]", errs.ErrInvalidArgument, scheme, dims, groups, outFeatures)
	}
	metadata, err := scales.Metadata()
	if err != nil {
		return nil, fmt.Errorf("%s scales: %w", scheme, err)
	}
	var values []float32
	switch metadata.DType() {
	case dtype.Float16:
		bits, err := tensor.Read[tensor.Float16Bits](scales)
		if err != nil {
			return nil, fmt.Errorf("%s scales: %w", scheme, err)
		}
		values = make([]float32, len(bits))
		for i, b := range bits {
			values[i] = Float16ToFloat32(b)
		}
	case dtype.Float32:
		values, err = tensor.Read[float32](scales)
		if err != nil {
			return nil, fmt.Errorf("%s scales: %w", scheme, err)
		}
	default:
		return nil, fmt.Errorf("%w: %s scales dtype %s, want float16 or float32", errs.ErrUnsupportedDType, scheme, metadata.DType())
	}
	for i, value := range values {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			return nil, fmt.Errorf("%w: %s scales value %d is not finite", errs.ErrInvalidArgument, scheme, i)
		}
	}
	return values, nil
}
