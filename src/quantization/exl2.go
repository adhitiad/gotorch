package quantization

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// EXL2Config mendeskripsikan subset EXL2 yang didekode
// DequantizeEXL2Weight. GroupSizes dan OutFeatures berasal dari konfigurasi
// checkpoint (QParams yang dipilih saat konversi); bit-width per grup
// dibaca dari tensor q_groups checkpoint itu sendiri.
type EXL2Config struct {
	GroupSizes  []int64 `json:"group_sizes"`
	OutFeatures int64   `json:"out_features"`
	// Sparse menyatakan varian EXL2 sparsity. Varian itu memakai makna
	// baris tersimpan yang berbeda dan tidak didukung; menyetelnya adalah
	// error eksplisit, bukan tebakan tafsir.
	Sparse bool `json:"sparse,omitempty"`
}

// DequantizeEXL2Weight mendekode satu bobot Linear EXL2 menjadi tensor
// float32 [out, in] siap nn.Linear, murni dalam Go.
//
// Tata letak subset ini mengikuti format EXL2 upstream:
//   - q_weight int32 berpaket per kolom sebagai bitstream little-endian
//     per grup (pack_columns): nilai ke-t dalam grup menempati bit
//     [t*bits, (t+1)*bits) dari rangkaian kata grup tersebut.
//   - q_scale int32 [groups, paddedOut/8]: delapan skala 4-bit per kata
//     sepanjang kolom yang dipad ke kelipatan 32; nilai tersimpan adalah
//     qscale-1 dengan qscale dalam [1,16].
//   - q_scale_max float16 [groups]: skala efektif per (grup, kolom) adalah
//     qscale^2 * q_scale_max / 256, dihitung dengan pembulatan half yang
//     sama seperti referensi upstream.
//   - q_groups int16 [2*groups]: pasangan (bits, packedRowStart) per grup.
//   - q_invperm int32 [in]: permutasi invers urutan aktivasi; baris
//     terkuantisasi r dimiliki oleh baris logis asli yang menempatkannya
//     pada posisi r dalam permutasi ini.
//
// Nilai terdekode adalah (q - 2^(bits-1)) * scale untuk grup barisnya.
// Ownership: hasil adalah owned (pemanggil menutupnya tepat sekali);
// tensor input adalah borrowed (tidak pernah ditutup fungsi ini dan
// tidak boleh disimpan melewati masa pakai pemiliknya). Bila error,
// tidak ada tensor yang dikembalikan dan tidak ada state yang ter-commit.
func DequantizeEXL2Weight(qweight, qscale, qscaleMax, qgroups, qinvperm *tensor.Tensor, cfg EXL2Config) (*tensor.Tensor, error) {
	if cfg.Sparse {
		return nil, fmt.Errorf("%w: EXL2 sparse variant is unsupported; only the dense subset is implemented", errs.ErrUnsupportedOperation)
	}
	if qweight == nil || qscale == nil || qscaleMax == nil || qgroups == nil || qinvperm == nil {
		return nil, fmt.Errorf("%w: EXL2 q_weight, q_scale, q_scale_max, q_groups, and q_invperm are required", errs.ErrInvalidArgument)
	}
	if cfg.OutFeatures <= 0 {
		return nil, fmt.Errorf("%w: EXL2 out features must be positive", errs.ErrInvalidArgument)
	}
	if len(cfg.GroupSizes) == 0 {
		return nil, fmt.Errorf("%w: EXL2 group sizes are required", errs.ErrInvalidArgument)
	}
	var inFeatures int64
	for _, size := range cfg.GroupSizes {
		if size <= 0 {
			return nil, fmt.Errorf("%w: EXL2 group size %d must be positive", errs.ErrInvalidArgument, size)
		}
		inFeatures += size
	}
	paddedOut := (cfg.OutFeatures + 31) / 32 * 32

	qwDims, err := exl2Dims("q_weight", qweight)
	if err != nil {
		return nil, err
	}
	if len(qwDims) != 2 || qwDims[1] != paddedOut {
		return nil, fmt.Errorf("%w: EXL2 q_weight shape %v, want [packedRows %d]", errs.ErrInvalidArgument, qwDims, paddedOut)
	}
	qwValues, err := tensor.Read[int32](qweight)
	if err != nil {
		return nil, fmt.Errorf("EXL2 q_weight: %w", err)
	}

	invpermDims, err := exl2Dims("q_invperm", qinvperm)
	if err != nil {
		return nil, err
	}
	if len(invpermDims) != 1 || invpermDims[0] != inFeatures {
		return nil, fmt.Errorf("%w: EXL2 q_invperm shape %v, want [%d]", errs.ErrInvalidArgument, invpermDims, inFeatures)
	}
	invpermValues, err := tensor.Read[int32](qinvperm)
	if err != nil {
		return nil, fmt.Errorf("EXL2 q_invperm: %w", err)
	}
	originalOfPermuted := make([]int64, inFeatures)
	seenPermuted := make([]bool, inFeatures)
	for original, permutedPos := range invpermValues {
		if permutedPos < 0 || int64(permutedPos) >= inFeatures {
			return nil, fmt.Errorf("%w: EXL2 q_invperm[%d]=%d is outside [0,%d)", errs.ErrInvalidArgument, original, permutedPos, inFeatures)
		}
		if seenPermuted[permutedPos] {
			return nil, fmt.Errorf("%w: EXL2 q_invperm repeats permuted row %d", errs.ErrInvalidArgument, permutedPos)
		}
		seenPermuted[permutedPos] = true
		originalOfPermuted[permutedPos] = int64(original)
	}

	groupsDims, err := exl2Dims("q_groups", qgroups)
	if err != nil {
		return nil, err
	}
	if len(groupsDims) != 1 || groupsDims[0] != 2*int64(len(cfg.GroupSizes)) {
		return nil, fmt.Errorf("%w: EXL2 q_groups shape %v, want [%d]", errs.ErrInvalidArgument, groupsDims, 2*len(cfg.GroupSizes))
	}
	groupValues, err := tensor.Read[int16](qgroups)
	if err != nil {
		return nil, fmt.Errorf("EXL2 q_groups: %w", err)
	}
	maxDims, err := exl2Dims("q_scale_max", qscaleMax)
	if err != nil {
		return nil, err
	}
	if len(maxDims) != 1 || maxDims[0] != int64(len(cfg.GroupSizes)) {
		return nil, fmt.Errorf("%w: EXL2 q_scale_max shape %v, want [%d]", errs.ErrInvalidArgument, maxDims, len(cfg.GroupSizes))
	}
	maxBits, err := tensor.Read[tensor.Float16Bits](qscaleMax)
	if err != nil {
		return nil, fmt.Errorf("EXL2 q_scale_max: %w", err)
	}
	qsDims, err := exl2Dims("q_scale", qscale)
	if err != nil {
		return nil, err
	}
	wantScaleCols := paddedOut / 8
	if len(qsDims) != 2 || qsDims[0] != int64(len(cfg.GroupSizes)) || qsDims[1] != wantScaleCols {
		return nil, fmt.Errorf("%w: EXL2 q_scale shape %v, want [%d %d]", errs.ErrInvalidArgument, qsDims, len(cfg.GroupSizes), wantScaleCols)
	}
	scaleValues, err := tensor.Read[int32](qscale)
	if err != nil {
		return nil, fmt.Errorf("EXL2 q_scale: %w", err)
	}

	outCount, err := checkedFloat32Count(cfg.OutFeatures, inFeatures, "EXL2 dequantize")
	if err != nil {
		return nil, err
	}
	out := make([]float32, outCount)
	var permutedRow int64
	packedRowCursor := int64(0)
	for groupIndex, groupSize := range cfg.GroupSizes {
		bits := int64(groupValues[2*groupIndex])
		if bits != 2 && bits != 3 && bits != 4 && bits != 5 && bits != 6 && bits != 8 {
			return nil, fmt.Errorf("%w: EXL2 group %d bits %d is unsupported", errs.ErrUnsupportedOperation, groupIndex, bits)
		}
		startRow := int64(groupValues[2*groupIndex+1])
		bitsMask := uint32(1<<uint(bits) - 1)
		packedRows := (groupSize*bits + 31) / 32
		if startRow != packedRowCursor {
			return nil, fmt.Errorf("%w: EXL2 group %d starts at packed row %d, want %d", errs.ErrInvalidArgument, groupIndex, startRow, packedRowCursor)
		}
		if startRow+packedRows > qwDims[0] {
			return nil, fmt.Errorf("%w: EXL2 q_weight has %d packed rows but group %d requires %d more", errs.ErrInvalidArgument, qwDims[0], groupIndex, packedRows)
		}
		zeroPoint := int32(1 << uint(bits-1))
		scaleMax := Float16ToFloat32(maxBits[groupIndex])
		for col := int64(0); col < cfg.OutFeatures; col++ {
			qscale := exl2UnpackScale(scaleValues, int64(groupIndex), col, wantScaleCols)
			if qscale < 1 || qscale > 16 {
				return nil, fmt.Errorf("%w: EXL2 q_scale group %d column %d is %d, want [1,16]", errs.ErrInvalidArgument, groupIndex, col, qscale)
			}
			scale := exl2Scale(qscale, scaleMax)
			for localRow := int64(0); localRow < groupSize; localRow++ {
				bitPos := localRow * bits
				wordIndex := startRow + bitPos/32
				shift := uint(bitPos % 32)
				value := (uint32(qwValues[wordIndex*paddedOut+col]) >> shift) & bitsMask
				if shift+uint(bits) > 32 && wordIndex+1 < startRow+packedRows {
					value |= (uint32(qwValues[(wordIndex+1)*paddedOut+col]) << (32 - shift)) & bitsMask
				}
				original := originalOfPermuted[permutedRow+localRow]
				out[col*inFeatures+original] = float32(int32(value)-zeroPoint) * scale
			}
		}
		permutedRow += groupSize
		packedRowCursor += packedRows
	}
	if packedRowCursor != qwDims[0] {
		return nil, fmt.Errorf("%w: EXL2 q_weight has %d packed rows but groups require %d", errs.ErrInvalidArgument, qwDims[0], packedRowCursor)
	}
	return tensor.From(out, cfg.OutFeatures, inFeatures)
}

func exl2Dims(name string, value *tensor.Tensor) ([]int64, error) {
	metadata, err := value.Metadata()
	if err != nil {
		return nil, fmt.Errorf("EXL2 %s: %w", name, err)
	}
	return metadata.Shape().Dims(), nil
}

func exl2UnpackScale(values []int32, groupIndex, col, scaleCols int64) int32 {
	word := uint32(values[groupIndex*scaleCols+col/8])
	stored := (word >> (4 * uint(col%8))) & 0xF
	return int32(stored) + 1
}

// exl2Scale mereplikasi aritmetika half upstream: (qscale^2).half *
// (q_scale_max.half * (1/256).half), masing-masing dibulatkan ke half.
func exl2Scale(qscale int32, scaleMax float32) float32 {
	squared := Float16ToFloat32(Float32ToFloat16(float32(qscale * qscale)))
	scaledMax := Float16ToFloat32(Float32ToFloat16(scaleMax * (1.0 / 256)))
	return Float16ToFloat32(Float32ToFloat16(squared * scaledMax))
}
