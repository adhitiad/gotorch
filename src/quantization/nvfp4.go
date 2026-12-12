package quantization

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// NVFP4 adalah format dua tahap NVIDIA: elemen E2M1 (sama seperti MXFP4)
// dalam grup 16 elemen dengan skala mikro FP8 E4M3FN per grup, lalu
// skala global float32 per tensor. File ini hanya menyediakan
// dekuantisasi referensi Pure Go; tidak ada klaim eksekusi perangkat
// keras (T41.6 butir 4) dan tidak ada kernel teroptimasi.
const NVFP4GroupSize = 16

// NVFP4Config mengontrol dekuantisasi NVFP4. InFeatures nol berarti
// diturunkan persis dari bentuk terpaket (in = packedCols*2); nilai
// positif menyatakan kolom logis termasuk grup mikro parsial terakhir.
type NVFP4Config struct {
	InFeatures int64 `json:"in_features,omitempty"`
}

// DequantizeNVFP4Weight mendekode satu bobot Linear NVFP4 menjadi tensor
// float32 [out, in]:
//   - packed: Uint8 [out, ceil(in/2)], dua elemen E2M1 per byte,
//     nibble rendah lebih dulu.
//   - microScales: Uint8 [out, ceil(in/16)] byte FP8 E4M3FN per grup 16.
//   - globalScale: float32 finite tidak negatif (nol menghasilkan nol).
//
// Nilai adalah E2M1(code) * E4M3FN(microByte) * globalScale. Byte mikro
// NaN E4M3FN (0x7F/0xFF) mempropagasikan NaN ke elemen grupnya — semantik
// decode, bukan error. Ownership: hasil owned (pemanggil menutupnya tepat
// sekali); input borrowed. Pada error tidak ada tensor yang dikembalikan.
func DequantizeNVFP4Weight(packed, microScales *tensor.Tensor, globalScale float32, cfg NVFP4Config) (*tensor.Tensor, error) {
	if err := validateFP8Scale(globalScale); err != nil {
		return nil, fmt.Errorf("NVFP4 global scale: %w", err)
	}
	if packed == nil || microScales == nil {
		return nil, fmt.Errorf("%w: NVFP4 packed weights and micro scales are required", errs.ErrInvalidArgument)
	}
	if cfg.InFeatures < 0 {
		return nil, fmt.Errorf("%w: NVFP4 in features %d must not be negative", errs.ErrInvalidArgument, cfg.InFeatures)
	}
	packedValues, packedDims, err := mxfp4Uint8Values("packed", packed)
	if err != nil {
		return nil, err
	}
	microValues, microDims, err := mxfp4Uint8Values("micro scales", microScales)
	if err != nil {
		return nil, err
	}
	if len(packedDims) != 2 || len(microDims) != 2 {
		return nil, fmt.Errorf("%w: NVFP4 packed shape %v and micro scales shape %v must both be rank 2", errs.ErrInvalidArgument, packedDims, microDims)
	}
	outFeatures, packedCols := packedDims[0], packedDims[1]
	if microDims[0] != outFeatures {
		return nil, fmt.Errorf("%w: NVFP4 micro scales shape %v does not match packed out features %d", errs.ErrInvalidArgument, microDims, outFeatures)
	}
	if outFeatures <= 0 || packedCols <= 0 {
		return nil, fmt.Errorf("%w: NVFP4 packed shape %v is invalid", errs.ErrInvalidArgument, packedDims)
	}
	inFeatures := cfg.InFeatures
	if inFeatures == 0 {
		inFeatures = packedCols * 2
	}
	wantPackedCols := (inFeatures + 1) / 2
	wantMicroCols := (inFeatures + NVFP4GroupSize - 1) / NVFP4GroupSize
	if packedCols != wantPackedCols || microDims[1] != wantMicroCols {
		return nil, fmt.Errorf("%w: NVFP4 packed shape %v and micro scales shape %v do not match in features %d (want packed cols %d, micro cols %d)",
			errs.ErrInvalidArgument, packedDims, microDims, inFeatures, wantPackedCols, wantMicroCols)
	}
	outCount, err := checkedFloat32Count(outFeatures, inFeatures, "NVFP4 dequantize")
	if err != nil {
		return nil, err
	}
	out := make([]float32, outCount)
	for row := int64(0); row < outFeatures; row++ {
		for col := int64(0); col < inFeatures; col++ {
			word := packedValues[row*packedCols+col/2]
			var code uint8
			if col%2 == 0 {
				code = word & 0x0F
			} else {
				code = word >> 4
			}
			micro := decodeFP8E4M3FN(microValues[row*wantMicroCols+col/NVFP4GroupSize])
			out[row*inFeatures+col] = DecodeE2M1Value(code) * micro * globalScale
		}
	}
	return tensor.From(out, outFeatures, inFeatures)
}
