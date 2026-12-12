package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Validasi tensor-set memeriksa metadata terhadap bentuk dan dtype
// tensor terpaket yang sudah dimuat — tanpa membaca nilai bobot dan tanpa
// mengalokasikan tensor hasil, kecuali pemeriksaan nilai kecil yang
// menentukan kontrak: q_groups/qzeros/g_idx GPTQ-EXL2 (dibaca terbatas
// pada tensor yang sudah dialokasikan pemanggil). Ketidakcocokan ditolak
// di sini, sebelum decoder mana pun mulai, sehingga varian yang tidak
// kompatibel dengan kontrak metadata tidak pernah mencapai alokasi
// dekuantisasi.
//
// Semantik ownership untuk ketiga fungsi Validate* dan ketiga fungsi
// Decode*: tensor input adalah borrowed (tidak pernah ditutup dan tidak
// boleh disimpan melewati masa pakai pemiliknya). Hasil Decode* adalah
// owned: pemanggil menutupnya tepat sekali. Pada kegagalan, tidak ada
// tensor yang dikembalikan dan tensor input tetap apa adanya.

// ValidateGPTQLinearTensors memeriksa metadata GPTQ terhadap tensor
// <prefix>.qweight/.qzeros/.scales/.g_idx. Aturan kehadiran mengikuti
// kontrak metadata: asimetris mewajibkan qzeros ada; simetris
// memperbolehkannya absen atau hadir dengan semua kode konstan di
// midpoint pada layout yang dinyatakan (pola producer GPTQModel pada
// fixture terpin T41.2). DescAct mewajibkan g_idx ada; g_idx yang hadir
// tanpa DescAct hanya diterima bila nilainya terbukti sekuensial
// (row/groupSize), yaitu ekuivalen persis dengan grouping default.
func ValidateGPTQLinearTensors(meta GPTQLinearMetadata, tensors map[string]*tensor.Tensor, prefix string) error {
	if err := meta.Validate(); err != nil {
		return err
	}
	prefix, err := validateQuantizedPrefix(prefix)
	if err != nil {
		return err
	}
	qweight, err := quantizedTensor(tensors, prefix, ".qweight", true)
	if err != nil {
		return err
	}
	scales, err := quantizedTensor(tensors, prefix, ".scales", true)
	if err != nil {
		return err
	}
	qzeros, err := quantizedTensor(tensors, prefix, ".qzeros", false)
	if err != nil {
		return err
	}
	gidx, err := quantizedTensor(tensors, prefix, ".g_idx", false)
	if err != nil {
		return err
	}
	if !meta.Symmetric && qzeros == nil {
		return fmt.Errorf("%w: GPTQ asymmetric metadata requires tensor %q", errs.ErrInvalidArgument, prefix+".qzeros")
	}
	if meta.DescAct && gidx == nil {
		return fmt.Errorf("%w: GPTQ desc_act metadata requires tensor %q", errs.ErrInvalidArgument, prefix+".g_idx")
	}
	if err := requireQuantizedDType("GPTQ", prefix+".qweight", qweight, dtype.Int32); err != nil {
		return err
	}
	if qzeros != nil {
		if err := requireQuantizedDType("GPTQ", prefix+".qzeros", qzeros, dtype.Int32); err != nil {
			return err
		}
	}
	if gidx != nil {
		if err := requireQuantizedDType("GPTQ", prefix+".g_idx", gidx, dtype.Int32); err != nil {
			return err
		}
	}
	if err := requireQuantizedScalesDType("GPTQ", prefix+".scales", scales); err != nil {
		return err
	}
	qDims, err := quantizedTensorDims(prefix+".qweight", qweight)
	if err != nil {
		return err
	}
	if len(qDims) != 2 {
		return fmt.Errorf("%w: GPTQ qweight rank %d, want 2", errs.ErrInvalidArgument, len(qDims))
	}
	packedIn, outFeatures := qDims[0], qDims[1]
	packFactor := int64(32 / meta.Bits)
	inFeatures, err := checkedQuantizedMul(packedIn, packFactor, "GPTQ input features")
	if err != nil {
		return err
	}
	if packedIn <= 0 || outFeatures <= 0 {
		return fmt.Errorf("%w: GPTQ qweight shape [%d %d] is invalid", errs.ErrInvalidArgument, packedIn, outFeatures)
	}
	groupSize := meta.GroupSize
	if groupSize == -1 {
		groupSize = inFeatures
	}
	if inFeatures%groupSize != 0 {
		return fmt.Errorf("%w: GPTQ group size %d does not divide input features %d", errs.ErrInvalidArgument, groupSize, inFeatures)
	}
	groups := inFeatures / groupSize
	if err := requireQuantizedShape("GPTQ", prefix+".scales", scales, groups, outFeatures); err != nil {
		return err
	}
	if qzeros != nil {
		if meta.QzerosPackedAlongOutput {
			if outFeatures%packFactor != 0 {
				return fmt.Errorf("%w: GPTQ qzeros packed along output requires out features %d divisible by pack factor %d", errs.ErrInvalidArgument, outFeatures, packFactor)
			}
			if err := requireQuantizedShape("GPTQ", prefix+".qzeros", qzeros, groups, outFeatures/packFactor); err != nil {
				return err
			}
		} else {
			wantRows := (groups + packFactor - 1) / packFactor
			if err := requireQuantizedShape("GPTQ", prefix+".qzeros", qzeros, wantRows, outFeatures); err != nil {
				return err
			}
		}
		if meta.Symmetric {
			constant, err := gptqQzerosConstantMidpoint(meta, qzeros, groups, outFeatures, packFactor)
			if err != nil {
				return err
			}
			if !constant {
				return fmt.Errorf("%w: GPTQ symmetric metadata but tensor %q codes are not constant at the midpoint; checkpoint is asymmetric or uses another zero-point convention", errs.ErrInvalidArgument, prefix+".qzeros")
			}
		}
	}
	if gidx != nil {
		if err := requireQuantizedShape("GPTQ", prefix+".g_idx", gidx, inFeatures); err != nil {
			return err
		}
		if !meta.DescAct {
			sequential, err := gptqGidxSequential(gidx, groupSize)
			if err != nil {
				return err
			}
			if !sequential {
				return fmt.Errorf("%w: GPTQ g_idx present but desc_act is false and indices are not the sequential grouping; refusing to apply activation-order grouping implicitly (set DescAct=true to use g_idx)", errs.ErrInvalidArgument)
			}
		}
	}
	_, err = checkedQuantizedMul(outFeatures, inFeatures, "GPTQ dequantized element count")
	return err
}

// ValidateAWQLinearTensors memeriksa metadata AWQ GEMM terhadap tensor
// <prefix>.qweight/.qzeros/.scales.
func ValidateAWQLinearTensors(meta AWQLinearMetadata, tensors map[string]*tensor.Tensor, prefix string) error {
	if err := meta.Validate(); err != nil {
		return err
	}
	prefix, err := validateQuantizedPrefix(prefix)
	if err != nil {
		return err
	}
	qweight, err := quantizedTensor(tensors, prefix, ".qweight", true)
	if err != nil {
		return err
	}
	qzeros, err := quantizedTensor(tensors, prefix, ".qzeros", true)
	if err != nil {
		return err
	}
	scales, err := quantizedTensor(tensors, prefix, ".scales", true)
	if err != nil {
		return err
	}
	for name, value := range map[string]*tensor.Tensor{prefix + ".qweight": qweight, prefix + ".qzeros": qzeros} {
		if err := requireQuantizedDType("AWQ", name, value, dtype.Int32); err != nil {
			return err
		}
	}
	if err := requireQuantizedScalesDType("AWQ", prefix+".scales", scales); err != nil {
		return err
	}
	qDims, err := quantizedTensorDims(prefix+".qweight", qweight)
	if err != nil {
		return err
	}
	if len(qDims) != 2 {
		return fmt.Errorf("%w: AWQ qweight rank %d, want 2", errs.ErrInvalidArgument, len(qDims))
	}
	inFeatures, packedOut := qDims[0], qDims[1]
	packFactor := int64(32 / meta.Bits)
	outFeatures, err := checkedQuantizedMul(packedOut, packFactor, "AWQ output features")
	if err != nil {
		return err
	}
	if inFeatures <= 0 || packedOut <= 0 {
		return fmt.Errorf("%w: AWQ qweight shape %v is invalid", errs.ErrInvalidArgument, qDims)
	}
	groupSize := meta.GroupSize
	if groupSize == -1 {
		groupSize = inFeatures
	}
	if inFeatures%groupSize != 0 {
		return fmt.Errorf("%w: AWQ group size %d does not divide input features %d", errs.ErrInvalidArgument, groupSize, inFeatures)
	}
	groups := inFeatures / groupSize
	if err := requireQuantizedShape("AWQ", prefix+".qzeros", qzeros, groups, packedOut); err != nil {
		return err
	}
	if err := requireQuantizedShape("AWQ", prefix+".scales", scales, groups, outFeatures); err != nil {
		return err
	}
	_, err = checkedQuantizedMul(outFeatures, inFeatures, "AWQ dequantized element count")
	return err
}

// DecodeEXL2LinearWeightWithMetadata adalah padanan EXL2 dari
// DecodeGPTQLinearWeightWithMetadata.
func DecodeEXL2LinearWeightWithMetadata(tensors map[string]*tensor.Tensor, prefix string, meta EXL2LinearMetadata) (*tensor.Tensor, error) {
	if err := ValidateEXL2LinearTensors(meta, tensors, prefix); err != nil {
		return nil, err
	}
	return DequantizeEXL2LinearWeight(tensors, prefix, meta.Config())
}

func quantizedTensorDims(name string, value *tensor.Tensor) ([]int64, error) {
	metadata, err := value.Metadata()
	if err != nil {
		return nil, fmt.Errorf("quantized tensor %s: %w", name, err)
	}
	return metadata.Shape().Dims(), nil
}

func requireQuantizedDType(scheme, name string, value *tensor.Tensor, want dtype.DType) error {
	metadata, err := value.Metadata()
	if err != nil {
		return fmt.Errorf("%s tensor %s: %w", scheme, name, err)
	}
	if metadata.DType() != want {
		return fmt.Errorf("%w: %s tensor %s dtype %s, want %s", errs.ErrUnsupportedDType, scheme, name, metadata.DType(), want)
	}
	return nil
}

func requireQuantizedScalesDType(scheme, name string, value *tensor.Tensor) error {
	metadata, err := value.Metadata()
	if err != nil {
		return fmt.Errorf("%s tensor %s: %w", scheme, name, err)
	}
	if metadata.DType() != dtype.Float16 && metadata.DType() != dtype.Float32 {
		return fmt.Errorf("%w: %s tensor %s dtype %s, want float16 or float32", errs.ErrUnsupportedDType, scheme, name, metadata.DType())
	}
	return nil
}

func requireQuantizedShape(scheme, name string, value *tensor.Tensor, want ...int64) error {
	dims, err := quantizedTensorDims(name, value)
	if err != nil {
		return err
	}
	if len(dims) != len(want) {
		return fmt.Errorf("%w: %s tensor %s shape %v, want %v", errs.ErrInvalidArgument, scheme, name, dims, want)
	}
	for i := range want {
		if dims[i] != want[i] {
			return fmt.Errorf("%w: %s tensor %s shape %v, want %v", errs.ErrInvalidArgument, scheme, name, dims, want)
		}
	}
	return nil
}

func checkedQuantizedMul(a, b int64, what string) (int64, error) {
	if a < 0 || b < 0 || (a > 0 && b > maxSafetensorsInt64/a) {
		return 0, fmt.Errorf("%w: %s overflows", errs.ErrShapeOverflow, what)
	}
	return a * b, nil
}

func checkedQuantizedAdd(a, b int64, what string) (int64, error) {
	if a < 0 || b < 0 || a > maxSafetensorsInt64-b {
		return 0, fmt.Errorf("%w: %s overflows", errs.ErrShapeOverflow, what)
	}
	return a + b, nil
}
