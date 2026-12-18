package interop

import (
	"fmt"
	"github.com/adhitiad/gotorch/src/quantization"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Validasi dan penurunan metadata EXL2 (pecahan quantized_metadata_tensors.go):
// bentuk/dtype tensor-set EXL2 serta penurunan GroupSizes dari q_groups
// checkpoint itu sendiri (sensus fixture terpin T41.3).

// ValidateEXL2LinearTensors memeriksa metadata EXL2 terhadap tensor
// <prefix>.q_weight/.q_scale/.q_scale_max/.q_groups/.q_invperm. Berbeda
// dengan GPTQ/AWQ, panjang terpaket EXL2 bergantung pada bit width per grup
// yang tersimpan di nilai q_groups, sehingga validasi ini membaca tensor
// kecil itu (maksimum 2×jumlah grup nilai int16) dan memeriksa bits yang
// didukung, urutan startRow, dan total baris terpaket. Keabsahan nilai
// q_invperm sebagai permutasi tetap kewenangan decoder.
func ValidateEXL2LinearTensors(meta EXL2LinearMetadata, tensors map[string]*tensor.Tensor, prefix string) error {
	if err := meta.Validate(); err != nil {
		return err
	}
	prefix, err := validateQuantizedPrefix(prefix)
	if err != nil {
		return err
	}
	qweight, err := quantizedTensor(tensors, prefix, ".q_weight", true)
	if err != nil {
		return err
	}
	qscale, err := quantizedTensor(tensors, prefix, ".q_scale", true)
	if err != nil {
		return err
	}
	qscaleMax, err := quantizedTensor(tensors, prefix, ".q_scale_max", true)
	if err != nil {
		return err
	}
	qgroups, err := quantizedTensor(tensors, prefix, ".q_groups", true)
	if err != nil {
		return err
	}
	qinvperm, err := quantizedTensor(tensors, prefix, ".q_invperm", true)
	if err != nil {
		return err
	}
	for name, value := range map[string]*tensor.Tensor{
		prefix + ".q_weight": qweight, prefix + ".q_scale": qscale, prefix + ".q_invperm": qinvperm,
	} {
		if err := requireQuantizedDType("EXL2", name, value, dtype.Int32); err != nil {
			return err
		}
	}
	if err := requireQuantizedDType("EXL2", prefix+".q_scale_max", qscaleMax, dtype.Float16); err != nil {
		return err
	}
	if err := requireQuantizedDType("EXL2", prefix+".q_groups", qgroups, dtype.Int16); err != nil {
		return err
	}
	inFeatures, err := meta.InFeatures()
	if err != nil {
		return err
	}
	if meta.OutFeatures > maxSafetensorsInt64-31 {
		return fmt.Errorf("%w: EXL2 out features %d overflow padded output", errs.ErrShapeOverflow, meta.OutFeatures)
	}
	paddedOut := (meta.OutFeatures + 31) / 32 * 32
	groups := int64(len(meta.GroupSizes))
	if err := requireQuantizedShape("EXL2", prefix+".q_scale_max", qscaleMax, groups); err != nil {
		return err
	}
	if err := requireQuantizedShape("EXL2", prefix+".q_scale", qscale, groups, paddedOut/8); err != nil {
		return err
	}
	if err := requireQuantizedShape("EXL2", prefix+".q_invperm", qinvperm, inFeatures); err != nil {
		return err
	}
	if err := requireQuantizedShape("EXL2", prefix+".q_groups", qgroups, 2*groups); err != nil {
		return err
	}
	qwDims, err := quantizedTensorDims(prefix+".q_weight", qweight)
	if err != nil {
		return err
	}
	if len(qwDims) != 2 || qwDims[1] != paddedOut {
		return fmt.Errorf("%w: EXL2 q_weight shape %v, want [packedRows %d]", errs.ErrInvalidArgument, qwDims, paddedOut)
	}
	groupValues, err := tensor.Read[int16](qgroups)
	if err != nil {
		return fmt.Errorf("EXL2 q_groups: %w", err)
	}
	var packedRowCursor int64
	for groupIndex, groupSize := range meta.GroupSizes {
		bits := int64(groupValues[2*groupIndex])
		if bits != 2 && bits != 3 && bits != 4 && bits != 5 && bits != 6 && bits != 8 {
			return fmt.Errorf("%w: EXL2 group %d bits %d is unsupported", errs.ErrUnsupportedOperation, groupIndex, bits)
		}
		startRow := int64(groupValues[2*groupIndex+1])
		if startRow != packedRowCursor {
			return fmt.Errorf("%w: EXL2 group %d starts at packed row %d, want %d", errs.ErrInvalidArgument, groupIndex, startRow, packedRowCursor)
		}
		bitCount, err := checkedQuantizedMul(groupSize, bits, "EXL2 group bit count")
		if err != nil {
			return err
		}
		packedRows := (bitCount + 31) / 32
		packedRowCursor, err = checkedQuantizedAdd(packedRowCursor, packedRows, "EXL2 packed rows")
		if err != nil {
			return err
		}
	}
	if packedRowCursor != qwDims[0] {
		return fmt.Errorf("%w: EXL2 q_weight has %d packed rows but groups require %d", errs.ErrInvalidArgument, qwDims[0], packedRowCursor)
	}
	_, err = checkedQuantizedMul(meta.OutFeatures, inFeatures, "EXL2 dequantized element count")
	return err
}

// DecodeGPTQLinearWeightWithMetadata memvalidasi metadata dan tensor-set
// lebih dulu (tanpa alokasi hasil), lalu mendekode lewat jalur binding yang
// ada. Hasil owned; pemanggil menutupnya. Tensor input borrowed.
// Bila g_idx hadir sekuensial dengan DescAct=false (terbukti ekuivalen
// pada validasi), config decoder diset DescAct=true agar decoder
// menerapkannya secara identik dengan grouping default — tidak ada
// perubahan hasil, hanya penerimaan bentuk penyimpanan producer.
func DecodeGPTQLinearWeightWithMetadata(tensors map[string]*tensor.Tensor, prefix string, meta GPTQLinearMetadata) (*tensor.Tensor, error) {
	if err := ValidateGPTQLinearTensors(meta, tensors, prefix); err != nil {
		return nil, err
	}
	cfg, err := gptqEffectiveConfig(tensors, prefix, meta)
	if err != nil {
		return nil, err
	}
	return DequantizeGPTQLinearWeight(tensors, prefix, cfg)
}

// gptqEffectiveConfig menormalkan config GPTQ dari metadata dan kehadiran
// g_idx: g_idx yang ada menyiratkan desc_act untuk dekode (aturan yang sama
// untuk jalur dense dan packed).
func gptqEffectiveConfig(tensors map[string]*tensor.Tensor, prefix string, meta GPTQLinearMetadata) (quantization.GPTQConfig, error) {
	normalized, err := validateQuantizedPrefix(prefix)
	if err != nil {
		return quantization.GPTQConfig{}, err
	}
	cfg := meta.Config()
	if !cfg.DescAct {
		if _, present := tensors[normalized+".g_idx"]; present {
			cfg.DescAct = true
		}
	}
	return cfg, nil
}

// gptqQzerosConstantMidpoint memeriksa semua kode qzeros sama dengan
// 2^(bits-1)-1 tersimpan pada layout yang dinyatakan metadata.
// Bentuk tensor sudah divalidasi pemanggil; jumlah nilai dibatasi oleh
// tensor yang sudah dialokasikan pemanggil.
func gptqQzerosConstantMidpoint(meta GPTQLinearMetadata, qzeros *tensor.Tensor, groups, outFeatures, packFactor int64) (bool, error) {
	values, err := tensor.Read[int32](qzeros)
	if err != nil {
		return false, fmt.Errorf("GPTQ qzeros: %w", err)
	}
	want := uint32(1<<uint(meta.Bits-1) - 1)
	mask := uint32(1<<uint(meta.Bits) - 1)
	lanes := uint(packFactor)
	if meta.QzerosPackedAlongOutput {
		for _, word := range values {
			for lane := uint(0); lane < lanes; lane++ {
				if (uint32(word)>>(uint(meta.Bits)*lane))&mask != want {
					return false, nil
				}
			}
		}
		return true, nil
	}
	// Layout grup-packed: hanya lane yang memetakan ke
	// (group, col) nyata yang relevan; lane padding di baris terakhir
	// grup tidak menandakan titik-nol apa pun dan diabaikan.
	for group := int64(0); group < groups; group++ {
		for col := int64(0); col < outFeatures; col++ {
			word := values[(group/packFactor)*outFeatures+col]
			code := (uint32(word) >> (uint(meta.Bits) * uint(group%packFactor))) & mask
			if code != want {
				return false, nil
			}
		}
	}
	return true, nil
}

// gptqGidxSequential memeriksa g_idx == row/groupSize untuk semua baris.
func gptqGidxSequential(gidx *tensor.Tensor, groupSize int64) (bool, error) {
	values, err := tensor.Read[int32](gidx)
	if err != nil {
		return false, fmt.Errorf("GPTQ g_idx: %w", err)
	}
	for row, g := range values {
		if int64(g) != int64(row)/groupSize {
			return false, nil
		}
	}
	return true, nil
}

// DecodeAWQLinearWeightWithMetadata adalah padanan AWQ dari
// DecodeGPTQLinearWeightWithMetadata.
func DecodeAWQLinearWeightWithMetadata(tensors map[string]*tensor.Tensor, prefix string, meta AWQLinearMetadata) (*tensor.Tensor, error) {
	if err := ValidateAWQLinearTensors(meta, tensors, prefix); err != nil {
		return nil, err
	}
	return DequantizeAWQLinearWeight(tensors, prefix, meta.Config())
}

// DeriveEXL2LinearMetadata menurunkan EXL2LinearMetadata dari tensor-set
// checkpoint itu sendiri (sensus fixture terpin T41.3): ukuran baris-per-grup
// tidak dinyatakan di config EXL2 mana pun, tetapi terderivasi eksak dari
// pasangan q_groups — untuk setiap grup, packedRows×32 harus habis dibagi
// bits grup dan hasilnya adalah jumlah baris grup itu, dengan total sama
// dengan panjang q_invperm. OutFeatures disuplai pemanggil dari dimensi
// arsitektur dan dicocokkan terhadap kolom terpad q_weight. Tensor input
// borrowed; hanya q_groups (kecil) yang nilainya dibaca.
func DeriveEXL2LinearMetadata(tensors map[string]*tensor.Tensor, prefix string, outFeatures int64) (EXL2LinearMetadata, error) {
	prefix, err := validateQuantizedPrefix(prefix)
	if err != nil {
		return EXL2LinearMetadata{}, err
	}
	if outFeatures <= 0 {
		return EXL2LinearMetadata{}, fmt.Errorf("%w: EXL2 out features must be positive", errs.ErrInvalidArgument)
	}
	if outFeatures > maxSafetensorsInt64-31 {
		return EXL2LinearMetadata{}, fmt.Errorf("%w: EXL2 out features %d overflow padded output", errs.ErrShapeOverflow, outFeatures)
	}
	paddedOut := (outFeatures + 31) / 32 * 32
	qweight, err := quantizedTensor(tensors, prefix, ".q_weight", true)
	if err != nil {
		return EXL2LinearMetadata{}, err
	}
	qgroups, err := quantizedTensor(tensors, prefix, ".q_groups", true)
	if err != nil {
		return EXL2LinearMetadata{}, err
	}
	qinvperm, err := quantizedTensor(tensors, prefix, ".q_invperm", true)
	if err != nil {
		return EXL2LinearMetadata{}, err
	}
	if err := requireQuantizedDType("EXL2", prefix+".q_weight", qweight, dtype.Int32); err != nil {
		return EXL2LinearMetadata{}, err
	}
	if err := requireQuantizedDType("EXL2", prefix+".q_groups", qgroups, dtype.Int16); err != nil {
		return EXL2LinearMetadata{}, err
	}
	if err := requireQuantizedDType("EXL2", prefix+".q_invperm", qinvperm, dtype.Int32); err != nil {
		return EXL2LinearMetadata{}, err
	}
	qwDims, err := quantizedTensorDims(prefix+".q_weight", qweight)
	if err != nil {
		return EXL2LinearMetadata{}, err
	}
	if len(qwDims) != 2 || qwDims[1] != paddedOut || qwDims[0] <= 0 {
		return EXL2LinearMetadata{}, fmt.Errorf("%w: EXL2 q_weight shape %v, want [positive packedRows %d]", errs.ErrInvalidArgument, qwDims, paddedOut)
	}
	invDims, err := quantizedTensorDims(prefix+".q_invperm", qinvperm)
	if err != nil {
		return EXL2LinearMetadata{}, err
	}
	if len(invDims) != 1 || invDims[0] <= 0 {
		return EXL2LinearMetadata{}, fmt.Errorf("%w: EXL2 q_invperm shape %v, want [positive inFeatures]", errs.ErrInvalidArgument, invDims)
	}
	inFeatures := invDims[0]
	groupDims, err := quantizedTensorDims(prefix+".q_groups", qgroups)
	if err != nil {
		return EXL2LinearMetadata{}, err
	}
	if len(groupDims) != 1 || groupDims[0] <= 0 || groupDims[0]%2 != 0 {
		return EXL2LinearMetadata{}, fmt.Errorf("%w: EXL2 q_groups shape %v, want [positive even count]", errs.ErrInvalidArgument, groupDims)
	}
	values, err := tensor.Read[int16](qgroups)
	if err != nil {
		return EXL2LinearMetadata{}, fmt.Errorf("EXL2 q_groups: %w", err)
	}
	groups := int64(len(values) / 2)
	groupSizes := make([]int64, 0, groups)
	var cursor int64
	var totalRows int64
	for g := int64(0); g < groups; g++ {
		bits := int64(values[2*g])
		if bits != 2 && bits != 3 && bits != 4 && bits != 5 && bits != 6 && bits != 8 {
			return EXL2LinearMetadata{}, fmt.Errorf("%w: EXL2 group %d bits %d is unsupported", errs.ErrUnsupportedOperation, g, bits)
		}
		start := int64(values[2*g+1])
		if start != cursor {
			return EXL2LinearMetadata{}, fmt.Errorf("%w: EXL2 group %d starts at packed row %d, want %d", errs.ErrInvalidArgument, g, start, cursor)
		}
		var next int64
		if g+1 < groups {
			next = int64(values[2*(g+1)+1])
		} else {
			next = qwDims[0]
		}
		packedRows := next - start
		if packedRows <= 0 {
			return EXL2LinearMetadata{}, fmt.Errorf("%w: EXL2 group %d packed rows %d must be positive", errs.ErrInvalidArgument, g, packedRows)
		}
		numerator, err := checkedQuantizedMul(packedRows, 32, "EXL2 group bit capacity")
		if err != nil {
			return EXL2LinearMetadata{}, err
		}
		if numerator%bits != 0 {
			return EXL2LinearMetadata{}, fmt.Errorf("%w: EXL2 group %d packed rows %d at %d bits do not divide evenly into rows", errs.ErrInvalidArgument, g, packedRows, bits)
		}
		rows := numerator / bits
		groupSizes = append(groupSizes, rows)
		totalRows, err = checkedQuantizedAdd(totalRows, rows, "EXL2 derived input features")
		if err != nil {
			return EXL2LinearMetadata{}, err
		}
		cursor = next
	}
	if cursor != qwDims[0] {
		return EXL2LinearMetadata{}, fmt.Errorf("%w: EXL2 q_groups end at packed row %d, want %d", errs.ErrInvalidArgument, cursor, qwDims[0])
	}
	if totalRows != inFeatures {
		return EXL2LinearMetadata{}, fmt.Errorf("%w: EXL2 derived group sizes sum to %d rows, want inFeatures %d from q_invperm", errs.ErrInvalidArgument, totalRows, inFeatures)
	}
	return NewEXL2LinearMetadata(groupSizes, outFeatures)
}
