package interop

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// --- tensor-set fixtures ---

const metaGPTQPrefix = "model.layers.0.self_attn.q_proj"

func metaTensor(t *testing.T, name string, values any, dims ...int64) *tensor.Tensor {
	t.Helper()
	var (
		value *tensor.Tensor
		err   error
	)
	switch typed := values.(type) {
	case []int32:
		value, err = tensor.From(typed, dims...)
	case []float32:
		value, err = tensor.From(typed, dims...)
	case []int16:
		value, err = tensor.From(typed, dims...)
	case []tensor.Float16Bits:
		value, err = tensor.From(typed, dims...)
	default:
		t.Fatalf("metaTensor %s: unsupported fixture element type %T", name, values)
	}
	if err != nil {
		t.Fatalf("tensor.From %s: %v", name, err)
	}
	t.Cleanup(func() { _ = value.Close() })
	return value
}

// gptqMetaTensors membangun fixture GPTQ in=8, out=2, bits=4, group=4
// (2 grup) seperti binding test yang ada. symmetric=true menghilangkan
// qzeros; descAct menambah g_idx identitas grup.
func gptqMetaTensors(t *testing.T, symmetric, descAct bool) map[string]*tensor.Tensor {
	t.Helper()
	packed := func(values ...uint32) int32 {
		var word uint32
		for i, v := range values {
			word |= (v & 0xF) << (4 * uint(i))
		}
		return int32(word)
	}
	tensors := map[string]*tensor.Tensor{
		metaGPTQPrefix + ".qweight": metaTensor(t, "qweight", []int32{
			packed(9, 8, 8, 8, 8, 8, 8, 8), packed(8, 8, 8, 8, 8, 8, 8, 6),
		}, 1, 2),
		metaGPTQPrefix + ".scales": metaTensor(t, "scales", []tensor.Float16Bits{0x3800, 0x4000, 0x3C00, 0x3400}, 2, 2),
	}
	if !symmetric {
		tensors[metaGPTQPrefix+".qzeros"] = metaTensor(t, "qzeros", []int32{7 | 7<<4, 7 | 7<<4}, 1, 2)
	}
	if descAct {
		tensors[metaGPTQPrefix+".g_idx"] = metaTensor(t, "g_idx", []int32{0, 0, 0, 0, 1, 1, 1, 1}, 8)
	}
	return tensors
}

func TestValidateGPTQLinearTensors(t *testing.T) {
	asym, err := NewGPTQLinearMetadata(4, 4, false, false, false)
	if err != nil {
		t.Fatalf("asym metadata: %v", err)
	}
	sym, err := NewGPTQLinearMetadata(4, 4, true, false, false)
	if err != nil {
		t.Fatalf("sym metadata: %v", err)
	}
	descAct, err := NewGPTQLinearMetadata(4, 4, false, true, false)
	if err != nil {
		t.Fatalf("desc_act metadata: %v", err)
	}

	if err := ValidateGPTQLinearTensors(asym, gptqMetaTensors(t, false, false), metaGPTQPrefix); err != nil {
		t.Fatalf("valid asymmetric tensors rejected: %v", err)
	}
	if err := ValidateGPTQLinearTensors(sym, gptqMetaTensors(t, true, false), metaGPTQPrefix); err != nil {
		t.Fatalf("valid symmetric tensors rejected: %v", err)
	}
	if err := ValidateGPTQLinearTensors(descAct, gptqMetaTensors(t, false, true), metaGPTQPrefix); err != nil {
		t.Fatalf("valid desc_act tensors rejected: %v", err)
	}

	// Simetris dengan qzeros konstan-midpoint hadir: sah (pola producer
	// GPTQModel; kode relevan semua 7 pada fixture builder).
	if err := ValidateGPTQLinearTensors(sym, gptqMetaTensors(t, false, false), metaGPTQPrefix); err != nil {
		t.Fatalf("symmetric with constant qzeros rejected: %v", err)
	}
	// Simetris dengan qzeros non-konstan: varian tidak kompatibel.
	nonConstant := gptqMetaTensors(t, false, false)
	nonConstant[metaGPTQPrefix+".qzeros"] = metaTensor(t, "qzeros-nonconstant", []int32{3 | 7<<4, 7 | 7<<4}, 1, 2)
	if err := ValidateGPTQLinearTensors(sym, nonConstant, metaGPTQPrefix); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("symmetric+nonconstant qzeros error = %v, want ErrInvalidArgument", err)
	}
	// Asimetris tanpa qzeros.
	if err := ValidateGPTQLinearTensors(asym, gptqMetaTensors(t, true, false), metaGPTQPrefix); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("asymmetric without qzeros error = %v, want ErrInvalidArgument", err)
	}
	// desc_act tanpa g_idx ditolak; g_idx sekuensial tanpa desc_act sah
	// (ekuivalen grouping default, pola checkpoint terpin T41.2).
	if err := ValidateGPTQLinearTensors(descAct, gptqMetaTensors(t, false, false), metaGPTQPrefix); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("desc_act without g_idx error = %v, want ErrInvalidArgument", err)
	}
	if err := ValidateGPTQLinearTensors(asym, gptqMetaTensors(t, false, true), metaGPTQPrefix); err != nil {
		t.Fatalf("sequential g_idx without desc_act rejected: %v", err)
	}
	// g_idx non-sekuensial tanpa desc_act ditolak.
	nonSequential := gptqMetaTensors(t, false, true)
	nonSequential[metaGPTQPrefix+".g_idx"] = metaTensor(t, "gidx-swapped", []int32{1, 1, 1, 1, 0, 0, 0, 0}, 8)
	if err := ValidateGPTQLinearTensors(asym, nonSequential, metaGPTQPrefix); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("non-sequential g_idx without desc_act error = %v, want ErrInvalidArgument", err)
	}
	// Group size yang tidak membagi input (8).
	badGroup := asym
	badGroup.GroupSize = 3
	if err := ValidateGPTQLinearTensors(badGroup, gptqMetaTensors(t, false, false), metaGPTQPrefix); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("group=3 error = %v, want ErrInvalidArgument", err)
	}
	// Scales dengan bentuk salah.
	wrongScales := gptqMetaTensors(t, false, false)
	wrongScales[metaGPTQPrefix+".scales"] = metaTensor(t, "scales-wrong", []float32{1, 2}, 1, 2)
	if err := ValidateGPTQLinearTensors(asym, wrongScales, metaGPTQPrefix); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("wrong scales shape error = %v, want ErrInvalidArgument", err)
	}
	// qweight dtype salah.
	wrongDtype := gptqMetaTensors(t, false, false)
	wrongDtype[metaGPTQPrefix+".qweight"] = metaTensor(t, "qweight-f32", []float32{1, 2}, 1, 2)
	if err := ValidateGPTQLinearTensors(asym, wrongDtype, metaGPTQPrefix); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("wrong qweight dtype error = %v, want ErrUnsupportedDType", err)
	}
}

func TestDecodeGPTQLinearWeightWithMetadataGoldenAndOwnership(t *testing.T) {
	meta, err := NewGPTQLinearMetadata(4, 4, false, false, false)
	if err != nil {
		t.Fatalf("metadata: %v", err)
	}
	tensors := gptqMetaTensors(t, false, false)
	dense, err := DecodeGPTQLinearWeightWithMetadata(tensors, metaGPTQPrefix, meta)
	if err != nil {
		t.Fatalf("DecodeGPTQLinearWeightWithMetadata: %v", err)
	}
	values, err := tensor.Read[float32](dense)
	if err != nil {
		t.Fatalf("tensor.Read dense: %v", err)
	}
	want := []float32{0.5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -0.5}
	for i := range want {
		if values[i] != want[i] {
			t.Fatalf("dense[%d] = %v, want %v", i, values[i], want[i])
		}
	}
	if err := dense.Close(); err != nil {
		t.Fatalf("close dense: %v", err)
	}
	// Hasil owned sudah ditutup; input borrowed tetap terbuka dan terbaca.
	if _, err := tensor.Read[int32](tensors[metaGPTQPrefix+".qweight"]); err != nil {
		t.Fatalf("input qweight must remain open after decode: %v", err)
	}

	// Metadata tidak kompatibel (simetris vs qzeros non-konstan) ditolak
	// sebelum decode, input tidak berubah.
	symMeta, err := NewGPTQLinearMetadata(4, 4, true, false, false)
	if err != nil {
		t.Fatalf("sym metadata: %v", err)
	}
	badTensors := gptqMetaTensors(t, false, false)
	badTensors[metaGPTQPrefix+".qzeros"] = metaTensor(t, "qzeros-nonconstant", []int32{3 | 7<<4, 7 | 7<<4}, 1, 2)
	if _, err := DecodeGPTQLinearWeightWithMetadata(badTensors, metaGPTQPrefix, symMeta); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("symmetric decode over non-constant qzeros error = %v, want ErrInvalidArgument", err)
	}
	if _, err := tensor.Read[int32](tensors[metaGPTQPrefix+".qweight"]); err != nil {
		t.Fatalf("input qweight must remain open after rejected decode: %v", err)
	}
}

const metaAWQPrefix = "model.layers.0.mlp.down_proj"

func awqMetaTensors(t *testing.T) map[string]*tensor.Tensor {
	t.Helper()
	b128 := int32(128)
	word := b128 | b128<<8 | b128<<16 | b128<<24
	return map[string]*tensor.Tensor{
		metaAWQPrefix + ".qweight": metaTensor(t, "awq-qweight", []int32{word + 2, word, word, word}, 4, 1),
		metaAWQPrefix + ".qzeros":  metaTensor(t, "awq-qzeros", []int32{word}, 1, 1),
		metaAWQPrefix + ".scales":  metaTensor(t, "awq-scales", []float32{0.5, 0.5, 0.5, 0.5}, 1, 4),
	}
}

func TestAWQMetadataValidateAndDecode(t *testing.T) {
	meta, err := NewAWQLinearMetadata(8, 4, true)
	if err != nil {
		t.Fatalf("metadata: %v", err)
	}
	tensors := awqMetaTensors(t)
	if err := ValidateAWQLinearTensors(meta, tensors, metaAWQPrefix); err != nil {
		t.Fatalf("valid AWQ tensors rejected: %v", err)
	}
	dense, err := DecodeAWQLinearWeightWithMetadata(tensors, metaAWQPrefix, meta)
	if err != nil {
		t.Fatalf("DecodeAWQLinearWeightWithMetadata: %v", err)
	}
	values, err := tensor.Read[float32](dense)
	if err != nil {
		t.Fatalf("tensor.Read dense: %v", err)
	}
	if err := dense.Close(); err != nil {
		t.Fatalf("close dense: %v", err)
	}
	if values[0] != 1 {
		t.Fatalf("AWQ dense[0] = %v, want 1", values[0])
	}

	wrong := awqMetaTensors(t)
	wrong[metaAWQPrefix+".qzeros"] = metaTensor(t, "awq-qzeros-wrong", []int32{1, 2}, 2, 1)
	if err := ValidateAWQLinearTensors(meta, wrong, metaAWQPrefix); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("wrong qzeros shape error = %v, want ErrInvalidArgument", err)
	}
}

const metaEXL2Prefix = "model.layers.0.self_attn.q_proj"

func exl2MetaTensors(t *testing.T, bits, startRow int16, packedRows int) map[string]*tensor.Tensor {
	t.Helper()
	invperm := make([]int32, 32)
	for i := range invperm {
		invperm[i] = int32(i)
	}
	return map[string]*tensor.Tensor{
		metaEXL2Prefix + ".q_weight":    metaTensor(t, "exl2-qweight", make([]int32, packedRows*32), int64(packedRows), 32),
		metaEXL2Prefix + ".q_scale":     metaTensor(t, "exl2-qscale", []int32{0, 0, 0, 0}, 1, 4),
		metaEXL2Prefix + ".q_scale_max": metaTensor(t, "exl2-qscalemax", []tensor.Float16Bits{0x3800}, 1),
		metaEXL2Prefix + ".q_groups":    metaTensor(t, "exl2-qgroups", []int16{bits, startRow}, 2),
		metaEXL2Prefix + ".q_invperm":   metaTensor(t, "exl2-invperm", invperm, 32),
	}
}

func TestEXL2MetadataValidateAndDecode(t *testing.T) {
	meta, err := NewEXL2LinearMetadata([]int64{32}, 32)
	if err != nil {
		t.Fatalf("metadata: %v", err)
	}
	tensors := exl2MetaTensors(t, 4, 0, 4)
	if err := ValidateEXL2LinearTensors(meta, tensors, metaEXL2Prefix); err != nil {
		t.Fatalf("valid EXL2 tensors rejected: %v", err)
	}
	dense, err := DecodeEXL2LinearWeightWithMetadata(tensors, metaEXL2Prefix, meta)
	if err != nil {
		t.Fatalf("DecodeEXL2LinearWeightWithMetadata: %v", err)
	}
	dims := denseDims(t, dense)
	if len(dims) != 2 || dims[0] != 32 || dims[1] != 32 {
		t.Fatalf("EXL2 dense shape = %v, want [32 32]", dims)
	}
	if err := dense.Close(); err != nil {
		t.Fatalf("close dense: %v", err)
	}

	if err := ValidateEXL2LinearTensors(meta, exl2MetaTensors(t, 7, 0, 4), metaEXL2Prefix); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("bits=7 error = %v, want ErrUnsupportedOperation", err)
	}
	if err := ValidateEXL2LinearTensors(meta, exl2MetaTensors(t, 4, 1, 4), metaEXL2Prefix); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("startRow=1 error = %v, want ErrInvalidArgument", err)
	}
	if err := ValidateEXL2LinearTensors(meta, exl2MetaTensors(t, 4, 0, 3), metaEXL2Prefix); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("packedRows=3 error = %v, want ErrInvalidArgument", err)
	}
}
