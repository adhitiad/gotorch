package interop

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

// Fixture config di bawah adalah nilai terpin T41.0 audit §3
// (Qwen2.5-0.5B-Instruct GPTQ-Int4/AWQ/EXL2), termasuk field producer yang
// wajib dikenali-abaikan parser.
const (
	pinnedGPTQQuantConfig = `{"quant_method":"gptq","bits":4,"group_size":128,"desc_act":false,"sym":true,"damp_percent":0.01,"use_exllama":true,"cache_block_outputs":true,"exllama_config":{"version":1}}`
	pinnedAWQQuantConfig  = `{"quant_method":"awq","bits":4,"group_size":128,"version":"gemm","zero_point":true,"modules_to_not_convert":null}`
	pinnedEXL2QuantConfig = `{"quant_method":"exl2","version":"0.2.4","bits":4.0,"head_bits":6,"calibration":{"rows":115,"length":2048,"dataset":"(default)"}}`
)

func TestQuantizedMetadataPinnedConfigGolden(t *testing.T) {
	limits := DefaultHuggingFaceLimits()

	gptq, err := ParseHuggingFaceQuantizationConfig([]byte(pinnedGPTQQuantConfig), limits)
	if err != nil {
		t.Fatalf("Parse GPTQ config: %v", err)
	}
	if gptq.GPTQ == nil || gptq.AWQ != nil || gptq.EXL2 != nil {
		t.Fatalf("GPTQ parse selected = %+v, want only GPTQ", gptq)
	}
	meta := *gptq.GPTQ
	if meta.SchemaVersion != QuantizedLinearMetadataVersion || meta.Bits != 4 || meta.GroupSize != 128 || !meta.Symmetric || meta.DescAct {
		t.Fatalf("GPTQ metadata = %+v, want v1 bits4 group128 sym desc_act=false", meta)
	}
	if meta.PackedAxis != QuantizedPackedAxisInput || meta.ZeroPointConvention != QuantizedZeroPointSymmetricMidpoint || meta.Rounding != QuantizedRoundingExact {
		t.Fatalf("GPTQ derived fields = axis %q zero %q rounding %q", meta.PackedAxis, meta.ZeroPointConvention, meta.Rounding)
	}
	if cfg := meta.Config(); cfg.Bits != 4 || cfg.GroupSize != 128 || cfg.DescAct || cfg.Sparse {
		t.Fatalf("GPTQ decoder config = %+v, want {4 128 false false}", cfg)
	}

	awq, err := ParseHuggingFaceQuantizationConfig([]byte(pinnedAWQQuantConfig), limits)
	if err != nil {
		t.Fatalf("Parse AWQ config: %v", err)
	}
	if awq.AWQ == nil || awq.GPTQ != nil || awq.EXL2 != nil {
		t.Fatalf("AWQ parse selected = %+v, want only AWQ", awq)
	}
	ameta := *awq.AWQ
	if ameta.Bits != 4 || ameta.GroupSize != 128 || ameta.Packing != "gemm" || !ameta.ZeroPoint {
		t.Fatalf("AWQ metadata = %+v, want bits4 group128 gemm zero_point=true", ameta)
	}
	if ameta.PackedAxis != QuantizedPackedAxisOutput || ameta.ZeroPointConvention != QuantizedZeroPointStoredAsIs {
		t.Fatalf("AWQ derived fields = axis %q zero %q", ameta.PackedAxis, ameta.ZeroPointConvention)
	}
	if cfg := ameta.Config(); cfg.Bits != 4 || cfg.GroupSize != 128 || cfg.Packing != "gemm" {
		t.Fatalf("AWQ decoder config = %+v, want {4 128 gemm}", cfg)
	}

	exl2, err := ParseHuggingFaceQuantizationConfig([]byte(pinnedEXL2QuantConfig), limits)
	if err != nil {
		t.Fatalf("Parse EXL2 config: %v", err)
	}
	if exl2.EXL2 == nil || exl2.GPTQ != nil || exl2.AWQ != nil {
		t.Fatalf("EXL2 parse selected = %+v, want only EXL2", exl2)
	}
	if exl2.EXL2.Version != "0.2.4" || exl2.EXL2.Bits != 4 || exl2.EXL2.HeadBits != 6 {
		t.Fatalf("EXL2 checkpoint config = %+v, want version 0.2.4 bits 4 head_bits 6", *exl2.EXL2)
	}
}

func TestQuantizedMetadataParseRejections(t *testing.T) {
	limits := DefaultHuggingFaceLimits()
	cases := []struct {
		name string
		json string
		want error
	}{
		{"unknown method gguf", `{"quant_method":"gguf","bits":4}`, errs.ErrUnsupportedOperation},
		{"unknown method marlin", `{"quant_method":"awq_marlin","bits":4,"group_size":128}`, errs.ErrUnsupportedOperation},
		{"missing method", `{"bits":4,"group_size":128}`, errs.ErrInvalidSerialization},
		{"awq gemv packing", `{"quant_method":"awq","bits":4,"group_size":128,"version":"gemv","zero_point":true}`, errs.ErrUnsupportedOperation},
		{"awq zero_point false", `{"quant_method":"awq","bits":4,"group_size":128,"version":"gemm","zero_point":false}`, errs.ErrUnsupportedOperation},
		{"gptq bits 3", `{"quant_method":"gptq","bits":3,"group_size":128}`, errs.ErrUnsupportedOperation},
		{"gptq bits string", `{"quant_method":"gptq","bits":"4","group_size":128}`, errs.ErrInvalidSerialization},
		{"gptq missing group", `{"quant_method":"gptq","bits":4}`, errs.ErrInvalidSerialization},
		{"gptq foreign head_bits", `{"quant_method":"gptq","bits":4,"group_size":128,"head_bits":6}`, errs.ErrInvalidArgument},
		{"exl2 fractional bits", `{"quant_method":"exl2","bits":4.5}`, errs.ErrUnsupportedOperation},
		{"exl2 bits 7", `{"quant_method":"exl2","bits":7}`, errs.ErrUnsupportedOperation},
		{"exl2 foreign group_size", `{"quant_method":"exl2","bits":4,"group_size":128}`, errs.ErrInvalidArgument},
		{"unknown field", `{"quant_method":"gptq","bits":4,"group_size":128,"surprise":1}`, errs.ErrUnsupportedOperation},
		{"duplicate bits", `{"quant_method":"gptq","bits":4,"bits":4,"group_size":128}`, errs.ErrInvalidSerialization},
		{"non object", `[1,2,3]`, errs.ErrInvalidSerialization},
		{"malformed", `{"quant_method":`, errs.ErrInvalidSerialization},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := ParseHuggingFaceQuantizationConfig([]byte(tc.json), limits); !errors.Is(err, tc.want) {
				t.Fatalf("ParseHuggingFaceQuantizationConfig(%s) error = %v, want %v", tc.json, err, tc.want)
			}
		})
	}
}

func TestQuantizedMetadataValidateRejections(t *testing.T) {
	if _, err := NewGPTQLinearMetadata(3, 128, true, false, false); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("GPTQ bits=3 constructor error = %v, want ErrUnsupportedOperation", err)
	}
	if _, err := NewGPTQLinearMetadata(4, 0, true, false, false); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("GPTQ group=0 constructor error = %v, want ErrInvalidArgument", err)
	}
	if _, err := NewAWQLinearMetadata(4, 128, false); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("AWQ zero_point=false constructor error = %v, want ErrUnsupportedOperation", err)
	}
	if _, err := NewEXL2LinearMetadata([]int64{math.MaxInt64, 1}, 32); !errors.Is(err, errs.ErrShapeOverflow) {
		t.Fatalf("EXL2 overflowing groups error = %v, want ErrShapeOverflow", err)
	}
	if _, err := NewEXL2LinearMetadata(nil, 32); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("EXL2 empty groups error = %v, want ErrInvalidArgument", err)
	}

	valid, err := NewGPTQLinearMetadata(4, 128, true, false, false)
	if err != nil {
		t.Fatalf("NewGPTQLinearMetadata valid: %v", err)
	}
	mutations := []struct {
		name   string
		mutate func(*GPTQLinearMetadata)
		want   error
	}{
		{"future schema", func(m *GPTQLinearMetadata) { m.SchemaVersion = 2 }, errs.ErrUnsupportedSerializationVersion},
		{"schema zero", func(m *GPTQLinearMetadata) { m.SchemaVersion = 0 }, errs.ErrUnsupportedSerializationVersion},
		{"wrong axis", func(m *GPTQLinearMetadata) { m.PackedAxis = QuantizedPackedAxisOutput }, errs.ErrInvalidArgument},
		{"convention mismatch", func(m *GPTQLinearMetadata) { m.ZeroPointConvention = QuantizedZeroPointStoredPlusOne }, errs.ErrInvalidArgument},
		{"wrong rounding", func(m *GPTQLinearMetadata) { m.Rounding = QuantizedRoundingHalfSteps }, errs.ErrInvalidArgument},
	}
	for _, tc := range mutations {
		t.Run(tc.name, func(t *testing.T) {
			m := valid
			tc.mutate(&m)
			if err := m.Validate(); !errors.Is(err, tc.want) {
				t.Fatalf("Validate mutated GPTQ error = %v, want %v", err, tc.want)
			}
		})
	}
}

func TestHuggingFaceQuantizationConfigRawExtraction(t *testing.T) {
	limits := DefaultHuggingFaceLimits()
	whole := []byte(`{"model_type":"qwen2","architectures":["Qwen2ForCausalLM"],"quantization_config":` + pinnedGPTQQuantConfig + `,"nested":{"a":[1,2,3]}}`)
	raw, found, err := HuggingFaceQuantizationConfigRaw(whole, limits)
	if err != nil {
		t.Fatalf("HuggingFaceQuantizationConfigRaw: %v", err)
	}
	if !found {
		t.Fatalf("quantization_config not found in whole config")
	}
	parsed, err := ParseHuggingFaceQuantizationConfig(raw, limits)
	if err != nil {
		t.Fatalf("Parse extracted raw: %v", err)
	}
	if parsed.GPTQ == nil || parsed.GPTQ.Bits != 4 || parsed.GPTQ.GroupSize != 128 {
		t.Fatalf("extracted GPTQ = %+v, want bits4 group128 symmetric", parsed.GPTQ)
	}

	if _, found, err := HuggingFaceQuantizationConfigRaw([]byte(`{"model_type":"qwen2"}`), limits); err != nil || found {
		t.Fatalf("missing member: found=%v err=%v, want false/nil", found, err)
	}
	if _, found, err := HuggingFaceQuantizationConfigRaw([]byte(`{"quantization_config":null}`), limits); err != nil || found {
		t.Fatalf("null member: found=%v err=%v, want false/nil", found, err)
	}
	dup := []byte(`{"quantization_config":` + pinnedAWQQuantConfig + `,"quantization_config":` + pinnedAWQQuantConfig + `}`)
	if _, _, err := HuggingFaceQuantizationConfigRaw(dup, limits); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("duplicate member error = %v, want ErrInvalidSerialization", err)
	}

	// Kedalaman JSON berlebihan di dalam quantization_config ditolak
	// oleh validator nilai HF sebelum parser metode berjalan.
	depth := 40
	nested := ""
	for i := 0; i < depth; i++ {
		nested += `{"a":`
	}
	nested += `1`
	for i := 0; i < depth; i++ {
		nested += `}`
	}
	deep := []byte(`{"quantization_config":` + nested + `}`)
	if _, _, err := HuggingFaceQuantizationConfigRaw(deep, limits); err == nil {
		t.Fatalf("deeply nested quantization_config accepted, want rejection")
	}
	if _, err := ParseHuggingFaceQuantizationConfig([]byte(nested), limits); err == nil {
		t.Fatalf("deeply nested quantization object accepted, want rejection")
	}
}
