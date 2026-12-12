package interop

import (
	"encoding/json"
	"hash/fnv"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// Fuzz suite terbatas T41.5 untuk permukaan parsing metadata kuantisasi:
// config JSON arbitrer tidak boleh membuat parser atau validator panic,
// apa pun bentuk inputnya.

func FuzzParseHuggingFaceQuantizationConfig(f *testing.F) {
	f.Add([]byte(pinnedGPTQQuantConfig))
	f.Add([]byte(pinnedAWQQuantConfig))
	f.Add([]byte(pinnedEXL2QuantConfig))
	f.Add([]byte(`{"quant_method":"gptq","bits":4,"group_size":128}`))
	f.Add([]byte(`{}`))
	f.Add([]byte(`{"quant_method":`))
	f.Fuzz(func(t *testing.T, data []byte) {
		limits := DefaultHuggingFaceLimits()
		if parsed, err := ParseHuggingFaceQuantizationConfig(data, limits); err == nil {
			if err := parsed.Validate(); err != nil {
				t.Fatalf("parsed config %q does not validate: %v", data, err)
			}
		}
		if _, _, err := HuggingFaceQuantizationConfigRaw(data, limits); err != nil {
			// Error apa pun dapat diterima; panic tidak.
			_ = err
		}
		whole := []byte(`{"quantization_config":` + string(data) + `}`)
		if _, _, err := HuggingFaceQuantizationConfigRaw(whole, limits); err != nil {
			_ = err
		}
	})
}

func FuzzQuantizedMetadataJSONValidate(f *testing.F) {
	f.Add([]byte(`{"schema_version":1,"bits":4,"group_size":128,"symmetric":true,"desc_act":false,"packed_axis":"input","zero_point_convention":"symmetric-midpoint","rounding":"exact"}`))
	f.Add([]byte(`{}`))
	f.Add([]byte(`{"schema_version":999,"bits":-1}`))
	f.Fuzz(func(t *testing.T, data []byte) {
		var gptq GPTQLinearMetadata
		if err := json.Unmarshal(data, &gptq); err == nil {
			_ = gptq.Validate()
		}
		var awq AWQLinearMetadata
		if err := json.Unmarshal(data, &awq); err == nil {
			_ = awq.Validate()
		}
		var exl2 EXL2LinearMetadata
		if err := json.Unmarshal(data, &exl2); err == nil {
			_ = exl2.Validate()
			_, _ = exl2.InFeatures()
		}
	})
}

type metadataFuzzRNG struct{ state uint64 }

func newMetadataFuzzRNG(data []byte) *metadataFuzzRNG {
	h := fnv.New64a()
	_, _ = h.Write(data)
	seed := h.Sum64()
	if seed == 0 {
		seed = 0xD1B54A32D192ED03
	}
	return &metadataFuzzRNG{state: seed}
}

func (r *metadataFuzzRNG) next() uint64 {
	r.state ^= r.state << 13
	r.state ^= r.state >> 7
	r.state ^= r.state << 17
	return r.state
}

func (r *metadataFuzzRNG) intn(n int) int {
	if n <= 0 {
		return 0
	}
	return int(r.next() % uint64(n))
}

func fuzzMetaInt32Tensor(t *testing.T, rng *metadataFuzzRNG, dims ...int64) *tensor.Tensor {
	t.Helper()
	n := int64(1)
	for _, d := range dims {
		n *= d
	}
	values := make([]int32, n)
	for i := range values {
		values[i] = int32(rng.next())
	}
	value, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	t.Cleanup(func() { _ = value.Close() })
	return value
}

func fuzzMetaScalesTensor(t *testing.T, rng *metadataFuzzRNG, dims ...int64) *tensor.Tensor {
	t.Helper()
	n := int64(1)
	for _, d := range dims {
		n *= d
	}
	values := make([]float32, n)
	for i := range values {
		values[i] = float32(rng.intn(100)+1) / 100.0
	}
	value, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatalf("tensor.From scales: %v", err)
	}
	t.Cleanup(func() { _ = value.Close() })
	return value
}

// FuzzValidateQuantizedTensorSets memvalidasi fungsi validasi tensor-set
// T41.1 terhadap metadata dan tensor kecil arbitrer: kontraknya adalah
// tidak pernah panic (error apa pun dapat diterima).
func FuzzValidateQuantizedTensorSets(f *testing.F) {
	f.Add([]byte{1, 2, 3})
	f.Add([]byte{0xDE, 0xAD, 0xBE, 0xEF})
	f.Fuzz(func(t *testing.T, data []byte) {
		rng := newMetadataFuzzRNG(data)
		bitsChoices := []int{2, 3, 4, 8, 16}
		bits := bitsChoices[rng.intn(len(bitsChoices))]
		safeBits := bits
		if safeBits != 2 && safeBits != 4 && safeBits != 8 {
			safeBits = 4
		}
		pf := int64(32 / safeBits)
		inFeatures := []int64{8, 16, 32}[rng.intn(3)]
		outFeatures := []int64{8, 16, 32}[rng.intn(3)]
		groupSize := []int64{8, 16, 32}[rng.intn(3)]
		if groupSize > inFeatures {
			groupSize = inFeatures
		}
		groups := inFeatures / groupSize
		prefix := "model.layers.0.self_attn.q_proj"

		gptqTensors := map[string]*tensor.Tensor{
			prefix + ".qweight": fuzzMetaInt32Tensor(t, rng, inFeatures/pf, outFeatures),
			prefix + ".scales":  fuzzMetaScalesTensor(t, rng, groups, outFeatures),
		}
		if rng.intn(2) == 0 {
			gptqTensors[prefix+".qzeros"] = fuzzMetaInt32Tensor(t, rng, (groups+pf-1)/pf, outFeatures)
		}
		if rng.intn(2) == 0 {
			gidxValues := make([]int32, inFeatures)
			for i := range gidxValues {
				gidxValues[i] = int32(rng.intn(int(groups) + 1))
			}
			gidx, err := tensor.From(gidxValues, inFeatures)
			if err != nil {
				t.Fatalf("tensor.From gidx: %v", err)
			}
			t.Cleanup(func() { _ = gidx.Close() })
			gptqTensors[prefix+".g_idx"] = gidx
		}
		gptqMeta := GPTQLinearMetadata{
			SchemaVersion: QuantizedLinearMetadataVersion, Bits: bits, GroupSize: groupSize,
			Symmetric: rng.intn(2) == 0, DescAct: rng.intn(2) == 0,
			PackedAxis: QuantizedPackedAxisInput, Rounding: QuantizedRoundingExact,
			QzerosPackedAlongOutput: rng.intn(2) == 0,
		}
		if gptqMeta.Symmetric {
			gptqMeta.ZeroPointConvention = QuantizedZeroPointSymmetricMidpoint
		} else {
			gptqMeta.ZeroPointConvention = QuantizedZeroPointStoredPlusOne
		}
		_ = ValidateGPTQLinearTensors(gptqMeta, gptqTensors, prefix)
		_, _ = DeriveEXL2LinearMetadata(gptqTensors, prefix, outFeatures)
	})
}
