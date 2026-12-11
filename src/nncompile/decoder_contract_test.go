package nncompile

import (
	"errors"
	"reflect"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/transformer"
)

func decoderContractTestArch() DecoderArchitectureSpec {
	return DecoderArchitectureSpec{
		ModelType:       "llama",
		VocabularySize:  11,
		HiddenDim:       8,
		IntermediateDim: 16,
		Layers:          2,
		QueryHeads:      2,
		KVHeads:         1,
		HeadDim:         4,
		MaxSeqLen:       16,
		RoPETheta:       10000,
		TieWeights:      false,
		Norm:            "rms",
		FeedForward:     "swiglu",
		Position:        "rope",
	}
}

func decoderContractTestParams(t *testing.T, arch DecoderArchitectureSpec) (map[string]*nn.Parameter, *transformer.DecoderOnlyModel) {
	t.Helper()
	desc, ok := transformer.LookupArchitecture("decoder-only", 0)
	if !ok {
		t.Fatal("decoder-only descriptor missing")
	}
	tie := arch.TieWeights
	model, err := transformer.NewDecoderOnlyModel("model", desc, transformer.ModelConfig{
		VocabularySize:  arch.VocabularySize,
		HiddenDim:       arch.HiddenDim,
		Layers:          arch.Layers,
		QueryHeads:      arch.QueryHeads,
		KeyValueHeads:   arch.KVHeads,
		IntermediateDim: arch.IntermediateDim,
		MaxSeqLen:       arch.MaxSeqLen,
		RoPETheta:       arch.RoPETheta,
		TieWeights:      &tie,
		DType:           dtype.Float32,
		RNG:             nn.NewRNG(1),
	})
	if err != nil {
		t.Fatalf("build tiny decoder model: %v", err)
	}
	byActual := make(map[string]*nn.Parameter)
	for _, named := range model.Parameters() {
		byActual[named.Name] = named.Parameter
	}
	params := make(map[string]*nn.Parameter)
	for logical, actual := range model.ParameterNameMap() {
		param, ok := byActual[actual]
		if !ok {
			t.Fatalf("logical parameter %q actual %q not found", logical, actual)
		}
		params[logical] = param
	}
	return params, model
}

func TestDecoderContractValidation(t *testing.T) {
	arch := decoderContractTestArch()
	if err := arch.Validate(); err != nil {
		t.Fatalf("valid tiny arch rejected: %v", err)
	}
	spec := DecoderSpecialization{Batch: 2, SeqLen: 3, KVLength: 3, DType: dtype.Float32}
	if err := spec.Validate(arch); err != nil {
		t.Fatalf("valid spec rejected: %v", err)
	}
	if spec.IsDecode() {
		t.Fatal("prefill spec must not report decode")
	}
	decodeSpec := DecoderSpecialization{Batch: 1, SeqLen: 1, KVLength: 5, DType: dtype.Float32, HasPaddingMask: true}
	if !decodeSpec.IsDecode() {
		t.Fatal("kv>seq spec must report decode")
	}
	if got, want := decodeSpec.Key(), "batch=1 seq=1 kv=5 dtype=float32 mask=true"; got != want {
		t.Fatalf("spec key = %q, want %q", got, want)
	}

	mutations := []struct {
		name   string
		mutate func(*DecoderArchitectureSpec)
		want   error
	}{
		{name: "other model type", mutate: func(a *DecoderArchitectureSpec) { a.ModelType = "mistral" }, want: errs.ErrUnsupportedOperation},
		{name: "empty model type", mutate: func(a *DecoderArchitectureSpec) { a.ModelType = "" }, want: errs.ErrInvalidArgument},
		{name: "layer norm", mutate: func(a *DecoderArchitectureSpec) { a.Norm = "layer" }, want: errs.ErrUnsupportedOperation},
		{name: "gelu feed-forward", mutate: func(a *DecoderArchitectureSpec) { a.FeedForward = "gelu" }, want: errs.ErrUnsupportedOperation},
		{name: "learned position", mutate: func(a *DecoderArchitectureSpec) { a.Position = "learned" }, want: errs.ErrUnsupportedOperation},
		{name: "zero rope theta", mutate: func(a *DecoderArchitectureSpec) { a.RoPETheta = 0 }, want: errs.ErrInvalidArgument},
		{name: "kv heads not dividing query", mutate: func(a *DecoderArchitectureSpec) { a.KVHeads = 3 }, want: errs.ErrInvalidArgument},
		{name: "head dim inconsistent", mutate: func(a *DecoderArchitectureSpec) { a.HeadDim = 3 }, want: errs.ErrInvalidArgument},
		{name: "zero layers", mutate: func(a *DecoderArchitectureSpec) { a.Layers = 0 }, want: errs.ErrInvalidArgument},
	}
	for _, tc := range mutations {
		t.Run(tc.name, func(t *testing.T) {
			mutated := arch
			tc.mutate(&mutated)
			if err := mutated.Validate(); !errors.Is(err, tc.want) {
				t.Fatalf("arch validate error = %v, want errors.Is %v", err, tc.want)
			}
		})
	}

	specMutations := []struct {
		name   string
		mutate func(*DecoderSpecialization)
		want   error
	}{
		{name: "zero batch", mutate: func(s *DecoderSpecialization) { s.Batch = 0 }, want: errs.ErrInvalidArgument},
		{name: "kv shorter than seq", mutate: func(s *DecoderSpecialization) { s.KVLength = 2 }, want: errs.ErrInvalidArgument},
		{name: "beyond max seq", mutate: func(s *DecoderSpecialization) { s.SeqLen = 17; s.KVLength = 17 }, want: errs.ErrInvalidArgument},
		{name: "integer dtype", mutate: func(s *DecoderSpecialization) { s.DType = dtype.Int64 }, want: errs.ErrUnsupportedDType},
	}
	for _, tc := range specMutations {
		t.Run(tc.name, func(t *testing.T) {
			mutated := spec
			tc.mutate(&mutated)
			if err := mutated.Validate(arch); !errors.Is(err, tc.want) {
				t.Fatalf("spec validate error = %v, want errors.Is %v", err, tc.want)
			}
		})
	}
}

func TestDecoderExpectedParameterShapes(t *testing.T) {
	arch := decoderContractTestArch()
	contract := DecoderLoweringContract{
		Architecture:   arch,
		Specialization: DecoderSpecialization{Batch: 1, SeqLen: 1, KVLength: 1, DType: dtype.Float32},
	}
	shapes, err := contract.ExpectedParameterShapes()
	if err != nil {
		t.Fatal(err)
	}
	if len(shapes) != 21 {
		t.Fatalf("expected parameter count = %d, want 21 untied", len(shapes))
	}
	for name, want := range map[string][]int64{
		"embedding.weight":                  {11, 8},
		"final_norm.weight":                 {8},
		"lm_head.weight":                    {11, 8},
		"layers.0.attention.query.weight":   {8, 8},
		"layers.0.attention.key.weight":     {4, 8},
		"layers.1.feed_forward.gate.weight": {16, 8},
		"layers.1.feed_forward.down.weight": {8, 16},
		"layers.1.norm2.weight":             {8},
	} {
		if got := shapes[name]; !reflect.DeepEqual(got, want) {
			t.Fatalf("shape %q = %v, want %v", name, got, want)
		}
	}
	arch.TieWeights = true
	contract.Architecture = arch
	tiedShapes, err := contract.ExpectedParameterShapes()
	if err != nil {
		t.Fatal(err)
	}
	if len(tiedShapes) != 20 {
		t.Fatalf("tied parameter count = %d, want 20", len(tiedShapes))
	}
	if _, ok := tiedShapes["lm_head.weight"]; ok {
		t.Fatal("tied contract must not expect a separate lm_head.weight parameter")
	}
}

func TestDecoderLowerInputsPrefillAndDecode(t *testing.T) {
	arch := decoderContractTestArch()
	params, model := decoderContractTestParams(t, arch)
	defer model.Close()

	prefill := DecoderLoweringContract{
		Architecture:   arch,
		Specialization: DecoderSpecialization{Batch: 2, SeqLen: 3, KVLength: 3, DType: dtype.Float32},
	}
	builder := NewBuilder("decoder-contract-prefill")
	inputs, err := prefill.LowerInputs(builder, params)
	if err != nil {
		t.Fatalf("LowerInputs prefill: %v", err)
	}
	if inputs.Tokens.DType != dtype.Int64 || !reflect.DeepEqual(inputs.Tokens.Shape, []int64{2, 3}) {
		t.Fatalf("tokens input = %s %v, want int64 [2 3]", inputs.Tokens.DType, inputs.Tokens.Shape)
	}
	if inputs.PaddingMask != nil {
		t.Fatalf("prefill without mask flag must not create padding mask input")
	}
	if inputs.RopeCosine == nil || !reflect.DeepEqual(inputs.RopeCosine.Shape, []int64{3, 2}) {
		t.Fatalf("rope cosine input = %+v, want shape [3 2]", inputs.RopeCosine)
	}
	if len(inputs.KVKeys) != 0 || len(inputs.KVValues) != 0 {
		t.Fatalf("prefill must not create KV inputs, got %d/%d", len(inputs.KVKeys), len(inputs.KVValues))
	}
	if len(inputs.Parameters) != 21 {
		t.Fatalf("parameter inputs = %d, want 21", len(inputs.Parameters))
	}
	for name, value := range inputs.Parameters {
		if !builder.Graph().IsParameter(value.ID) {
			t.Fatalf("parameter input %q is not marked as parameter", name)
		}
	}

	decode := DecoderLoweringContract{
		Architecture:   arch,
		Specialization: DecoderSpecialization{Batch: 1, SeqLen: 1, KVLength: 5, DType: dtype.Float32, HasPaddingMask: true},
	}
	decodeBuilder := NewBuilder("decoder-contract-decode")
	decodeInputs, err := decode.LowerInputs(decodeBuilder, params)
	if err != nil {
		t.Fatalf("LowerInputs decode: %v", err)
	}
	if decodeInputs.PaddingMask == nil || !reflect.DeepEqual(decodeInputs.PaddingMask.Shape, []int64{1, 1, 1, 5}) {
		t.Fatalf("decode padding mask = %+v, want shape [1 1 1 5]", decodeInputs.PaddingMask)
	}
	if len(decodeInputs.KVKeys) != 2 || len(decodeInputs.KVValues) != 2 {
		t.Fatalf("decode KV inputs = %d/%d, want 2/2", len(decodeInputs.KVKeys), len(decodeInputs.KVValues))
	}
	for layer := range decodeInputs.KVKeys {
		// Input KV hanya membawa bagian tercache (kv_length-seq_len=4);
		// lowering T33.3 menggabungkan proyeksi token baru di belakangnya.
		if !reflect.DeepEqual(decodeInputs.KVKeys[layer].Shape, []int64{1, 1, 4, 4}) {
			t.Fatalf("kv key layer %d shape = %v, want [1 1 4 4]", layer, decodeInputs.KVKeys[layer].Shape)
		}
	}
}

func TestDecoderLowerInputsAtomicValidation(t *testing.T) {
	arch := decoderContractTestArch()
	params, model := decoderContractTestParams(t, arch)
	defer model.Close()
	contract := DecoderLoweringContract{
		Architecture:   arch,
		Specialization: DecoderSpecialization{Batch: 1, SeqLen: 2, KVLength: 2, DType: dtype.Float32},
	}

	incomplete := make(map[string]*nn.Parameter, len(params))
	for name, param := range params {
		incomplete[name] = param
	}
	delete(incomplete, "lm_head.weight")

	builder := NewBuilder("decoder-contract-atomic")
	inputs, err := contract.LowerInputs(builder, incomplete)
	if inputs != nil {
		t.Fatalf("incomplete params must not produce inputs, got %+v", inputs)
	}
	if err == nil || !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("incomplete params error = %v, want ErrInvalidArgument", err)
	}
	if got := len(builder.Graph().Values()); got != 0 {
		t.Fatalf("failed LowerInputs added %d graph values, want 0 (validate-before-create)", got)
	}

	// Same builder remains usable: validation failure latched nothing.
	inputs, err = contract.LowerInputs(builder, params)
	if err != nil {
		t.Fatalf("retry with complete params on same builder: %v", err)
	}
	if inputs == nil || len(inputs.Parameters) != 21 {
		t.Fatalf("retry inputs = %+v", inputs)
	}

	badSpec := contract
	badSpec.Specialization.SeqLen = arch.MaxSeqLen + 1
	badSpec.Specialization.KVLength = badSpec.Specialization.SeqLen
	freshBuilder := NewBuilder("decoder-contract-badspec")
	if _, err := badSpec.LowerInputs(freshBuilder, params); err == nil {
		t.Fatal("invalid specialization must fail LowerInputs")
	}
	if got := len(freshBuilder.Graph().Values()); got != 0 {
		t.Fatalf("invalid spec added %d graph values, want 0", got)
	}
}

func TestDecoderTensorRoles(t *testing.T) {
	want := []DecoderTensorRole{
		DecoderRoleTokens, DecoderRolePaddingMask, DecoderRoleAttentionMask, DecoderRoleRopeCosine, DecoderRoleRopeSine,
		DecoderRoleParameter, DecoderRoleKVKey, DecoderRoleKVValue, DecoderRoleLogits,
	}
	if got := DecoderTensorRoles(); !reflect.DeepEqual(got, want) {
		t.Fatalf("roles = %v, want %v", got, want)
	}
}
