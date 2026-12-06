package peft

import (
	"errors"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

func tinyDecoderOnly(t *testing.T) *transformer.DecoderOnlyModel {
	t.Helper()
	desc, ok := transformer.LookupArchitecture("decoder-only", 0)
	if !ok {
		t.Fatal("decoder-only descriptor missing")
	}
	model, err := transformer.NewDecoderOnlyModel("model", desc, transformer.ModelConfig{
		VocabularySize: 11, HiddenDim: 8, Layers: 2, QueryHeads: 2, KeyValueHeads: 1,
		IntermediateDim: 16, MaxSeqLen: 16, DType: dtype.Float32, RNG: nn.NewRNG(7),
	})
	if err != nil {
		t.Fatal(err)
	}
	return model
}

func forwardTokens(t *testing.T, model *transformer.DecoderOnlyModel, tokens []int64) []float32 {
	t.Helper()
	tape, err := nn.NewTape()
	if err != nil {
		t.Fatal(err)
	}
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
	tokenTensor, err := tensor.From(tokens, int64(1), int64(len(tokens)))
	if err != nil {
		t.Fatal(err)
	}
	defer tokenTensor.Close()
	input, err := tape.NewVariable(tokenTensor, false)
	if err != nil {
		t.Fatal(err)
	}
	output, err := model.Forward(ctx, input, nil)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}
	value, err := output.Value()
	if err != nil {
		t.Fatal(err)
	}
	defer value.Close()
	values, err := tensor.Read[float32](value)
	if err != nil {
		t.Fatal(err)
	}
	return values
}

func assertCloseFloat32(t *testing.T, label string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: lengths %d vs %d", label, len(got), len(want))
	}
	for i := range want {
		diff := got[i] - want[i]
		if diff < -1e-5 || diff > 1e-5 {
			t.Fatalf("%s[%d]: got %v want %v", label, i, got[i], want[i])
		}
	}
}

func TestInjectLoRAIntoDecoderOnly(t *testing.T) {
	model := tinyDecoderOnly(t)
	defer model.Close()
	before := forwardTokens(t, model, []int64{1, 4, 2, 7})

	adapter, err := NewAdapter("adapter")
	if err != nil {
		t.Fatal(err)
	}
	defer adapter.Close()
	report, err := InjectLoRAIntoDecoderOnly(model, adapter, InjectLoRAOptions{
		Rank: 2, Alpha: 4, DType: dtype.Float32, RNG: nn.NewRNG(11),
	})
	if err != nil {
		t.Fatalf("InjectLoRAIntoDecoderOnly: %v", err)
	}
	// Default targets: query+value pada 2 layer.
	if len(report.Injected) != 4 {
		t.Fatalf("injected = %v, want 4 entries", report.Injected)
	}
	// B diinisialisasi nol: forward tidak berubah karena injeksi.
	afterInject := forwardTokens(t, model, []int64{1, 4, 2, 7})
	assertCloseFloat32(t, "parity at init", afterInject, before)

	// Seluruh pohon model beku; hanya A/B adapter yang trainable.
	trainable, err := TrainableParameters(model)
	if err != nil {
		t.Fatal(err)
	}
	if len(trainable) != 0 {
		t.Fatalf("model trainable params after injection = %d, want 0 (base frozen)", len(trainable))
	}
	adapterTrainable, err := TrainableParameters(adapter)
	if err != nil {
		t.Fatal(err)
	}
	if len(adapterTrainable) != 8 {
		t.Fatalf("adapter trainable = %d, want 8 (A/B x 4 wrapper)", len(adapterTrainable))
	}
	for _, named := range adapterTrainable {
		if named.Parameter.RequiresGrad() != true {
			t.Fatalf("adapter param %s not trainable", named.Name)
		}
	}

	// Perturbasi B wrapper pertama mengubah output.
	wrappers := adapter.Wrappers()
	if len(wrappers) != 4 {
		t.Fatalf("wrappers = %d, want 4", len(wrappers))
	}
	if err := wrappers[0].B.Update(func(values []float64) ([]float64, error) {
		for i := range values {
			values[i] += 0.05
		}
		return values, nil
	}); err != nil {
		t.Fatal(err)
	}
	perturbed := forwardTokens(t, model, []int64{1, 4, 2, 7})
	same := true
	for i := range perturbed {
		if perturbed[i] != before[i] {
			same = false
			break
		}
	}
	if same {
		t.Fatal("perturbed B must change model output")
	}

	// Merge tidak mengubah output; unmerge mengembalikan persis.
	if err := adapter.Merge(); err != nil {
		t.Fatalf("Merge: %v", err)
	}
	merged := forwardTokens(t, model, []int64{1, 4, 2, 7})
	assertCloseFloat32(t, "merged parity", merged, perturbed)
	if err := adapter.Unmerge(); err != nil {
		t.Fatalf("Unmerge: %v", err)
	}
	unmerged := forwardTokens(t, model, []int64{1, 4, 2, 7})
	assertCloseFloat32(t, "unmerged parity", unmerged, perturbed)
}

func TestInjectLoRARejectsClosedModelParameterBeforeSwap(t *testing.T) {
	model := tinyDecoderOnly(t)
	defer model.Close()
	// Default target query+value tidak menyentuh feed-forward; parameter
	// yang ditutup di sana hanya akan menggagalkan Freeze(model) setelah
	// swap bila tidak ada preflight.
	closed := false
	for _, named := range model.Parameters() {
		if strings.Contains(named.Name, "feed_forward") {
			if err := named.Parameter.Close(); err != nil {
				t.Fatalf("close %s: %v", named.Name, err)
			}
			closed = true
			break
		}
	}
	if !closed {
		t.Fatal("no feed-forward parameter found to close")
	}
	adapter, err := NewAdapter("adapter")
	if err != nil {
		t.Fatal(err)
	}
	defer adapter.Close()
	if _, err := InjectLoRAIntoDecoderOnly(model, adapter, InjectLoRAOptions{Rank: 2, DType: dtype.Float32}); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("injection with closed model parameter = %v, want ErrInvalidState", err)
	}
	if _, ok := model.Blocks[0].Attention.Query.(*nn.Linear); !ok {
		t.Fatalf("query projector mutated despite failed injection: %T", model.Blocks[0].Attention.Query)
	}
	if wrappers := adapter.Wrappers(); len(wrappers) != 0 {
		t.Fatalf("adapter wrappers after failed injection = %d, want 0", len(wrappers))
	}
}

func TestInjectLoRARejectsDuplicateWrapperName(t *testing.T) {
	model := tinyDecoderOnly(t)
	defer model.Close()
	// Berbagi satu *nn.Linear yang sama untuk query dan output pada layer 0:
	// kedua wrapper akan bernama sama dalam submodule layer yang sama.
	model.Blocks[0].Attention.Output = model.Blocks[0].Attention.Query
	before := forwardTokens(t, model, []int64{1, 4, 2, 7})
	adapter, err := NewAdapter("adapter")
	if err != nil {
		t.Fatal(err)
	}
	defer adapter.Close()
	if _, err := InjectLoRAIntoDecoderOnly(model, adapter, InjectLoRAOptions{
		Targets: []string{"layers.0.attention.query", "layers.0.attention.output"},
		Rank:    2, DType: dtype.Float32, RNG: nn.NewRNG(1),
	}); err == nil {
		t.Fatal("duplicate wrapper name (shared projector) must be rejected before any swap")
	}
	after := forwardTokens(t, model, []int64{1, 4, 2, 7})
	assertCloseFloat32(t, "model untouched after duplicate rejection", after, before)
	if got := adapter.Wrappers(); len(got) != 0 {
		t.Fatalf("adapter must own no wrappers after rejected injection, got %d", len(got))
	}
}

func TestInjectLoRARejectsSecondInjectIntoSameAdapter(t *testing.T) {
	model := tinyDecoderOnly(t)
	defer model.Close()
	before := forwardTokens(t, model, []int64{1, 4, 2, 7})
	adapter, err := NewAdapter("adapter")
	if err != nil {
		t.Fatal(err)
	}
	defer adapter.Close()
	opts := InjectLoRAOptions{Rank: 2, Alpha: 4, DType: dtype.Float32, RNG: nn.NewRNG(11)}
	if _, err := InjectLoRAIntoDecoderOnly(model, adapter, opts); err != nil {
		t.Fatalf("first inject: %v", err)
	}
	// Injeksi kedua ke adapter yang sama (layer yang sama) harus gagal di
	// fase preparasi, bukan di tengah swap.
	if _, err := InjectLoRAIntoDecoderOnly(model, adapter, opts); err == nil {
		t.Fatal("second inject into same adapter for same layers must be rejected")
	}
	after := forwardTokens(t, model, []int64{1, 4, 2, 7})
	assertCloseFloat32(t, "first injection intact after rejected second inject", after, before)
	if got := adapter.Wrappers(); len(got) != 4 {
		t.Fatalf("adapter wrappers = %d, want original 4", len(got))
	}
}

func TestInjectLoRARejectsBadTargetsAndQuantized(t *testing.T) {
	model := tinyDecoderOnly(t)
	defer model.Close()
	before := forwardTokens(t, model, []int64{1, 2})
	adapter, err := NewAdapter("adapter")
	if err != nil {
		t.Fatal(err)
	}
	defer adapter.Close()
	if _, err := InjectLoRAIntoDecoderOnly(model, adapter, InjectLoRAOptions{
		Targets: []string{"["}, Rank: 2, DType: dtype.Float32, RNG: nn.NewRNG(1),
	}); err == nil {
		t.Fatal("invalid glob pattern must be rejected")
	}
	after := forwardTokens(t, model, []int64{1, 2})
	assertCloseFloat32(t, "untouched after bad pattern", after, before)
	if _, err := InjectLoRAIntoDecoderOnly(model, adapter, InjectLoRAOptions{
		Targets: []string{"layers.9.attention.query"}, Rank: 2, DType: dtype.Float32, RNG: nn.NewRNG(1),
	}); err == nil {
		t.Fatal("target matching nothing must be rejected")
	}

	// Proyektor terkuantisasi tidak dapat diinjeksi jalur ini.
	qmodel := tinyDecoderOnly(t)
	defer qmodel.Close()
	if _, err := transformer.QuantizeDecoderOnlyModel(qmodel, transformer.QuantizedLinearConfig{Format: transformer.QuantizedFormatInt8}); err != nil {
		t.Fatalf("quantize: %v", err)
	}
	adapter2, err := NewAdapter("adapter2")
	if err != nil {
		t.Fatal(err)
	}
	defer adapter2.Close()
	if _, err := InjectLoRAIntoDecoderOnly(qmodel, adapter2, InjectLoRAOptions{
		Rank: 2, DType: dtype.Float32, RNG: nn.NewRNG(1),
	}); err == nil {
		t.Fatal("injection into quantized projectors must be rejected explicitly")
	}
}
