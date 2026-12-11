package training

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/peft"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

func t35InjectedModel(t *testing.T, keepTrainable bool) (*transformer.DecoderOnlyModel, *peft.Adapter) {
	t.Helper()
	model := t34LoadedModel(t, nil)
	adapter, err := peft.NewAdapter("t35adapter")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = adapter.Close() })
	if _, err := peft.InjectLoRAIntoDecoderOnly(model, adapter, peft.InjectLoRAOptions{
		Rank: 2, Alpha: 4, DType: dtype.Float32, RNG: nn.NewRNG(11),
		KeepBaseTrainable: keepTrainable,
	}); err != nil {
		t.Fatalf("InjectLoRA: %v", err)
	}
	return model, adapter
}

func t35NewSampler(t *testing.T) data.StatefulSampler {
	t.Helper()
	sampler, err := data.NewSequentialSampler(2)
	if err != nil {
		t.Fatal(err)
	}
	return sampler
}

// TestT35LoRARecipeValidation mempin invarian konstruktor varian
// LoRA (T35.2): adapter wajib ada, aktif, tidak merged; model wajib
// beku total; himpunan parameter checkpoint adalah milik adapter.
func TestT35LoRARecipeValidation(t *testing.T) {
	tokenizer := t34StubTokenizer{vocab: 259}
	loader := t34LabeledLoader(t)

	model, adapter := t35InjectedModel(t, false)
	if _, err := NewLoadedModelRecipeWithAdapter(t34LoadedRecipeConfig(), model, nil, tokenizer, loader, t35NewSampler(t), t34Identity(), nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("adapter nil: %v, want ErrInvalidArgument", err)
	}

	model2, adapter2 := t35InjectedModel(t, false)
	if err := adapter2.SetEnabled(false); err != nil {
		t.Fatal(err)
	}
	if _, err := NewLoadedModelRecipeWithAdapter(t34LoadedRecipeConfig(), model2, adapter2, tokenizer, loader, t35NewSampler(t), t34Identity(), nil); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("adapter nonaktif: %v, want ErrInvalidState", err)
	}
	if err := adapter2.SetEnabled(true); err != nil {
		t.Fatal(err)
	}
	if err := adapter2.Merge(); err != nil {
		t.Fatal(err)
	}
	if _, err := NewLoadedModelRecipeWithAdapter(t34LoadedRecipeConfig(), model2, adapter2, tokenizer, loader, t35NewSampler(t), t34Identity(), nil); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("adapter merged: %v, want ErrInvalidState", err)
	}
	if err := adapter2.Unmerge(); err != nil {
		t.Fatal(err)
	}

	// Model yang tidak dibekukan total ditolak: pelatihan LoRA tidak
	// boleh diam-diam juga melatih bobot base.
	model3, adapter3 := t35InjectedModel(t, true)
	if _, err := NewLoadedModelRecipeWithAdapter(t34LoadedRecipeConfig(), model3, adapter3, tokenizer, loader, t35NewSampler(t), t34Identity(), nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("model trainable: %v, want ErrInvalidArgument", err)
	}

	recipe, err := NewLoadedModelRecipeWithAdapter(t34LoadedRecipeConfig(), model, adapter, tokenizer, loader, t35NewSampler(t), t34Identity(), nil)
	if err != nil {
		t.Fatalf("recipe valid ditolak: %v", err)
	}
	defer recipe.Close()
	if recipe.Adapter() != adapter {
		t.Fatal("recipe.Adapter harus adapter borrowed yang sama")
	}
	params, err := recipe.checkpointParams()
	if err != nil {
		t.Fatal(err)
	}
	want := 2 * len(adapter.Wrappers())
	if len(params) != want {
		t.Fatalf("checkpointParams=%d, want %d (A/B semua wrapper)", len(params), want)
	}
	for _, param := range params {
		if param.Parameter == nil {
			t.Fatalf("parameter checkpoint nil: %+v", param)
		}
	}
}

// TestT35LoRATrainingUpdatesOnlyAdapter adalah bukti T35.2 pada
// trainer sungguhan: langkah optimizer mengubah parameter adapter
// (B, yang gradiennya non-nol sejak inisialisasi B=0) dan tidak
// menyentuh satu pun parameter model secara bit-exact. Konteks
// yang sudah batal tidak mengubah adapter sama sekali.
func TestT35LoRATrainingUpdatesOnlyAdapter(t *testing.T) {
	model, adapter := t35InjectedModel(t, false)
	tokenizer := t34StubTokenizer{vocab: 259}
	loader := t34LabeledLoader(t)
	recipe, err := NewLoadedModelRecipeWithAdapter(t34LoadedRecipeConfig(), model, adapter, tokenizer, loader, t35NewSampler(t), t34Identity(), nil)
	if err != nil {
		t.Fatalf("NewLoadedModelRecipeWithAdapter: %v", err)
	}
	defer recipe.Close()

	snapshotModel := func() map[string][]float32 {
		out := make(map[string][]float32)
		for _, named := range model.Parameters() {
			values, err := tensor.Read[float32](named.Parameter.Value())
			if err != nil {
				t.Fatal(err)
			}
			out[named.Name] = append([]float32(nil), values...)
		}
		return out
	}
	modelBefore := snapshotModel()
	wrapper := adapter.Wrappers()[0]
	bBefore, err := tensor.Read[float32](wrapper.B.Value())
	if err != nil {
		t.Fatal(err)
	}

	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := recipe.Train(cancelled); err == nil {
		t.Fatal("Train dengan konteks batal harus gagal")
	}
	bAfterCancel, err := tensor.Read[float32](wrapper.B.Value())
	if err != nil {
		t.Fatal(err)
	}
	for i := range bBefore {
		if bBefore[i] != bAfterCancel[i] {
			t.Fatalf("B berubah pada train yang batal: [%d] %g -> %g", i, bBefore[i], bAfterCancel[i])
		}
	}

	result, err := recipe.Train(context.Background())
	if err != nil {
		t.Fatalf("Train LoRA: %v (%+v)", err, result)
	}
	for i, epoch := range result.EpochResults {
		if math.IsNaN(epoch.Loss) || math.IsInf(epoch.Loss, 0) {
			t.Fatalf("epoch %d loss non-finite: %g", i, epoch.Loss)
		}
	}
	bAfter, err := tensor.Read[float32](wrapper.B.Value())
	if err != nil {
		t.Fatal(err)
	}
	changed := false
	for i := range bBefore {
		if bBefore[i] != bAfter[i] {
			changed = true
		}
		if math.IsNaN(float64(bAfter[i])) || math.IsInf(float64(bAfter[i]), 0) {
			t.Fatalf("B[%d] non-finite setelah train: %g", i, bAfter[i])
		}
	}
	if !changed {
		t.Fatal("B adapter tidak berubah setelah optimizer step")
	}
	modelAfter := snapshotModel()
	for name, before := range modelBefore {
		after := modelAfter[name]
		if len(after) != len(before) {
			t.Fatalf("parameter model %s berubah jumlah elemen", name)
		}
		for i := range before {
			if before[i] != after[i] {
				t.Fatalf("parameter model beku %s berubah pada langkah LoRA: [%d] %g -> %g", name, i, before[i], after[i])
			}
		}
	}

	// Langkah kedua (gradien di-zero antar-step oleh trainer)
	// tetap berjalan dan tetap finite.
	if _, err := recipe.Train(context.Background()); err != nil {
		t.Fatalf("Train LoRA kedua: %v", err)
	}
}
