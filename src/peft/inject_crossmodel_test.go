package peft

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
)

// TestInjectLoRARejectsCrossModelLayerConflict mempin bug-hunt F1:
// adapter yang sudah memiliki submodule layer1 (dari injeksi ke
// model lain) harus ditolak pada fase persiapan saat injeksi ke
// model segar yang membutuhkan layer1 — bukan gagal di tengah swap
// setelah layer0 model kedua terinjeksi separuh.
func TestInjectLoRARejectsCrossModelLayerConflict(t *testing.T) {
	adapter, err := NewAdapter("adapter")
	if err != nil {
		t.Fatal(err)
	}
	defer adapter.Close()

	model1 := tinyDecoderOnly(t)
	defer model1.Close()
	if _, err := InjectLoRAIntoDecoderOnly(model1, adapter, InjectLoRAOptions{
		Targets: []string{"layers.1.attention.query"},
		Rank:    2, Alpha: 4, DType: dtype.Float32, RNG: nn.NewRNG(11),
	}); err != nil {
		t.Fatalf("inject model1: %v", err)
	}
	if got := len(adapter.Wrappers()); got != 1 {
		t.Fatalf("wrapper setelah inject model1 = %d, want 1", got)
	}

	model2 := tinyDecoderOnly(t)
	defer model2.Close()
	before := forwardTokens(t, model2, []int64{1, 4, 2, 7})
	// Default targets membutuhkan layer0 DAN layer1; layer1 sudah
	// ditempati adapter. Harus ditolak sebelum swap apa pun.
	if _, err := InjectLoRAIntoDecoderOnly(model2, adapter, InjectLoRAOptions{
		Rank: 2, Alpha: 4, DType: dtype.Float32, RNG: nn.NewRNG(11),
	}); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("inject lintas model konflik layer: %v, want ErrUnsupportedOperation", err)
	}
	if _, ok := model2.Blocks[0].Attention.Query.(*nn.Linear); !ok {
		t.Fatalf("query layer0 model2 termutasi oleh injeksi gagal: %T", model2.Blocks[0].Attention.Query)
	}
	if _, ok := model2.Blocks[0].Attention.Value.(*nn.Linear); !ok {
		t.Fatalf("value layer0 model2 termutasi oleh injeksi gagal: %T", model2.Blocks[0].Attention.Value)
	}
	after := forwardTokens(t, model2, []int64{1, 4, 2, 7})
	assertCloseFloat32(t, "model2 utuh setelah rejeksi", after, before)
	if got := len(adapter.Wrappers()); got != 1 {
		t.Fatalf("adapter tercemar wrapper gagal: %d, want tetap 1", got)
	}
	// Injeksi asal di model1 tetap bisa dilepas bersih.
	if err := RemoveLoRAFromDecoderOnly(model1, adapter); err != nil {
		t.Fatalf("remove dari model1: %v", err)
	}
}
