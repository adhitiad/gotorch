package peft

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
)

// TestRemoveLoRAFromDecoderOnly mempin T35.3/T35.4: pelepasan
// mengembalikan model persis ke keadaan sebelum injeksi, adapter
// menjadi terminal, dan pelepasan yang salah ditolak tanpa mutasi.
func TestRemoveLoRAFromDecoderOnly(t *testing.T) {
	model := tinyDecoderOnly(t)
	defer model.Close()
	beforeInject := forwardTokens(t, model, []int64{1, 4, 2, 7})

	adapter, err := NewAdapter("adapter")
	if err != nil {
		t.Fatal(err)
	}
	defer adapter.Close()
	opts := InjectLoRAOptions{Rank: 2, Alpha: 4, DType: dtype.Float32, RNG: nn.NewRNG(11)}
	if _, err := InjectLoRAIntoDecoderOnly(model, adapter, opts); err != nil {
		t.Fatalf("InjectLoRA: %v", err)
	}
	t35PerturbB(t, adapter)

	// Adapter lain yang tidak terinjeksi tidak boleh melepas apa pun.
	other, err := NewAdapter("other")
	if err != nil {
		t.Fatal(err)
	}
	defer other.Close()
	if err := RemoveLoRAFromDecoderOnly(model, other); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("remove dengan adapter kosong: %v, want ErrInvalidArgument", err)
	}
	if _, ok := model.Blocks[0].Attention.Query.(*LoRALinear); !ok {
		t.Fatal("query termutasi oleh remove yang ditolak")
	}

	if err := RemoveLoRAFromDecoderOnly(model, adapter); err != nil {
		t.Fatalf("RemoveLoRAFromDecoderOnly: %v", err)
	}
	if _, ok := model.Blocks[0].Attention.Query.(*nn.Linear); !ok {
		t.Fatalf("query setelah remove = %T, want *nn.Linear", model.Blocks[0].Attention.Query)
	}
	if _, ok := model.Blocks[1].Attention.Value.(*nn.Linear); !ok {
		t.Fatalf("value layer1 setelah remove = %T, want *nn.Linear", model.Blocks[1].Attention.Value)
	}
	afterRemove := forwardTokens(t, model, []int64{1, 4, 2, 7})
	assertCloseFloat32(t, "forward setelah remove = sebelum injeksi", afterRemove, beforeInject)
	if got := adapter.Wrappers(); len(got) != 0 {
		t.Fatalf("adapter harus tanpa wrapper setelah remove, dapat %d", len(got))
	}

	// Panggilan kedua ditolak (semantik terminal, bukan idempoten).
	if err := RemoveLoRAFromDecoderOnly(model, adapter); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("remove kedua: %v, want ErrInvalidArgument", err)
	}

	// Siklus baru dengan Adapter baru bekerja pada model yang sama.
	adapter2, err := NewAdapter("adapter2")
	if err != nil {
		t.Fatal(err)
	}
	defer adapter2.Close()
	if _, err := InjectLoRAIntoDecoderOnly(model, adapter2, opts); err != nil {
		t.Fatalf("re-inject dengan adapter baru: %v", err)
	}
	reinjected := forwardTokens(t, model, []int64{1, 4, 2, 7})
	assertCloseFloat32(t, "forward re-inject (B nol) = basis", reinjected, beforeInject)
	if err := RemoveLoRAFromDecoderOnly(model, adapter2); err != nil {
		t.Fatalf("remove kedua (adapter baru): %v", err)
	}
}

func TestRemoveLoRARejectsAdapterNotInjectedIntoModel(t *testing.T) {
	model := tinyDecoderOnly(t)
	defer model.Close()
	adapter, err := NewAdapter("adapter")
	if err != nil {
		t.Fatal(err)
	}
	defer adapter.Close()
	opts := InjectLoRAOptions{Rank: 2, Alpha: 4, DType: dtype.Float32, RNG: nn.NewRNG(11)}
	otherModel := tinyDecoderOnly(t)
	defer otherModel.Close()
	if _, err := InjectLoRAIntoDecoderOnly(otherModel, adapter, opts); err != nil {
		t.Fatalf("InjectLoRA model lain: %v", err)
	}
	before := forwardTokens(t, model, []int64{1, 4, 2, 7})
	// Adapter terinjeksi di model lain, bukan model ini.
	if err := RemoveLoRAFromDecoderOnly(model, adapter); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("remove dari model yang salah: %v, want ErrInvalidArgument", err)
	}
	after := forwardTokens(t, model, []int64{1, 4, 2, 7})
	assertCloseFloat32(t, "model utuh setelah remove salah", after, before)
	if _, ok := otherModel.Blocks[0].Attention.Query.(*LoRALinear); !ok {
		t.Fatal("injeksi model lain harus tetap utuh")
	}
	if got := adapter.Wrappers(); len(got) == 0 {
		t.Fatal("adapter tidak boleh kehilangan wrapper pada remove yang ditolak")
	}
}
