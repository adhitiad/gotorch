package nn

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

func TestModuleReplaceModule(t *testing.T) {
	parent, err := NewModule("parent")
	if err != nil {
		t.Fatal(err)
	}
	defer parent.Close()
	old, err := NewLinear("fc", LinearConfig{In: 4, Out: 3, DType: dtype.Float32, RNG: NewRNG(1)})
	if err != nil {
		t.Fatal(err)
	}
	if err := parent.RegisterModule(old); err != nil {
		t.Fatal(err)
	}
	replacement, err := NewLinear("fc", LinearConfig{In: 4, Out: 3, DType: dtype.Float32, RNG: NewRNG(2)})
	if err != nil {
		t.Fatal(err)
	}
	if err := parent.ReplaceModule(old, replacement); err != nil {
		t.Fatalf("ReplaceModule: %v", err)
	}
	found := false
	for _, named := range parent.Parameters() {
		if named.Name == "parent.fc.weight" && named.Parameter == replacement.Weight {
			found = true
		}
	}
	if !found {
		t.Fatal("replaced child parameter not visible under stable name")
	}
	// Nama pengganti berbeda ditolak.
	other, err := NewLinear("other", LinearConfig{In: 4, Out: 3, DType: dtype.Float32, RNG: NewRNG(3)})
	if err != nil {
		t.Fatal(err)
	}
	defer other.Close()
	if err := parent.ReplaceModule(replacement, other); err == nil {
		t.Fatal("replacement with different name must be rejected")
	}
	// Bukan anak tidak ditemukan.
	stranger, err := NewLinear("fc", LinearConfig{In: 4, Out: 3, DType: dtype.Float32, RNG: NewRNG(4)})
	if err != nil {
		t.Fatal(err)
	}
	defer stranger.Close()
	if err := parent.ReplaceModule(stranger, replacement); err == nil {
		t.Fatal("replacing a non-child must fail")
	}
}
