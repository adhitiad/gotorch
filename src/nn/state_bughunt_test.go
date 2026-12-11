package nn

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestLoadStateDictNoPartialCommitOnValueFailure mempin bug-hunt B2:
// entri buffer bool dengan byte payload tidak valid (2) gagal pada
// fase penerapan SETELAH parameter pertama ter-assign; LoadStateDict
// harus mengembalikan modul persis ke keadaan semula (rollback).
func TestLoadStateDictNoPartialCommitOnValueFailure(t *testing.T) {
	module, err := NewModule("m")
	if err != nil {
		t.Fatal(err)
	}
	defer module.Close()
	aTensor, err := tensor.From([]float32{1, 2}, 2)
	if err != nil {
		t.Fatal(err)
	}
	aParam, err := NewParameter("a", aTensor, false)
	if err != nil {
		t.Fatal(err)
	}
	if err := module.RegisterParameter("a", aParam); err != nil {
		t.Fatal(err)
	}
	zTensor, err := tensor.From([]bool{true, false}, 2)
	if err != nil {
		t.Fatal(err)
	}
	zBuffer, err := NewBuffer("z", zTensor, true)
	if err != nil {
		t.Fatal(err)
	}
	if err := module.RegisterBuffer("z", zBuffer); err != nil {
		t.Fatal(err)
	}

	// Dict: m.a berubah valid, m.z berisi byte mentah 2 (disuntikkan
	// lewat storage agar lolos konstruksi tensor bool).
	dict := NewStateDict()
	defer dict.Close()
	newA, err := tensor.From([]float32{9, 9}, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer newA.Close()
	if err := dict.Put("m.a", newA); err != nil {
		t.Fatal(err)
	}
	raw, err := storage.NewHeapAllocator().Allocate(context.Background(), 2)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := raw.WriteAt([]byte{2, 1}, 0); err != nil {
		t.Fatal(err)
	}
	badZ, err := tensor.NewTensorFromStorage(raw, 0, dtype.Bool, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer badZ.Close()
	defer raw.Release()
	if err := dict.Put("m.z", badZ); err != nil {
		t.Fatal(err)
	}

	if err := LoadStateDict(module, dict); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("LoadStateDict bool invalid: %v, want ErrInvalidState", err)
	}
	gotA, err := tensor.Read[float32](aParam.Value())
	if err != nil {
		t.Fatal(err)
	}
	if gotA[0] != 1 || gotA[1] != 2 {
		t.Fatalf("parameter a berubah sebagian setelah kegagalan: %v, want [1 2]", gotA)
	}
	gotZ, err := tensor.Read[bool](zBuffer.Value())
	if err != nil {
		t.Fatal(err)
	}
	if !gotZ[0] || gotZ[1] {
		t.Fatalf("buffer z berubah setelah kegagalan: %v, want [true false]", gotZ)
	}
}
