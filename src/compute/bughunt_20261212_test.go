package compute

import (
	"context"
	"errors"
	"runtime"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/tensor"
)

func argOfBughunt(t *testing.T, x *tensor.Tensor) Argument {
	t.Helper()
	meta, err := x.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	store, offset, err := x.Storage()
	if err != nil {
		t.Fatal(err)
	}
	return Argument{Metadata: meta, Storage: store, Offset: offset}
}

func TestScatterRejectsOffsetAliasedOutput(t *testing.T) {
	ctx := context.Background()
	b := NewReferenceCPUBackend()
	base, err := tensor.From([]float64{1, 2, 3, 4, 5}, 5)
	if err != nil {
		t.Fatal(err)
	}
	defer base.Close()
	sh, err := shape.New(4)
	if err != nil {
		t.Fatal(err)
	}
	meta4, err := tensor.NewStridedMetadata(dtype.Float64, sh, []int64{1})
	if err != nil {
		t.Fatal(err)
	}
	store, _, err := base.Storage()
	if err != nil {
		t.Fatal(err)
	}
	data := Argument{Metadata: meta4, Storage: store, Offset: 0}
	out := Argument{Metadata: meta4, Storage: store, Offset: 8} // bergeser 1 elemen float64
	idxT, err := tensor.From([]int32{0}, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer idxT.Close()
	src := floatArg(t, []float64{99}, 1)
	err = Run(ctx, b, KernelSpec{Operation: OpScatter, DType: dtype.Float64, Layout: tensor.LayoutContiguous, Axes: []int{0}},
		Invocation{Inputs: []Argument{data, argOfBughunt(t, idxT), src}, Outputs: []Argument{out}})
	if err == nil {
		t.Fatal("scatter with offset-aliased output succeeded, want rejection (copy phase would shift data)")
	}
}

// Regresi bug-hunt 2026-12-12 (B1): executeBatchedMatMul tidak
// memiliki penjaga aliasing output terhadap input mana pun, sehingga
// output yang berbagi storage dengan A (offset bergeser) menimpa
// baris A yang belum dibaca.
func TestBatchedMatMulRejectsAliasedOutput(t *testing.T) {
	ctx := context.Background()
	b := NewReferenceCPUBackend()
	base, err := tensor.From([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9}, 9)
	if err != nil {
		t.Fatal(err)
	}
	defer base.Close()
	store, _, err := base.Storage()
	if err != nil {
		t.Fatal(err)
	}
	meta, err := tensor.NewStridedMetadata(dtype.Float64, mustShape(t, 1, 2, 2), []int64{4, 2, 1})
	if err != nil {
		t.Fatal(err)
	}
	aArg := Argument{Metadata: meta, Storage: store, Offset: 0}
	outArg := Argument{Metadata: meta, Storage: store, Offset: 8} // bergeser 1 elemen
	bArg := floatArg(t, []float64{1, 0, 0, 1}, 2, 2)
	err = Run(ctx, b, KernelSpec{Operation: OpMatMul, DType: dtype.Float64, Layout: tensor.LayoutContiguous},
		Invocation{Inputs: []Argument{aArg, bArg}, Outputs: []Argument{outArg}})
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("batched matmul with aliased output err = %v, want ErrInvalidArgument rejection", err)
	}
}

func mustShape(t *testing.T, dims ...int64) shape.Shape {
	t.Helper()
	s, err := shape.New(dims...)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// Regresi bug-hunt 2026-12-12 (B2): poolStorage tidak
// mengimplementasikan DirectAccess, sehingga storagesOverlap buta
// terhadap sibling retain atas alokasi pool yang sama dan penjaga
// transpose generik lolos padahal output menimpa input yang belum
// selesai dibaca.
func TestTransposeRejectsPoolAliasedOutput(t *testing.T) {
	ctx := context.Background()
	b := NewReferenceCPUBackend()
	pool, err := memory.NewPool(memory.PoolConfig{})
	if err != nil {
		t.Fatal(err)
	}
	base, err := tensor.NewTensorWithAllocator(pool, dtype.Float64, 4, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer base.Close()
	values := make([]float64, 16)
	for i := range values {
		values[i] = float64(i + 1)
	}
	if err := tensor.Write(base, values); err != nil {
		t.Fatal(err)
	}
	store, _, err := base.Storage()
	if err != nil {
		t.Fatal(err)
	}
	inMeta, err := tensor.NewStridedMetadata(dtype.Float64, mustShape(t, 4, 3), []int64{4, 1})
	if err != nil {
		t.Fatal(err)
	}
	outMeta, err := tensor.NewStridedMetadata(dtype.Float64, mustShape(t, 3, 4), []int64{4, 1})
	if err != nil {
		t.Fatal(err)
	}
	retained, err := store.Retain()
	if err != nil {
		t.Fatal(err)
	}
	inArg := Argument{Metadata: inMeta, Storage: store, Offset: 0}
	outArg := Argument{Metadata: outMeta, Storage: retained, Offset: 8}
	defer retained.Release()
	err = Run(ctx, b, KernelSpec{Operation: OpTranspose, DType: dtype.Float64, Layout: tensor.LayoutContiguous, Axes: []int{1, 0}},
		Invocation{Inputs: []Argument{inArg}, Outputs: []Argument{outArg}})
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("transpose with pool-aliased output err = %v, want ErrInvalidArgument rejection", err)
	}
	// Nilai base harus utuh: penolakan terjadi sebelum penulisan apa pun.
	got, err := tensor.Read[float64](base)
	if err != nil {
		t.Fatal(err)
	}
	for i := range values {
		if got[i] != values[i] {
			t.Fatalf("base[%d] = %v after rejected transpose, want %v untouched", i, got[i], values[i])
		}
	}
}

func TestMatMulGenericHugeColumnsZeroInner(t *testing.T) {
	// m*n melampaui ambang staging sehingga jalur contiguous mendelegasikan
	// ke generik; k=0 membuat kedua input kosong. Akumulator generik lama
	// mengalokasikan nCols penuh per worker sebelum penulisan pertama.
	ctx := context.Background()
	b := NewReferenceCPUBackend()
	n := stagedMaxElements + 1000
	aT, err := tensor.NewTensor(dtype.Float32, 1, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer aT.Close()
	bT, err := tensor.NewTensor(dtype.Float32, 0, int64(n))
	if err != nil {
		t.Fatal(err)
	}
	defer bT.Close()
	outT, err := tensor.NewTensor(dtype.Float32, 1, int64(n))
	if err != nil {
		t.Fatal(err)
	}
	defer outT.Close()
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	err = Run(ctx, b, KernelSpec{Operation: OpMatMul, DType: dtype.Float32, Layout: tensor.LayoutContiguous},
		Invocation{Inputs: []Argument{argOfBughunt(t, aT), argOfBughunt(t, bT)}, Outputs: []Argument{argOfBughunt(t, outT)}})
	runtime.ReadMemStats(&after)
	if err != nil {
		t.Fatalf("matmul generic huge columns: %v", err)
	}
	if allocated := after.TotalAlloc - before.TotalAlloc; allocated > 256<<20 {
		t.Fatalf("matmul k=0 mengalokasikan %d byte; akumulator selebar n tidak boleh dibuat", allocated)
	}
	values, err := tensor.Read[float32](outT)
	if err != nil {
		t.Fatal(err)
	}
	if len(values) != int(n) || values[0] != 0 || values[len(values)-1] != 0 {
		t.Fatalf("matmul generic output len=%d first=%v last=%v, want %d zeros", len(values), values[0], values[len(values)-1], n)
	}
}
