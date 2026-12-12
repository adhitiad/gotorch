package compute

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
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
	err = Run(ctx, b, KernelSpec{Operation: OpMatMul, DType: dtype.Float32, Layout: tensor.LayoutContiguous},
		Invocation{Inputs: []Argument{argOfBughunt(t, aT), argOfBughunt(t, bT)}, Outputs: []Argument{argOfBughunt(t, outT)}})
	if err != nil {
		t.Fatalf("matmul generic huge columns: %v", err)
	}
	values, err := tensor.Read[float32](outT)
	if err != nil {
		t.Fatal(err)
	}
	if len(values) != int(n) || values[0] != 0 || values[len(values)-1] != 0 {
		t.Fatalf("matmul generic output len=%d first=%v last=%v, want %d zeros", len(values), values[0], values[len(values)-1], n)
	}
}
