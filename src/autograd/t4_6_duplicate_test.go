package autograd

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

func TestGatherScatterDuplicateIndexGrad(t *testing.T) {
	ctx := context.Background()
	// gather duplicate index accumulates grad
	tape := NewTape()
	defer tape.Close()
	data, _ := tensor.From([]float64{1, 2, 3}, 3)
	idx, _ := tensor.From([]int32{0, 0, 2}, 3)
	defer data.Close()
	defer idx.Close()
	vd, _ := tape.NewVariable(data, true)
	vi, _ := tape.NewVariable(idx, false)
	g, err := tape.Gather(vd, vi, 0)
	if err != nil {
		t.Fatal(err)
	}
	s, err := tape.Sum(g)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(ctx, s); err != nil {
		t.Fatal(err)
	}
	gd, _ := vd.Grad()
	defer gd.Close()
	got, _ := tensor.Read[float64](gd)
	// indices 0,0,2 => grad accumulates at 0 twice
	if got[0] != 2 || got[1] != 0 || got[2] != 1 {
		t.Fatalf("gather grad=%v", got)
	}

	// scatter duplicate index last-write-wins
	tape2 := NewTape()
	defer tape2.Close()
	d2, _ := tensor.From([]float64{1, 2, 3}, 3)
	i2, _ := tensor.From([]int32{1, 1}, 2)
	s2, _ := tensor.From([]float64{10, 20}, 2)
	defer d2.Close()
	defer i2.Close()
	defer s2.Close()
	vd2, _ := tape2.NewVariable(d2, true)
	vi2, _ := tape2.NewVariable(i2, false)
	vs2, _ := tape2.NewVariable(s2, true)
	sc, err := tape2.Scatter(vd2, vi2, vs2, 0)
	if err != nil {
		t.Fatal(err)
	}
	sum2, err := tape2.Sum(sc)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape2.Backward(ctx, sum2); err != nil {
		t.Fatal(err)
	}
	gd2, _ := vd2.Grad()
	defer gd2.Close()
	gs2, _ := vs2.Grad()
	defer gs2.Close()
	gdv, _ := tensor.Read[float64](gd2)
	gsv, _ := tensor.Read[float64](gs2)
	// position 1 overwritten by last src => data grad at 1 is 0, last src gets grad 1, first src gets 0
	if gdv[1] != 0 {
		t.Fatalf("scatter data grad=%v", gdv)
	}
	if gsv[0] != 0 || gsv[1] != 1 {
		t.Fatalf("scatter src grad=%v", gsv)
	}
}
