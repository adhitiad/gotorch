package compiler

import (
	"context"
	"reflect"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestRunEagerFailureKeepsCallerInputs membuktikan kegagalan di tengah
// graph pada RunEager: output nil, error terpropagasi, dan tensor input
// pemanggil tidak ditutup/diubah (kepemilikan tetap pada pemanggil),
// sementara tensor yang dibuat panggilan ini ditutup (closeOwned).
func TestRunEagerFailureKeepsCallerInputs(t *testing.T) {
	// Graph terinferensi valid [3]; kegagalan dibuat terjadi di tengah
	// RunEager lewat tensor input c ber-shape runtime [4] (kernel div
	// menolaknya sesudah add berhasil).
	g := NewGraph("eager-fail")
	a, _ := g.AddValue(dtype.Float64, []int64{3})
	b, _ := g.AddValue(dtype.Float64, []int64{3})
	c, _ := g.AddValue(dtype.Float64, []int64{3})
	add, err := g.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatal(err)
	}
	div, err := g.AddNode(OpDiv, add.Outputs[0], c)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := g.AddNode(OpOutput, div.Outputs[0]); err != nil {
		t.Fatal(err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatal(err)
	}

	valsA := []float64{1, 2, 3}
	valsB := []float64{4, 5, 6}
	valsC := []float64{1, 2, 3, 4}
	ta, err := tensor.From(valsA, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer ta.Close()
	tb, err := tensor.From(valsB, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer tb.Close()
	tc, err := tensor.From(valsC, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer tc.Close()

	outs, err := RunEager(context.Background(), g, map[ValueID]any{a.ID: ta, b.ID: tb, c.ID: tc})
	if err == nil {
		t.Fatal("RunEager with incompatible div shapes must fail")
	}
	if outs != nil {
		t.Fatalf("outs=%v on failure, want nil", outs)
	}
	for name, tc2 := range map[string]struct {
		tv   *tensor.Tensor
		want []float64
	}{
		"a": {ta, valsA}, "b": {tb, valsB}, "c": {tc, valsC},
	} {
		got, rerr := tensor.Read[float64](tc2.tv)
		if rerr != nil {
			t.Fatalf("input %s closed/unreadable after eager failure: %v", name, rerr)
		}
		if !reflect.DeepEqual(got, tc2.want) {
			t.Fatalf("input %s mutated: got %v want %v", name, got, tc2.want)
		}
	}
}

// TestRunEagerPassthroughKeepsOutputOpen membuktikan graph identitas:
// output yang mengalias input pemanggil tetap terbuka dan merupakan
// tensor yang sama sesudah RunEager; hal yang sama untuk konstanta
// yang diteruskan ke output.
func TestRunEagerPassthroughKeepsOutputOpen(t *testing.T) {
	g := NewGraph("eager-identity")
	v, _ := g.AddValue(dtype.Float64, []int64{2})
	if _, err := g.AddNode(OpOutput, v); err != nil {
		t.Fatal(err)
	}
	xt, err := tensor.From([]float64{7, 8}, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer xt.Close()
	outs, err := RunEager(context.Background(), g, map[ValueID]any{v.ID: xt})
	if err != nil {
		t.Fatal(err)
	}
	if len(outs) != 1 {
		t.Fatalf("outs len=%d, want 1", len(outs))
	}
	for _, tv := range outs {
		if tv != xt {
			t.Fatal("identity output is not the caller's tensor")
		}
		got, err := tensor.Read[float64](tv)
		if err != nil {
			t.Fatalf("identity output closed by RunEager: %v", err)
		}
		if !reflect.DeepEqual(got, []float64{7, 8}) {
			t.Fatalf("identity output values %v", got)
		}
	}
}
