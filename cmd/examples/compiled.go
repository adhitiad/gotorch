package main

import (
	"context"
	"fmt"
	"io"
	"sort"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func runCompiled(out io.Writer) error {
	ctx := context.Background()
	g := compiler.NewGraph("compiled-example")
	x, err := g.AddValue(dtype.Float32, []int64{1, 2})
	if err != nil {
		return err
	}
	w, err := g.AddValue(dtype.Float32, []int64{2, 2})
	if err != nil {
		return err
	}
	b, err := g.AddValue(dtype.Float32, []int64{1, 2})
	if err != nil {
		return err
	}
	mm, err := g.AddNode(compiler.OpMatMul, x, w)
	if err != nil {
		return err
	}
	add, err := g.AddNode(compiler.OpAdd, mm.Outputs[0], b)
	if err != nil {
		return err
	}
	rl, err := g.AddNode(compiler.OpRelu, add.Outputs[0])
	if err != nil {
		return err
	}
	if _, err := g.AddNode(compiler.OpOutput, rl.Outputs[0]); err != nil {
		return err
	}
	if err := compiler.AssignInferredOutputs(g); err != nil {
		return fmt.Errorf("AssignInferredOutputs: %w", err)
	}

	xv, err := tensor.From[float32]([]float32{1, -1}, 1, 2)
	if err != nil {
		return err
	}
	defer xv.Close()
	wv, err := tensor.From[float32]([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		return err
	}
	defer wv.Close()
	bv, err := tensor.From[float32]([]float32{0.5, -1}, 1, 2)
	if err != nil {
		return err
	}
	defer bv.Close()

	inputs := map[compiler.ValueID]any{x.ID: xv, w.ID: wv, b.ID: bv}
	compiled, err := compiler.RunCPU(ctx, g, inputs)
	if err != nil {
		return fmt.Errorf("RunCPU: %w", err)
	}
	defer closeTensorMap(compiled)
	eager, err := compiler.RunEager(ctx, g, inputs)
	if err != nil {
		return fmt.Errorf("RunEager: %w", err)
	}
	defer closeTensorMap(eager)

	cVals, cID, err := firstOutputValues(compiled)
	if err != nil {
		return err
	}
	eVals, _, err := firstOutputValues(eager)
	if err != nil {
		return err
	}
	fmt.Fprintf(out, "stage=1 graph=%s nodes=%d\n", g.Name(), len(g.Nodes()))
	fmt.Fprintf(out, "stage=2 compiled_output_id=%d values=%v\n", cID, cVals)
	fmt.Fprintf(out, "stage=3 eager_values=%v match=%t\n", eVals, equalFloat32Slice(cVals, eVals))
	return nil
}

func closeTensorMap(m map[compiler.ValueID]*tensor.Tensor) {
	for _, t := range m {
		if t != nil {
			t.Close()
		}
	}
}

func firstOutputValues(outputs map[compiler.ValueID]*tensor.Tensor) ([]float32, compiler.ValueID, error) {
	ids := make([]compiler.ValueID, 0, len(outputs))
	for id, t := range outputs {
		if t != nil {
			ids = append(ids, id)
		}
	}
	sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
	if len(ids) == 0 {
		return nil, 0, fmt.Errorf("no output tensor")
	}
	id := ids[0]
	vals, err := tensor.Read[float32](outputs[id])
	if err != nil {
		return nil, 0, err
	}
	return vals, id, nil
}

func equalFloat32Slice(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
