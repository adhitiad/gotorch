package main

import (
	"context"
	"fmt"
	"io"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func runBackend(out io.Writer) error {
	ctx := context.Background()
	reg, err := compute.NewDefaultCPURegistry()
	if err != nil {
		return fmt.Errorf("NewDefaultCPURegistry: %w", err)
	}
	defer reg.Close()

	backends := reg.Backends()
	fmt.Fprintf(out, "stage=1 backends=%d\n", len(backends))
	for i, name := range backends {
		fmt.Fprintf(out, "stage=1 backend[%d]=%s\n", i, name)
	}

	a, err := tensor.From([]float32{1, 2, 3, 4}, 4)
	if err != nil {
		return err
	}
	defer a.Close()
	b, err := tensor.From([]float32{5, 6, 7, 8}, 4)
	if err != nil {
		return err
	}
	defer b.Close()
	outT, err := tensor.From(make([]float32, 4), 4)
	if err != nil {
		return err
	}
	defer outT.Close()

	aMeta, err := a.Metadata()
	if err != nil {
		return err
	}
	bMeta, err := b.Metadata()
	if err != nil {
		return err
	}
	oMeta, err := outT.Metadata()
	if err != nil {
		return err
	}
	aStor, _, err := a.Storage()
	if err != nil {
		return err
	}
	bStor, _, err := b.Storage()
	if err != nil {
		return err
	}
	oStor, _, err := outT.Storage()
	if err != nil {
		return err
	}

	spec := compute.KernelSpec{Operation: compute.OpAdd, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	call := compute.Invocation{
		Inputs:  []compute.Argument{{Metadata: aMeta, Storage: aStor}, {Metadata: bMeta, Storage: bStor}},
		Outputs: []compute.Argument{{Metadata: oMeta, Storage: oStor}},
	}
	decision, err := reg.Explain(spec, call)
	if err != nil {
		return fmt.Errorf("explain: %w", err)
	}
	fmt.Fprintf(out, "stage=2 op=add selected=%s fallback=%t\n", decision.Selected, decision.Fallback)
	if err := reg.Execute(ctx, spec, call); err != nil {
		return fmt.Errorf("execute: %w", err)
	}
	values, err := tensor.Read[float32](outT)
	if err != nil {
		return err
	}
	fmt.Fprintf(out, "stage=3 output=%v\n", values)
	return nil
}
