package main

import (
	"fmt"
	"io"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/interop"
)

func runInterop(out io.Writer) error {
	model, err := interop.NewONNXModel(10, 13, "interop-example")
	if err != nil {
		return fmt.Errorf("NewONNXModel: %w", err)
	}
	if err := model.AddInput(interop.ONNXValueInfo{Name: "x", DType: dtype.Float32, Shape: []int64{2}}); err != nil {
		return err
	}
	if err := model.AddInput(interop.ONNXValueInfo{Name: "w", DType: dtype.Float32, Shape: []int64{2}}); err != nil {
		return err
	}
	if err := model.AddNode(interop.ONNXNode{OpType: "Add", Inputs: []string{"x", "w"}, Outputs: []string{"y"}}); err != nil {
		return err
	}
	if err := model.AddOutput(interop.ONNXValueInfo{Name: "y", DType: dtype.Float32, Shape: []int64{2}}); err != nil {
		return err
	}

	data, err := interop.MarshalONNX(model)
	if err != nil {
		return fmt.Errorf("MarshalONNX: %w", err)
	}
	imported, err := interop.ParseONNX(data, interop.DefaultONNXLimits())
	if err != nil {
		return fmt.Errorf("ParseONNX: %w", err)
	}

	fmt.Fprintf(out, "stage=1 format=onnx bytes=%d\n", len(data))
	fmt.Fprintf(out, "stage=2 graph=%s inputs=%d outputs=%d nodes=%d\n", imported.Name, len(imported.Inputs), len(imported.Outputs), len(imported.Nodes))
	if len(imported.Nodes) > 0 {
		fmt.Fprintf(out, "stage=3 node[0]=%s\n", imported.Nodes[0].OpType)
	}
	return nil
}
