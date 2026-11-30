package interop_test

import (
	"context"
	"fmt"
	"os"
	"path/filepath"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

func workflowMust(err error) {
	if err != nil {
		panic(err)
	}
}

func workflowTempDir() string {
	dir, err := os.MkdirTemp("", "gotorch-workflow-*")
	workflowMust(err)
	return dir
}

func ExampleLoadSafetensorsWeights_directGo() {
	dir := workflowTempDir()
	defer os.RemoveAll(dir)

	value, err := tensor.From([]float32{1, 2, 3, 4}, 2, 2)
	workflowMust(err)
	defer value.Close()

	indexJSON := []byte(`{"metadata":{"total_size":16},"weight_map":{"model.layer.weight":"model.safetensors"}}`)
	workflowMust(os.WriteFile(filepath.Join(dir, interop.SafetensorsIndexFileName), indexJSON, 0o600))
	workflowMust(interop.WriteSafetensorsFile(filepath.Join(dir, "model.safetensors"),
		[]interop.SafetensorsWriteEntry{{Name: "model.layer.weight", Tensor: value}},
		nil, interop.DefaultSafetensorsLimits()))

	index, err := interop.ReadSafetensorsIndexFile(filepath.Join(dir, interop.SafetensorsIndexFileName),
		interop.DefaultSafetensorsIndexLimits())
	workflowMust(err)

	mapper := interop.SafetensorsWeightMapFunc(func(source string) (string, bool) {
		if source == "model.layer.weight" {
			return "layer.weight", true
		}
		return "", false
	})
	state, diagnostics, err := interop.LoadSafetensorsWeights(context.Background(), dir, index,
		interop.SafetensorsLoadOptions{
			Expected:      []string{"model.layer.weight"},
			Mapper:        mapper,
			Strict:        true,
			ExpectedDType: dtype.Float32,
		}, interop.DefaultSafetensorsLoadLimits())
	workflowMust(err)
	defer state.Close()

	fmt.Println(state.Names())
	fmt.Println(diagnostics.Empty())

	// Output:
	// [layer.weight]
	// true
}

func ExampleWriteNativeStateFile_directGo() {
	dir := workflowTempDir()
	defer os.RemoveAll(dir)

	value, err := tensor.From([]float32{1, 2, 3, 4}, 2, 2)
	workflowMust(err)

	state := nn.NewStateDict()
	workflowMust(state.Put("layer.weight", value))
	workflowMust(value.Close())

	path := filepath.Join(dir, "state.gotmodel")
	workflowMust(interop.WriteNativeStateFile(path, state,
		map[string]string{"source": "go"}, interop.DefaultNativeLimits()))
	workflowMust(state.Close())

	file, err := interop.ReadNativeFile(path, interop.DefaultNativeLimits())
	workflowMust(err)
	restored, err := file.StateDict()
	workflowMust(err)
	defer restored.Close()

	fmt.Println(restored.Names())
	fmt.Println(file.PayloadVersion)

	// Output:
	// [layer.weight]
	// 1
}

func ExampleExportONNX_directGo() {
	model, err := interop.NewONNXModel(10, 13, "go_graph")
	workflowMust(err)
	defer model.Close()

	workflowMust(model.AddInput(interop.ONNXValueInfo{Name: "x", DType: dtype.Float32, Shape: []int64{2}}))
	workflowMust(model.AddInput(interop.ONNXValueInfo{Name: "w", DType: dtype.Float32, Shape: []int64{2}}))
	workflowMust(model.AddNode(interop.ONNXNode{
		Name: "add", OpType: "Add", Inputs: []string{"x", "w"}, Outputs: []string{"y"},
	}))
	workflowMust(model.AddOutput(interop.ONNXValueInfo{Name: "y", DType: dtype.Float32, Shape: []int64{2}}))

	data, err := interop.MarshalONNX(model)
	workflowMust(err)
	imported, err := interop.ParseONNX(data, interop.DefaultONNXLimits())
	workflowMust(err)
	defer imported.Close()

	nodes := imported.NodesCopy()
	fmt.Println(len(data) > 0)
	fmt.Println(len(nodes))
	fmt.Println(nodes[0].GoTorchOp)

	// Output:
	// true
	// 1
	// add
}
