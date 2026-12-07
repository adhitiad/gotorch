package interop

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

func validExternalPyTorchPlan(source, output string) PyTorchConversionPlan {
	return PyTorchConversionPlan{
		Pathway:                      PyTorchConversionAuditedExternalConverter,
		SourceArtifact:               source,
		OutputArtifact:               output,
		ConverterName:                "pytorch-converter",
		ConverterVersion:             "1.2.3",
		PyTorchVersion:               "2.4.0",
		ConverterRuntime:             PyTorchConverterRuntimePythonExternal,
		TrustedExecutionAcknowledged: true,
	}
}

func TestT114ConversionPathwaysDefined(t *testing.T) {
	pathways := PyTorchConversionPathways()
	if len(pathways) != 3 {
		t.Fatalf("pathways = %d, want 3", len(pathways))
	}
	seen := make(map[PyTorchConversionPath]PyTorchConversionPathwayDefinition, len(pathways))
	for _, definition := range pathways {
		if err := definition.Pathway.Validate(); err != nil {
			t.Fatalf("pathway %q: %v", definition.Pathway, err)
		}
		if _, duplicate := seen[definition.Pathway]; duplicate {
			t.Fatalf("duplicate pathway %q", definition.Pathway)
		}
		seen[definition.Pathway] = definition
	}
	if !seen[PyTorchConversionStateDictSafetensors].CoreParsesSource {
		t.Fatal("state-dict pathway must parse its Safetensors source in core")
	}
	if !seen[PyTorchConversionSupportedONNX].CoreParsesSource {
		t.Fatal("ONNX pathway must parse its ONNX source in core")
	}
	external := seen[PyTorchConversionAuditedExternalConverter]
	if external.CoreParsesSource || !external.ExternalExecutionRequired {
		t.Fatalf("external pathway must not parse source in core: %+v", external)
	}
}

func TestT114ValidConversionPlans(t *testing.T) {
	directPlan := PyTorchConversionPlan{
		Pathway:        PyTorchConversionStateDictSafetensors,
		SourceArtifact: "exported.safetensors",
		OutputArtifact: "converted.safetensors",
	}
	if err := directPlan.Validate(); err != nil {
		t.Fatalf("direct Safetensors plan should validate: %v", err)
	}

	onnxPlan := PyTorchConversionPlan{
		Pathway:        PyTorchConversionSupportedONNX,
		SourceArtifact: "exported.onnx",
		OutputArtifact: "converted.onnx",
	}
	if err := onnxPlan.Validate(); err != nil {
		t.Fatalf("supported ONNX plan should validate: %v", err)
	}

	// Jejak sumber .pt hanya merupakan metadata converter eksternal. Pemvalidasian
	// rencana tidak membuka berkas sumber.
	externalPlan := validExternalPyTorchPlan("checkpoint.pt", "converted.safetensors")
	if err := externalPlan.Validate(); err != nil {
		t.Fatalf("audited external converter plan should validate: %v", err)
	}
}

func TestT114RejectsDirectPicklePlans(t *testing.T) {
	cases := []PyTorchConversionPlan{
		{
			Pathway:        PyTorchConversionStateDictSafetensors,
			SourceArtifact: "checkpoint.pt",
			OutputArtifact: "converted.safetensors",
		},
		{
			Pathway:        PyTorchConversionStateDictSafetensors,
			SourceArtifact: "checkpoint.pkl",
			OutputArtifact: "converted.safetensors",
		},
		{
			Pathway:        PyTorchConversionSupportedONNX,
			SourceArtifact: "checkpoint.pt",
			OutputArtifact: "converted.onnx",
		},
	}
	for _, plan := range cases {
		if err := plan.Validate(); !errors.Is(err, errs.ErrUnsupportedOperation) {
			t.Fatalf("plan %+v should reject pickle source, got %v", plan, err)
		}
	}
}

func TestT114RejectsUnsafeExternalConverterPlans(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(*PyTorchConversionPlan)
		want   error
	}{
		{"missing trusted acknowledgement", func(p *PyTorchConversionPlan) { p.TrustedExecutionAcknowledged = false }, errs.ErrInvalidArgument},
		{"missing converter name", func(p *PyTorchConversionPlan) { p.ConverterName = "" }, errs.ErrInvalidArgument},
		{"missing converter version", func(p *PyTorchConversionPlan) { p.ConverterVersion = "" }, errs.ErrInvalidArgument},
		{"floating converter version", func(p *PyTorchConversionPlan) { p.ConverterVersion = "latest" }, errs.ErrInvalidArgument},
		{"missing PyTorch version", func(p *PyTorchConversionPlan) { p.PyTorchVersion = "" }, errs.ErrInvalidArgument},
		{"unknown runtime", func(p *PyTorchConversionPlan) { p.ConverterRuntime = "hosted" }, errs.ErrInvalidArgument},
		{"python runtime dependency", func(p *PyTorchConversionPlan) { p.RequiresPythonAtRuntime = true }, errs.ErrUnsupportedOperation},
		{"wrong output format", func(p *PyTorchConversionPlan) { p.OutputArtifact = "converted.onnx" }, errs.ErrUnsupportedOperation},
		{"same artifact", func(p *PyTorchConversionPlan) { p.OutputArtifact = p.SourceArtifact }, errs.ErrInvalidArgument},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			plan := validExternalPyTorchPlan("checkpoint.pt", "converted.safetensors")
			tc.mutate(&plan)
			if err := plan.Validate(); !errors.Is(err, tc.want) {
				t.Fatalf("plan validation error = %v, want %v", err, tc.want)
			}
		})
	}
}

func TestT114MarshalStateDictSafetensorsRoundTrip(t *testing.T) {
	state := nn.NewStateDict()
	defer state.Close()

	weight := mustTensor(t, []float32{1, 2, 3, 4}, 2, 2)
	defer weight.Close()
	if err := state.Put("layer.weight", weight); err != nil {
		t.Fatalf("state.Put weight: %v", err)
	}
	bias := mustTensor(t, []float32{5, 6}, 2)
	defer bias.Close()
	if err := state.Put("layer.bias", bias); err != nil {
		t.Fatalf("state.Put bias: %v", err)
	}

	data, err := MarshalStateDictSafetensors(state, map[string]string{"source": "gotorch"}, DefaultSafetensorsLimits())
	if err != nil {
		t.Fatalf("MarshalStateDictSafetensors: %v", err)
	}
	file, err := ParseSafetensors(data, DefaultSafetensorsLimits())
	if err != nil {
		t.Fatalf("ParseSafetensors: %v", err)
	}
	names := file.Names()
	if len(names) != 2 || names[0] != "layer.bias" || names[1] != "layer.weight" {
		t.Fatalf("converted tensor names = %v", names)
	}
	if file.CustomMetadata()["source"] != "gotorch" {
		t.Fatalf("converted metadata = %v", file.CustomMetadata())
	}
	converted, err := file.Tensor("layer.weight")
	if err != nil {
		t.Fatalf("converted Tensor: %v", err)
	}
	defer converted.Close()
	values, err := tensor.Read[float32](converted)
	if err != nil {
		t.Fatalf("tensor.Read: %v", err)
	}
	want := []float32{1, 2, 3, 4}
	for i := range want {
		if values[i] != want[i] {
			t.Fatalf("converted value[%d] = %v, want %v", i, values[i], want[i])
		}
	}
}

func TestT114StateDictConversionRejectsEmptyAndNil(t *testing.T) {
	if _, err := MarshalStateDictSafetensors(nil, nil, DefaultSafetensorsLimits()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil state error = %v, want ErrInvalidArgument", err)
	}
	empty := nn.NewStateDict()
	defer empty.Close()
	if _, err := MarshalStateDictSafetensors(empty, nil, DefaultSafetensorsLimits()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("empty state error = %v, want ErrInvalidArgument", err)
	}
}

func TestT114ExternalConverterOutputValidatedWithoutOpeningPickleSource(t *testing.T) {
	dir := t.TempDir()
	output := filepath.Join(dir, "converted.safetensors")
	source := filepath.Join(dir, "checkpoint.pt")
	if _, err := os.Stat(source); !os.IsNotExist(err) {
		t.Fatalf("test precondition: fake pickle source must not exist, stat err = %v", err)
	}

	state := nn.NewStateDict()
	defer state.Close()
	weight := mustTensor(t, []float32{7, 8}, 2)
	defer weight.Close()
	if err := state.Put("weight", weight); err != nil {
		t.Fatalf("state.Put: %v", err)
	}
	if err := WriteStateDictSafetensorsFile(output, state, nil, DefaultSafetensorsLimits()); err != nil {
		t.Fatalf("WriteStateDictSafetensorsFile: %v", err)
	}

	plan := validExternalPyTorchPlan(source, output)
	report, err := ValidateConvertedPyTorchArtifact(plan, DefaultSafetensorsLimits(), DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ValidateConvertedPyTorchArtifact: %v", err)
	}
	if report.TensorCount != 1 || len(report.TensorNames) != 1 || report.TensorNames[0] != "weight" {
		t.Fatalf("report = %+v", report)
	}
	if report.DTypeCounts[dtype.Float32.String()] != 1 {
		t.Fatalf("dtype counts = %v", report.DTypeCounts)
	}
	if _, err := os.Stat(source); !os.IsNotExist(err) {
		t.Fatalf("core validation created or opened unexpected source, stat err = %v", err)
	}
}

func TestT114DirectPlanDoesNotValidatePickleSourceEvenWithValidOutput(t *testing.T) {
	dir := t.TempDir()
	output := filepath.Join(dir, "converted.safetensors")
	if err := os.WriteFile(output, []byte("not safetensors"), 0o600); err != nil {
		t.Fatalf("write output fixture: %v", err)
	}
	plan := PyTorchConversionPlan{
		Pathway:        PyTorchConversionStateDictSafetensors,
		SourceArtifact: filepath.Join(dir, "checkpoint.pt"),
		OutputArtifact: output,
	}
	if err := plan.Validate(); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("direct pickle plan error = %v, want ErrUnsupportedOperation", err)
	}
	if _, err := ValidateConvertedPyTorchArtifact(plan, DefaultSafetensorsLimits(), DefaultONNXLimits()); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("validate converted error = %v, want ErrUnsupportedOperation", err)
	}
}

func TestT114ONNXConversionArtifactValidated(t *testing.T) {
	dir := t.TempDir()
	output := filepath.Join(dir, "converted.onnx")

	model, err := NewONNXModel(8, 13, "converted")
	if err != nil {
		t.Fatalf("NewONNXModel: %v", err)
	}
	defer model.Close()
	weight := mustTensor(t, []float32{1, 2}, 2)
	defer weight.Close()
	if err := model.SetInitializer("w", weight); err != nil {
		t.Fatalf("SetInitializer: %v", err)
	}
	if err := model.AddInput(ONNXValueInfo{Name: "x", DType: dtype.Float32, Shape: []int64{2}}); err != nil {
		t.Fatalf("AddInput: %v", err)
	}
	if err := model.AddNode(ONNXNode{Name: "add", OpType: "Add", Inputs: []string{"x", "w"}, Outputs: []string{"y"}}); err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if err := model.AddOutput(ONNXValueInfo{Name: "y", DType: dtype.Float32, Shape: []int64{2}}); err != nil {
		t.Fatalf("AddOutput: %v", err)
	}
	if err := ExportONNX(output, model); err != nil {
		t.Fatalf("ExportONNX: %v", err)
	}

	plan := PyTorchConversionPlan{
		Pathway:        PyTorchConversionSupportedONNX,
		SourceArtifact: "exported.onnx",
		OutputArtifact: output,
	}
	report, err := ValidateConvertedPyTorchArtifact(plan, DefaultSafetensorsLimits(), DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ValidateConvertedPyTorchArtifact: %v", err)
	}
	if report.NodeCount != 1 || report.TensorCount != 1 || report.DTypeCounts[dtype.Float32.String()] != 1 {
		t.Fatalf("ONNX report = %+v", report)
	}
}

func TestT114FakePicklePayloadRejectedByExtension(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "checkpoint.pt")
	payload := []byte{0x80, 0x04, 'c', 'o', 's'}
	if err := os.WriteFile(path, payload, 0o600); err != nil {
		t.Fatalf("write fake pickle: %v", err)
	}
	if err := CheckWeightSourceSupported(path); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("fake pickle source error = %v, want ErrUnsupportedOperation", err)
	}
}
