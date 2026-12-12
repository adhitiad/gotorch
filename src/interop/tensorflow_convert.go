package interop

import (
	"fmt"
	"path/filepath"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// T42.2: batas ekspor/impor graf TensorFlow. Subset yang diterima adalah
// GraphDef beku (variabel sudah terlipat menjadi Const oleh tooling TF di
// luar core) dan SavedModel yang meta-grafnya sudah beku dalam bentuk
// yang sama. Graf hasil konversi adalah ONNXModel GoTorch yang dapat
// dieksekusi ONNXExecutor dan diturunkan ke IR compiler (T42.4) — tidak
// ada executor TF kedua. StatefulPartitionedCall/VarHandleOp dan
// kawanannya ditolak eksplisit dengan arahan mengekspor GraphDef beku.

type TFTensorInfo struct {
	Name       string
	DType      dtype.DType
	Shape      []int64
	ShapeKnown bool
}

type TFSignatureInfo struct {
	Name    string
	Inputs  map[string]TFTensorInfo
	Outputs map[string]TFTensorInfo
}

func (s *TFSignatureInfo) InputNames() []string {
	names := make([]string, 0, len(s.Inputs))
	for name := range s.Inputs {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

func (s *TFSignatureInfo) OutputNames() []string {
	names := make([]string, 0, len(s.Outputs))
	for name := range s.Outputs {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

// ParseTFGraphDef mengurai GraphDef beku dan mengonversikannya ke model
// ONNX pada subset T42.2. outputNames kosong berarti output disimpulkan
// sebagai sink graf (nilai yang tidak dikonsumsi node lain) dalam urutan node.
// Kepemilikan: data adalah borrowed untuk durasi panggilan dan tidak
// pernah ditutup; model hasil adalah owned pemanggil (wajib Close).
func ParseTFGraphDef(data []byte, limits ONNXLimits, outputNames []string) (*ONNXModel, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	if int64(len(data)) > limits.MaxFileBytes {
		return nil, &ResourceLimitError{Limit: "tensorflow_file_bytes", Actual: int64(len(data)), Allowed: limits.MaxFileBytes}
	}
	graph, err := parseTFGraphDefBytes(data, limits)
	if err != nil {
		return nil, err
	}
	return convertTFGraph(graph, limits, outputNames, nil, nil)
}

// ImportTFFrozenGraph membaca satu berkas GraphDef beku dari disk dengan
// batas limits yang sama. Model hasil owned pemanggil (wajib Close).
func ImportTFFrozenGraph(path string, limits ONNXLimits, outputNames []string) (*ONNXModel, error) {
	data, err := readTFBoundedFile(path, limits)
	if err != nil {
		return nil, err
	}
	return ParseTFGraphDef(data, limits, outputNames)
}

// ParseTFSavedModel mengurai SavedModel yang meta-grafnya sudah beku dan
// mengembalikan model ONNX hasil konversi beserta signature terpilih.
// signatureName kosong memilih "serving_default", lalu "default", lalu
// satu-satunya signature yang ada. Kepemilikan: data borrowed selama
// panggilan; model hasil owned pemanggil (wajib Close); signatureInfo
// adalah metadata nilai biasa tanpa handle tensor.
func ParseTFSavedModel(data []byte, limits ONNXLimits, signatureName string) (*ONNXModel, *TFSignatureInfo, error) {
	if err := limits.Validate(); err != nil {
		return nil, nil, err
	}
	if int64(len(data)) > limits.MaxFileBytes {
		return nil, nil, &ResourceLimitError{Limit: "tensorflow_file_bytes", Actual: int64(len(data)), Allowed: limits.MaxFileBytes}
	}
	graph, signature, err := parseTFSavedModelBytes(data, limits, signatureName)
	if err != nil {
		return nil, nil, err
	}
	inputRename := make(map[string]string, len(signature.Inputs))
	for key, info := range signature.Inputs {
		inputRename[tfTensorBaseName(info.Name)] = key
	}
	outputRename := make(map[string]string, len(signature.Outputs))
	outputNames := make([]string, 0, len(signature.Outputs))
	for _, key := range signature.OutputNames() {
		outputRename[tfTensorBaseName(signature.Outputs[key].Name)] = key
		outputNames = append(outputNames, signature.Outputs[key].Name)
	}
	model, err := convertTFGraph(graph, limits, outputNames, inputRename, outputRename)
	if err != nil {
		return nil, nil, err
	}
	return model, signature, nil
}

// ImportTFSavedModel membaca saved_model.pb dari satu direktori SavedModel.
// Model hasil owned pemanggil (wajib Close).
func ImportTFSavedModel(dir string, limits ONNXLimits, signatureName string) (*ONNXModel, *TFSignatureInfo, error) {
	data, err := readTFBoundedFile(filepath.Join(dir, "saved_model.pb"), limits)
	if err != nil {
		return nil, nil, err
	}
	return ParseTFSavedModel(data, limits, signatureName)
}

func tfTensorBaseName(ref string) string {
	base, _, _ := strings.Cut(ref, ":")
	return base
}

// tfTensorPort mengurai referensi tensor TF "name:port" (atau "^name"
// untuk dependensi kontrol yang dipanggil pemanggil terpisah).
func tfTensorPort(ref string) (string, int, bool, error) {
	if strings.HasPrefix(ref, "^") {
		return "", -1, true, nil
	}
	idx := strings.LastIndex(ref, ":")
	if idx < 0 {
		return ref, 0, false, nil
	}
	suffix := ref[idx+1:]
	port := 0
	if suffix == "" {
		return "", 0, false, fmt.Errorf("%w: malformed TensorFlow tensor reference %q", errs.ErrInvalidSerialization, ref)
	}
	for _, ch := range suffix {
		if ch < '0' || ch > '9' {
			return ref, 0, false, nil
		}
		port = port*10 + int(ch-'0')
	}
	return ref[:idx], port, false, nil
}

var tfSupportedOps = map[string]bool{
	"Placeholder": true, "Const": true, "Identity": true, "NoOp": true,
	"MatMul": true, "BiasAdd": true, "Add": true, "AddV2": true,
	"Sub": true, "Mul": true, "Div": true, "Neg": true,
	"Exp": true, "Log": true, "Relu": true, "Sigmoid": true, "Tanh": true,
	"Conv2D": true, "MaxPool": true, "AvgPool": true,
	"Softmax": true, "LogSoftmax": true,
	"Reshape": true, "Transpose": true,
	"ReduceMean": true, "ReduceSum": true,
}

// convertTFGraph membungkus internal: pada error, model hasil konversi
// parsial ditutup di sini (pemanggil tidak pernah menerima handle-nya),
// sehingga tidak ada initializer salinan yang bocor.
func convertTFGraph(graph tfGraphDef, limits ONNXLimits, outputNames []string, inputRename, outputRename map[string]string) (*ONNXModel, error) {
	model, err := convertTFGraphInternal(graph, limits, outputNames, inputRename, outputRename)
	if err != nil {
		if model != nil {
			_ = model.Close()
		}
		return nil, err
	}
	return model, nil
}

func convertTFGraphInternal(graph tfGraphDef, limits ONNXLimits, outputNames []string, inputRename, outputRename map[string]string) (*ONNXModel, error) {
	// Tensor hasil parsing dimiliki lokal: SetInitializer menyalin tiap
	// Const ke model, jadi salinan parse selalu ditutup di sini — juga
	// pada jalur error — tanpa pernah menutup tensor milik pemanggil.
	defer closeTFGraphTensors(graph)
	byName := make(map[string]tfNodeDef, len(graph.Nodes))
	for _, node := range graph.Nodes {
		if _, dup := byName[node.Name]; dup {
			return nil, fmt.Errorf("%w: duplicate TensorFlow node name %q", errs.ErrInvalidSerialization, node.Name)
		}
		byName[node.Name] = node
	}
	unsupported := map[string]struct{}{}
	for _, node := range graph.Nodes {
		if !tfSupportedOps[node.Op] {
			unsupported[node.Op] = struct{}{}
		}
	}
	if len(unsupported) > 0 {
		ops := make([]string, 0, len(unsupported))
		for op := range unsupported {
			ops = append(ops, op)
		}
		sort.Strings(ops)
		hint := ""
		if _, hasCall := unsupported["StatefulPartitionedCall"]; hasCall {
			hint = "; export a frozen GraphDef (convert variables to constants) instead of a SavedModel partitioned call"
		}
		return nil, fmt.Errorf("%w: TensorFlow operator(s) %v are outside the frozen-graph subset%s", errs.ErrUnsupportedOperation, ops, hint)
	}

	conv := &tfConverter{
		graph:        graph,
		byName:       byName,
		limits:       limits,
		inputRename:  inputRename,
		outputRename: outputRename,
		alias:        make(map[string]string),
		shapes:       make(map[string][]int64),
		dtypes:       make(map[string]dtype.DType),
		consumed:     make(map[string]bool),
	}
	if err := conv.computeOutputHints(); err != nil {
		return nil, err
	}
	model, err := NewONNXModel(8, 13, "tensorflow-graph")
	if err != nil {
		return nil, err
	}
	conv.model = model
	if err := conv.buildInputs(); err != nil {
		return model, err
	}
	// Const lebih dulu (initializer tidak bergantung urutan), lalu sisa
	// node dalam urutan graf: graf TF beku lazimnya topologis, tetapi
	// dua lintasan ini membuat konversi tidak bergantung pada posisi
	// relatif Const terhadap konsumennya.
	for _, node := range graph.Nodes {
		if node.Op == "Const" {
			if err := conv.convertNode(node); err != nil {
				return model, fmt.Errorf("TensorFlow node %q (%s): %w", node.Name, node.Op, err)
			}
		}
	}
	for _, node := range graph.Nodes {
		if node.Op == "Const" {
			continue
		}
		if err := conv.convertNode(node); err != nil {
			return model, fmt.Errorf("TensorFlow node %q (%s): %w", node.Name, node.Op, err)
		}
	}
	outputs, err := conv.resolveOutputs(outputNames)
	if err != nil {
		return model, err
	}
	for _, outName := range outputs {
		dt := conv.dtypes[outName]
		if dt == dtype.Invalid {
			dt = dtype.Float32
		}
		info := ONNXValueInfo{Name: outName, DType: dt, ShapeKnown: false}
		if dims, known := conv.shapes[outName]; known && dims != nil && tfDimsAllKnown(dims) {
			info.Shape = append([]int64(nil), dims...)
			info.ShapeKnown = true
		}
		if err := model.AddOutput(info); err != nil {
			return model, err
		}
	}
	// Daftarkan bentuk/dtype terlacak konverter sebagai value-info
	// internal (pola yang sama dengan importer ONNX): propagasi bentuk
	// bawaan validator ("first known shape") tidak cukup untuk graf
	// hasil translasi, sementara konverter melacak bentuk tiap nilai —
	// termasuk rank dimensi dinamis (-1) dari Placeholder TF.
	for name, dims := range conv.shapes {
		if dims == nil {
			continue
		}
		model.shapes[name] = append([]int64(nil), dims...)
		if dt := conv.dtypes[name]; dt != dtype.Invalid {
			model.types[name] = dt
		}
	}
	if err := validateONNXModel(model); err != nil {
		return model, fmt.Errorf("converted TensorFlow graph: %w", err)
	}
	return model, nil
}

type tfConverter struct {
	graph        tfGraphDef
	byName       map[string]tfNodeDef
	limits       ONNXLimits
	model        *ONNXModel
	inputRename  map[string]string
	outputRename map[string]string
	alias        map[string]string // nama tensor TF -> nama nilai ONNX
	shapes       map[string][]int64
	dtypes       map[string]dtype.DType
	consumed     map[string]bool
	// outputHints: nama node TF -> nama nilai ONNX final hasil rename
	// signature yang dipropagasi mundur melewati node Identity (yang
	// selalu dielisi karena op Identity ONNX tidak terdaftar di builder
	// GoTorch). Node penghasil akhir nilai menyimpan nama ini.
	outputHints map[string]string
}

// computeOutputHints menyebarkan outputRename mundur melewati rantai
// Identity: bila Identity I (output signature R) membaca tensor B, maka
// B diproduksi langsung dengan nama R oleh node penghasilnya.
func (c *tfConverter) computeOutputHints() error {
	c.outputHints = make(map[string]string, len(c.outputRename))
	for base, renamed := range c.outputRename {
		c.outputHints[base] = renamed
	}
	for pass := 0; pass < len(c.graph.Nodes)+1; pass++ {
		changed := false
		for _, node := range c.graph.Nodes {
			if node.Op != "Identity" || len(node.Inputs) == 0 {
				continue
			}
			hint, ok := c.outputHints[node.Name]
			if !ok {
				continue
			}
			source, _, control, err := tfTensorPort(node.Inputs[0])
			if err != nil || control {
				continue
			}
			if existing, exists := c.outputHints[source]; exists && existing != hint {
				return fmt.Errorf("%w: TensorFlow tensor %q would need two output names %q and %q (through Identity %q)", errs.ErrUnsupportedOperation, source, existing, hint, node.Name)
			}
			if _, exists := c.outputHints[source]; !exists {
				c.outputHints[source] = hint
				changed = true
			}
		}
		if !changed {
			return nil
		}
	}
	return nil
}

// outputNameFor adalah nama nilai ONNX untuk output node TF saat node
// itu diproduksi: hint rename (signature lewat Identity) menang atas
// nama hasil onnxName biasa.
func (c *tfConverter) outputNameFor(tfBase string) string {
	if hint, ok := c.outputHints[tfBase]; ok {
		return hint
	}
	return c.onnxName(tfBase)
}

func (c *tfConverter) onnxName(tfBase string) string {
	if renamed, ok := c.inputRename[tfBase]; ok {
		return renamed
	}
	if renamed, ok := c.outputRename[tfBase]; ok {
		return renamed
	}
	if aliased, ok := c.alias[tfBase]; ok {
		return aliased
	}
	return tfBase
}
