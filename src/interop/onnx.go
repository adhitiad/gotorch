package interop

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"sync"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

const (
	// MinONNXIRVersion dan MaxONNXIRVersion adalah rentang IR yang diterima importer.
	MinONNXIRVersion int64 = 7
	MaxONNXIRVersion int64 = 10
	// MinONNXOpset dan MaxONNXOpset adalah rentang opset domain default yang diterima.
	MinONNXOpset int64 = 7
	MaxONNXOpset int64 = 22

	onnxDefaultDomain = ""
)

// ONNXLimits membatasi alokasi saat mengurai file ONNX yang tidak dipercaya.
type ONNXLimits struct {
	MaxFileBytes    int64 `json:"max_file_bytes"`
	MaxMessageBytes int   `json:"max_message_bytes"`
	MaxNodes        int   `json:"max_nodes"`
	MaxTensors      int   `json:"max_tensors"`
	MaxAttributes   int   `json:"max_attributes"`
	MaxDims         int   `json:"max_dims"`
	MaxElements     int64 `json:"max_elements"`
	MaxStringBytes  int   `json:"max_string_bytes"`
	MaxDepth        int   `json:"max_depth"`
	MaxInputs       int   `json:"max_inputs"`
	MaxOutputs      int   `json:"max_outputs"`
	// AllowExternalData mengontrol apakah initializer dengan data_location
	// EXTERNAL boleh dimuat dari berkas sibling. Nilai nol (default) berarti
	// data eksternal ditolak; pengimpor dalam memori tanpa direktori basis
	// selalu menolaknya.
	AllowExternalData bool `json:"allow_external_data,omitempty"`
	// MaxExternalDataBytes membatasi total byte payload eksternal yang
	// dimuat untuk satu model. Wajib positif bila AllowExternalData true.
	MaxExternalDataBytes int64 `json:"max_external_data_bytes,omitempty"`
	// MaxExternalTensors membatasi jumlah initializer eksternal. Wajib
	// positif bila AllowExternalData true.
	MaxExternalTensors int `json:"max_external_tensors,omitempty"`
}

// DefaultONNXLimits mengembalikan batas konservatif untuk model lokal.
func DefaultONNXLimits() ONNXLimits {
	return ONNXLimits{
		MaxFileBytes:         256 << 20,
		MaxMessageBytes:      16 << 20,
		MaxNodes:             10000,
		MaxTensors:           4096,
		MaxAttributes:        64,
		MaxDims:              16,
		MaxElements:          1 << 26,
		MaxStringBytes:       4096,
		MaxDepth:             16,
		MaxInputs:            64,
		MaxOutputs:           64,
		MaxExternalDataBytes: 256 << 20,
		MaxExternalTensors:   4096,
	}
}

// Validate memeriksa bahwa semua batas ONNX positif dan konsisten.
func (l ONNXLimits) Validate() error {
	if l.MaxFileBytes <= 0 || l.MaxElements <= 0 {
		return fmt.Errorf("%w: ONNX size limits must be positive", errs.ErrInvalidArgument)
	}
	if l.MaxMessageBytes <= 0 || l.MaxNodes <= 0 || l.MaxTensors <= 0 || l.MaxAttributes <= 0 ||
		l.MaxDims <= 0 || l.MaxStringBytes <= 0 || l.MaxDepth <= 0 || l.MaxInputs <= 0 || l.MaxOutputs <= 0 {
		return fmt.Errorf("%w: ONNX count limits must be positive", errs.ErrInvalidArgument)
	}
	if int64(l.MaxMessageBytes) > l.MaxFileBytes {
		return fmt.Errorf("%w: ONNX message limit must not exceed file limit", errs.ErrInvalidArgument)
	}
	if l.MaxExternalDataBytes < 0 || l.MaxExternalTensors < 0 {
		return fmt.Errorf("%w: ONNX external data limits must not be negative", errs.ErrInvalidArgument)
	}
	if l.AllowExternalData && (l.MaxExternalDataBytes <= 0 || l.MaxExternalTensors <= 0) {
		return fmt.Errorf("%w: ONNX external data limits must be positive when external data is allowed", errs.ErrInvalidArgument)
	}
	return nil
}

// ONNXAttributeKind mengklasifikasikan atribut NodeProto yang didukung.
type ONNXAttributeKind uint8

const (
	ONNXAttributeInt ONNXAttributeKind = iota + 1
	ONNXAttributeFloat
	ONNXAttributeString
	ONNXAttributeInts
	ONNXAttributeFloats
)

// ONNXAttribute adalah salinan atribut node yang sudah dibatasi ukurannya.
type ONNXAttribute struct {
	Name   string            `json:"name"`
	Kind   ONNXAttributeKind `json:"kind"`
	Int    int64             `json:"int,omitempty"`
	Float  float32           `json:"float,omitempty"`
	Text   string            `json:"text,omitempty"`
	Ints   []int64           `json:"ints,omitempty"`
	Floats []float32         `json:"floats,omitempty"`
}

// Clone mengembalikan salinan bebas alias dari atribut.
func (a ONNXAttribute) Clone() ONNXAttribute {
	a.Ints = append([]int64(nil), a.Ints...)
	a.Floats = append([]float32(nil), a.Floats...)
	return a
}

// ONNXNode adalah satu NodeProto yang dipetakan ke operasi GoTorch.
type ONNXNode struct {
	Name       string                   `json:"name"`
	OpType     string                   `json:"op_type"`
	Domain     string                   `json:"domain"`
	Inputs     []string                 `json:"inputs"`
	Outputs    []string                 `json:"outputs"`
	Attributes map[string]ONNXAttribute `json:"attributes"`
	GoTorchOp  string                   `json:"gotorch_op"`
	Status     SupportStatus            `json:"status"`
}

// Clone mengembalikan salinan bebas alias dari node.
func (n ONNXNode) Clone() ONNXNode {
	n.Inputs = append([]string(nil), n.Inputs...)
	n.Outputs = append([]string(nil), n.Outputs...)
	attributes := make(map[string]ONNXAttribute, len(n.Attributes))
	for name, value := range n.Attributes {
		attributes[name] = value.Clone()
	}
	n.Attributes = attributes
	return n
}

// ONNXValueInfo mendeskripsikan input atau output graph.
type ONNXValueInfo struct {
	Name       string      `json:"name"`
	DType      dtype.DType `json:"dtype"`
	Shape      []int64     `json:"shape"`
	ShapeKnown bool        `json:"shape_known"`
}

// Clone mengembalikan salinan bebas alias dari deskripsi nilai.
func (v ONNXValueInfo) Clone() ONNXValueInfo {
	v.Shape = append([]int64(nil), v.Shape...)
	return v
}

// ONNXModel adalah graph ONNX yang sudah diurai dan divalidasi.
type ONNXModel struct {
	IRVersion int64
	Opsets    map[string]int64
	Name      string
	Inputs    []ONNXValueInfo
	Outputs   []ONNXValueInfo
	Nodes     []ONNXNode

	// mu melindungi initializers/shapes/types/Opsets terhadap Close
	// konkuren dengan pembaca publik (Initializer, InitializerNames,
	// ValueShape, ValueDType, Opset) dan snapshot executor. Field
	// publik Inputs/Outputs/Nodes tetap tanpa proteksi: mutasinya
	// adalah tanggung jawab pemanggil builder (sebagaimana kontrak
	// executor yang melarang Close di tengah Run).
	mu           sync.RWMutex
	closed       bool
	initializers map[string]*tensor.Tensor
	shapes       map[string][]int64
	types        map[string]dtype.DType
	limits       ONNXLimits

	// externalBaseDir adalah direktori basis untuk menyelesaikan lokasi
	// data eksternal. Kosong berarti data eksternal tidak dapat dimuat.
	externalBaseDir string
	// externalCount dan externalBytes melacak penggunaan batas eksternal
	// selama penguraian (direset pada setiap Parse).
	externalCount int
	externalBytes int64
}

// ImportONNX membaca dan memvalidasi file ONNX dengan batas yang diberikan.
func ImportONNX(path string, limits ONNXLimits) (*ONNXModel, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	if _, err := statRegularFile(path); err != nil {
		return nil, err
	}
	file, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open ONNX file: %w", err)
	}
	defer file.Close()

	readLimit := limits.MaxFileBytes
	if readLimit < maxNativeInt64 {
		readLimit++
	}
	data, err := io.ReadAll(io.LimitReader(file, readLimit))
	if err != nil {
		return nil, fmt.Errorf("read ONNX file: %w", err)
	}
	// Data eksternal diselesaikan terhadap direktori file model.
	return parseONNX(data, limits, filepath.Dir(path))
}

// ParseONNX mengurai ModelProto ONNX dari memori dan memvalidasi graph.
// Tensor dengan data_location EXTERNAL selalu ditolak di sini karena byte
// dalam memori tidak memiliki direktori basis; gunakan
// ParseONNXWithBaseDir bila data eksternal diperlukan.
func ParseONNX(data []byte, limits ONNXLimits) (*ONNXModel, error) {
	return parseONNX(data, limits, "")
}

// ParseONNXWithBaseDir mengurai ModelProto ONNX dari memori dengan
// direktori basis untuk menyelesaikan lokasi tensor eksternal. Direktori
// basis wajib berada di dalam atau sama dengan direktori lokasi setiap
// tensor eksternal; path absolut dan traversal ditolak. Data eksternal
// juga memerlukan limits.AllowExternalData.
func ParseONNXWithBaseDir(data []byte, limits ONNXLimits, baseDir string) (*ONNXModel, error) {
	return parseONNX(data, limits, baseDir)
}

func parseONNX(data []byte, limits ONNXLimits, externalBaseDir string) (*ONNXModel, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	if int64(len(data)) > limits.MaxFileBytes {
		return nil, &ResourceLimitError{
			Limit: "onnx_file_bytes", Actual: int64(len(data)), Allowed: limits.MaxFileBytes,
		}
	}
	model := &ONNXModel{
		Opsets:          make(map[string]int64),
		initializers:    make(map[string]*tensor.Tensor),
		shapes:          make(map[string][]int64),
		types:           make(map[string]dtype.DType),
		limits:          limits,
		externalBaseDir: externalBaseDir,
	}
	reader := newPBReader(data, limits, 0)
	if err := parseModelProto(reader, model); err != nil {
		model.Close()
		return nil, err
	}
	if err := validateONNXModel(model); err != nil {
		model.Close()
		return nil, err
	}
	return model, nil
}

// Validate memeriksa ulang graph setelah konstruksi atau mutasi publik.
func (m *ONNXModel) Validate() error {
	if m == nil {
		return fmt.Errorf("%w: nil ONNX model", errs.ErrInvalidArgument)
	}
	// validateONNXModel MENULIS cache types/shapes; wajib di bawah
	// write lock agar tidak berbalapan dengan Close/pembaca (D1-1).
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return fmt.Errorf("%w: ONNX model is closed", errs.ErrInvalidState)
	}
	return validateONNXModel(m)
}

// limitsSnapshot mengembalikan batas model di bawah read-lock.
func (m *ONNXModel) limitsSnapshot() ONNXLimits {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.limits
}

// Close melepaskan semua initializer yang dimiliki model. Aman
// dipanggil konkuren dengan pembaca publik dan dengan Close lain:
// tepat satu pemenang menutup setiap initializer.
func (m *ONNXModel) Close() error {
	if m == nil {
		return nil
	}
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return nil
	}
	m.closed = true
	values := make([]*tensor.Tensor, 0, len(m.initializers))
	for name, value := range m.initializers {
		values = append(values, value)
		delete(m.initializers, name)
	}
	m.mu.Unlock()
	var closeErr error
	for _, value := range values {
		closeErr = errors.Join(closeErr, value.Close())
	}
	return closeErr
}

// initializerSnapshot mengembalikan salinan dangkal map initializer
// di bawah read-lock untuk dipakai executor tanpa membekukan model.
func (m *ONNXModel) initializerSnapshot() map[string]*tensor.Tensor {
	m.mu.RLock()
	defer m.mu.RUnlock()
	out := make(map[string]*tensor.Tensor, len(m.initializers))
	for name, value := range m.initializers {
		out[name] = value
	}
	return out
}

// Opset mengembalikan versi opset untuk domain.
func (m *ONNXModel) Opset(domain string) (int64, bool) {
	if m == nil {
		return 0, false
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.opsetLocked(domain)
}

// opsetLocked membaca map Opsets tanpa lock; pemanggil wajib
// memegang setidaknya read-lock m.mu (atau model belum terpublikasi).
func (m *ONNXModel) opsetLocked(domain string) (int64, bool) {
	if m.Opsets == nil {
		return 0, false
	}
	version, ok := m.Opsets[domain]
	return version, ok
}

// InputsCopy mengembalikan salinan deskripsi input graph.
func (m *ONNXModel) InputsCopy() []ONNXValueInfo {
	if m == nil {
		return nil
	}
	result := make([]ONNXValueInfo, len(m.Inputs))
	for i, value := range m.Inputs {
		result[i] = value.Clone()
	}
	return result
}

// OutputsCopy mengembalikan salinan deskripsi output graph.
func (m *ONNXModel) OutputsCopy() []ONNXValueInfo {
	if m == nil {
		return nil
	}
	result := make([]ONNXValueInfo, len(m.Outputs))
	for i, value := range m.Outputs {
		result[i] = value.Clone()
	}
	return result
}

// NodesCopy mengembalikan salinan node dalam urutan graph.
func (m *ONNXModel) NodesCopy() []ONNXNode {
	if m == nil {
		return nil
	}
	result := make([]ONNXNode, len(m.Nodes))
	for i, node := range m.Nodes {
		result[i] = node.Clone()
	}
	return result
}

// InitializerNames mengembalikan nama initializer secara terurut.
func (m *ONNXModel) InitializerNames() []string {
	if m == nil {
		return nil
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	names := make([]string, 0, len(m.initializers))
	for name := range m.initializers {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

// Initializer mengembalikan salinan tensor initializer. Sesudah Close
// ia mengembalikan error bersih (ErrInvalidArgument), tidak pernah
// race dengan Close konkuren.
func (m *ONNXModel) Initializer(name string) (*tensor.Tensor, error) {
	if m == nil {
		return nil, fmt.Errorf("%w: nil ONNX initializer store", errs.ErrInvalidArgument)
	}
	m.mu.RLock()
	if m.closed {
		m.mu.RUnlock()
		return nil, fmt.Errorf("%w: ONNX model is closed", errs.ErrInvalidArgument)
	}
	if m.initializers == nil {
		m.mu.RUnlock()
		return nil, fmt.Errorf("%w: nil ONNX initializer store", errs.ErrInvalidArgument)
	}
	value := m.initializers[name]
	m.mu.RUnlock()
	if value == nil {
		return nil, fmt.Errorf("%w: ONNX initializer %q", errs.ErrInvalidArgument, name)
	}
	return value.Copy()
}

// ValueShape mengembalikan bentuk nilai yang diketahui setelah validasi.
func (m *ONNXModel) ValueShape(name string) ([]int64, bool) {
	if m == nil {
		return nil, false
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	shape, ok := m.shapes[name]
	return append([]int64(nil), shape...), ok
}

// ValueDType mengembalikan dtype nilai yang diketahui setelah validasi.
func (m *ONNXModel) ValueDType(name string) (dtype.DType, bool) {
	if m == nil {
		return dtype.Invalid, false
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	value, ok := m.types[name]
	return value, ok
}
