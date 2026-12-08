package extension

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/shape"
)

const (
	// MaxOperatorNameBytes membatasi panjang nama operator kustom.
	MaxOperatorNameBytes = 96
	// MaxOperatorInputs membatasi jumlah input satu operator kustom.
	MaxOperatorInputs = 8
	// MaxOperatorOutputs membatasi jumlah output satu operator kustom.
	MaxOperatorOutputs = 8
	// MaxOperatorDTypes membatasi jumlah dtype yang dideklarasikan.
	MaxOperatorDTypes = 8
	// MaxOperatorBackends membatasi jumlah jenis backend yang dideklarasikan.
	MaxOperatorBackends = 4
	// MaxOperatorExamples membatasi contoh konformance per operator.
	MaxOperatorExamples = 8
	// MaxOperatorRank membatasi rank tensor pada kontrak operator kustom.
	MaxOperatorRank = 8
	// MaxOperators membatasi jumlah operator kustom terdaftar.
	MaxOperators = 128
	// MaxKernelsPerOperator membatasi jumlah kernel per operator kustom.
	MaxKernelsPerOperator = 16
)

var (
	// ErrOperatorInference menandakan hook inferensi operator gagal.
	ErrOperatorInference = errors.New("gotorch: extension operator inference failed")
	// ErrOperatorConformance menandakan operator kustom tidak lolos pemeriksaan registrasi.
	ErrOperatorConformance = errors.New("gotorch: extension operator conformance failed")
	// ErrExtensionLifecycle menandakan hook lifecycle operator gagal.
	ErrExtensionLifecycle = errors.New("gotorch: extension lifecycle failed")
)

// TensorType adalah tipe tensor deklaratif: dtype dan dimensi. Nilai ini tidak
// memuat payload, offset, atau storage.
type TensorType struct {
	DType dtype.DType `json:"dtype"`
	Dims  []int64     `json:"dims"`
}

// Validate memeriksa dtype, rank, dimensi non-negatif, dan overflow elemen.
func (t TensorType) Validate() error {
	if !t.DType.Valid() {
		return fmt.Errorf("%w: tensor dtype %d is invalid", errs.ErrUnsupportedDType, t.DType)
	}
	if len(t.Dims) > MaxOperatorRank {
		return fmt.Errorf("%w: tensor rank %d exceeds %d", errs.ErrInvalidShape, len(t.Dims), MaxOperatorRank)
	}
	if _, err := shape.New(t.Dims...); err != nil {
		return fmt.Errorf("%w: %v", errs.ErrInvalidShape, err)
	}
	return nil
}

// Equal melaporkan dtype dan dimensi yang identik.
func (t TensorType) Equal(other TensorType) bool {
	if t.DType != other.DType || len(t.Dims) != len(other.Dims) {
		return false
	}
	for i := range t.Dims {
		if t.Dims[i] != other.Dims[i] {
			return false
		}
	}
	return true
}

func (t TensorType) clone() TensorType {
	t.Dims = append([]int64(nil), t.Dims...)
	return t
}

// OperatorExample adalah pasangan input/output yang dipakai saat registrasi
// untuk memverifikasi hook inferensi dtype/shape.
type OperatorExample struct {
	Name    string       `json:"name"`
	Inputs  []TensorType `json:"inputs"`
	Outputs []TensorType `json:"outputs"`
}

// OperatorDescriptor mendeklarasikan satu operator kustom. Nama harus
// dinamespacekan dengan nama extension, misalnya "demo.scale".
type OperatorDescriptor struct {
	Name        string                `json:"name"`
	Version     string                `json:"version"`
	Description string                `json:"description"`
	Inputs      int                   `json:"inputs"`
	Outputs     int                   `json:"outputs"`
	DTypes      []dtype.DType         `json:"dtypes"`
	Backends    []compute.BackendKind `json:"backends"`
	Examples    []OperatorExample     `json:"examples"`
}

// Clone mengembalikan salinan bebas alias.
func (d OperatorDescriptor) Clone() OperatorDescriptor {
	d.DTypes = append([]dtype.DType(nil), d.DTypes...)
	d.Backends = append([]compute.BackendKind(nil), d.Backends...)
	examples := make([]OperatorExample, len(d.Examples))
	for i, example := range d.Examples {
		examples[i] = OperatorExample{
			Name:    example.Name,
			Inputs:  cloneTensorTypes(example.Inputs),
			Outputs: cloneTensorTypes(example.Outputs),
		}
	}
	d.Examples = examples
	return d
}

// Validate memeriksa seluruh deklarasi operator sebelum registrasi.
func (d OperatorDescriptor) Validate() error {
	if err := validateOperatorName(d.Name); err != nil {
		return err
	}
	if _, err := ParseVersion(d.Version); err != nil {
		return err
	}
	if d.Description == "" || len(d.Description) > MaxDescriptionBytes {
		return fmtInvalidArgument("operator description must be between 1 and %d bytes", MaxDescriptionBytes)
	}
	if d.Inputs < 1 || d.Inputs > MaxOperatorInputs {
		return fmtInvalidArgument("operator input count must be between 1 and %d", MaxOperatorInputs)
	}
	if d.Outputs < 1 || d.Outputs > MaxOperatorOutputs {
		return fmtInvalidArgument("operator output count must be between 1 and %d", MaxOperatorOutputs)
	}
	if err := d.validateDTypeSet(); err != nil {
		return err
	}
	if err := d.validateBackendSet(); err != nil {
		return err
	}
	return d.validateExamples()
}

func (d OperatorDescriptor) validateDTypeSet() error {
	if len(d.DTypes) == 0 || len(d.DTypes) > MaxOperatorDTypes {
		return fmtInvalidArgument("operator dtype count must be between 1 and %d", MaxOperatorDTypes)
	}
	seen := make(map[dtype.DType]struct{}, len(d.DTypes))
	for _, value := range d.DTypes {
		if !value.Valid() {
			return fmt.Errorf("%w: operator %q declares invalid dtype", errs.ErrUnsupportedDType, d.Name)
		}
		if _, ok := seen[value]; ok {
			return fmtInvalidArgument("operator %q repeats dtype %s", d.Name, value)
		}
		seen[value] = struct{}{}
	}
	return nil
}

func (d OperatorDescriptor) validateBackendSet() error {
	if len(d.Backends) == 0 || len(d.Backends) > MaxOperatorBackends {
		return fmtInvalidArgument("operator backend count must be between 1 and %d", MaxOperatorBackends)
	}
	seen := make(map[compute.BackendKind]struct{}, len(d.Backends))
	for _, kind := range d.Backends {
		if !kind.Valid() {
			return fmt.Errorf("%w: operator %q declares invalid backend kind %d", errs.ErrUnsupportedBackend, d.Name, kind)
		}
		if _, ok := seen[kind]; ok {
			return fmtInvalidArgument("operator %q repeats backend kind %d", d.Name, kind)
		}
		seen[kind] = struct{}{}
	}
	if _, ok := seen[compute.BackendReference]; !ok {
		return fmtInvalidArgument("operator %q must declare the reference backend", d.Name)
	}
	return nil
}

func (d OperatorDescriptor) validateExamples() error {
	if len(d.Examples) == 0 || len(d.Examples) > MaxOperatorExamples {
		return fmtInvalidArgument("operator example count must be between 1 and %d", MaxOperatorExamples)
	}
	seen := make(map[string]struct{}, len(d.Examples))
	for i, example := range d.Examples {
		if err := validateExampleName(example.Name); err != nil {
			return fmt.Errorf("example %d: %w", i, err)
		}
		if _, ok := seen[example.Name]; ok {
			return fmtInvalidArgument("operator %q repeats example %q", d.Name, example.Name)
		}
		seen[example.Name] = struct{}{}
		if len(example.Inputs) != d.Inputs {
			return fmtInvalidArgument("example %q has %d inputs, want %d", example.Name, len(example.Inputs), d.Inputs)
		}
		if len(example.Outputs) != d.Outputs {
			return fmtInvalidArgument("example %q has %d outputs, want %d", example.Name, len(example.Outputs), d.Outputs)
		}
		if err := d.validateExampleTensors(example, "input", example.Inputs); err != nil {
			return err
		}
		if err := d.validateExampleTensors(example, "output", example.Outputs); err != nil {
			return err
		}
	}
	return nil
}

func (d OperatorDescriptor) validateExampleTensors(example OperatorExample, role string, tensors []TensorType) error {
	for i, tensor := range tensors {
		if err := tensor.Validate(); err != nil {
			return fmt.Errorf("example %q %s %d: %w", example.Name, role, i, err)
		}
		if !d.supportsDType(tensor.DType) {
			return fmt.Errorf("%w: example %q %s %d uses undeclared dtype %s", errs.ErrUnsupportedDType, example.Name, role, i, tensor.DType)
		}
	}
	return nil
}

func (d OperatorDescriptor) supportsDType(value dtype.DType) bool {
	for _, declared := range d.DTypes {
		if declared == value {
			return true
		}
	}
	return false
}

func (d OperatorDescriptor) supportsBackend(kind compute.BackendKind) bool {
	for _, declared := range d.Backends {
		if declared == kind {
			return true
		}
	}
	return false
}

// Operator adalah operator kustom yang disediakan extension. Infer harus murni:
// tanpa I/O, tanpa mutasi state global, dan tanpa alokasi payload tensor.
type Operator interface {
	OperatorDescriptor() OperatorDescriptor
	Infer(inputs []TensorType) ([]TensorType, error)
}

// OperatorLifecycle adalah hook lifecycle opsional untuk operator kustom.
// Init dipanggil berurutan saat registrasi selesai; Close dipanggil terbalik.
type OperatorLifecycle interface {
	Init(context.Context) error
	Close(context.Context) error
}

// OperatorProvider adalah extension yang menyediakan operator kustom. Ini
// dipakai oleh RunConformance; registrasi tetap eksplisit per operator.
type OperatorProvider interface {
	Operators() []Operator
}

func validateOperatorName(name string) error {
	if name == "" || len(name) > MaxOperatorNameBytes {
		return fmtInvalidArgument("operator name must be between 1 and %d bytes", MaxOperatorNameBytes)
	}
	namespace, local, ok := strings.Cut(name, ".")
	if !ok || strings.Contains(local, ".") {
		return fmtInvalidArgument("operator name %q must be namespace.operator", name)
	}
	if err := validateName(namespace); err != nil {
		return fmtInvalidArgument("operator namespace %q is invalid", namespace)
	}
	if local == "" || len(local) > MaxNameBytes {
		return fmtInvalidArgument("operator local name must be between 1 and %d bytes", MaxNameBytes)
	}
	if local[0] < 'a' || local[0] > 'z' {
		return fmtInvalidArgument("operator local name %q must start with a letter", local)
	}
	for i := 0; i < len(local); i++ {
		c := local[i]
		letter := c >= 'a' && c <= 'z'
		digit := c >= '0' && c <= '9'
		if !letter && !digit && c != '-' && c != '_' {
			return fmtInvalidArgument("operator local name %q contains an invalid character", local)
		}
	}
	return nil
}

func validateExampleName(name string) error {
	if name == "" || len(name) > MaxNameBytes {
		return fmtInvalidArgument("example name must be between 1 and %d bytes", MaxNameBytes)
	}
	for i := 0; i < len(name); i++ {
		c := name[i]
		letter := c >= 'a' && c <= 'z'
		digit := c >= '0' && c <= '9'
		if !letter && !digit && c != '-' && c != '_' && c != '.' {
			return fmtInvalidArgument("example name %q contains an invalid character", name)
		}
	}
	return nil
}

func cloneTensorTypes(tensors []TensorType) []TensorType {
	out := make([]TensorType, len(tensors))
	for i, tensor := range tensors {
		out[i] = tensor.clone()
	}
	return out
}

func equalTensorTypes(left, right []TensorType) bool {
	if len(left) != len(right) {
		return false
	}
	for i := range left {
		if !left[i].Equal(right[i]) {
			return false
		}
	}
	return true
}

// callOperatorInfer mengisolasi panic extension agar registrasi gagal dengan
// error, bukan menjatuhkan proses.
func callOperatorInfer(op Operator, name string, inputs []TensorType) (outputs []TensorType, err error) {
	defer func() {
		if recovered := recover(); recovered != nil {
			outputs = nil
			err = fmt.Errorf("%w: operator %q panicked: %v", ErrOperatorInference, name, recovered)
		}
	}()
	outputs, err = op.Infer(cloneTensorTypes(inputs))
	if err != nil {
		return nil, fmt.Errorf("%w: operator %q: %w", ErrOperatorInference, name, err)
	}
	return outputs, nil
}

func validateOperatorOutputs(descriptor OperatorDescriptor, outputs []TensorType) error {
	if len(outputs) != descriptor.Outputs {
		return fmtInvalidArgument("operator %q produced %d outputs, want %d", descriptor.Name, len(outputs), descriptor.Outputs)
	}
	for i, output := range outputs {
		if err := output.Validate(); err != nil {
			return fmt.Errorf("output %d: %w", i, err)
		}
		if !descriptor.supportsDType(output.DType) {
			return fmt.Errorf("%w: output %d uses undeclared dtype %s", errs.ErrUnsupportedDType, i, output.DType)
		}
	}
	return nil
}

func runOperatorExamples(descriptor OperatorDescriptor, op Operator) error {
	for _, example := range descriptor.Examples {
		outputs, err := callOperatorInfer(op, descriptor.Name, example.Inputs)
		if err != nil {
			return fmt.Errorf("%w: example %q: %w", ErrOperatorConformance, example.Name, err)
		}
		if err := validateOperatorOutputs(descriptor, outputs); err != nil {
			return fmt.Errorf("%w: example %q: %w", ErrOperatorConformance, example.Name, err)
		}
		if !equalTensorTypes(outputs, example.Outputs) {
			return fmt.Errorf("%w: example %q inference %v does not match declared %v", ErrOperatorConformance, example.Name, outputs, example.Outputs)
		}
	}
	return nil
}
