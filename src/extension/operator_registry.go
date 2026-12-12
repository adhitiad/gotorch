package extension

import (
	"fmt"
	"sort"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/errs"
)

type registryState uint8

const (
	stateConfiguring registryState = iota
	stateStarting
	stateStarted
	stateClosing
	stateClosed
)

type registeredOperator struct {
	extension  string
	operator   Operator
	descriptor OperatorDescriptor
	seq        int
}

// OperatorRegistry menyimpan operator kustom tervalidasi, binding kernel, dan
// state lifecycle. Registrasi harus selesai sebelum Init; eksekusi tetap
// melalui compute.Registry agar seleksi backend tidak terduplikasi.
type OperatorRegistry struct {
	mu          sync.RWMutex
	operators   map[string]registeredOperator
	kernels     map[string]map[string]struct{}
	compute     *compute.Registry
	initialized []string
	nextSeq     int
	state       registryState
	closeErr    error
}

// NewOperatorRegistry membuat registry kosong dengan compute registry privat.
func NewOperatorRegistry() *OperatorRegistry {
	return &OperatorRegistry{
		operators: make(map[string]registeredOperator),
		kernels:   make(map[string]map[string]struct{}),
		compute:   compute.NewRegistry(),
	}
}

// RegisterOperator memvalidasi descriptor extension dan operator, menjalankan
// hook inferensi pada semua contoh konformance, lalu menyimpan salinan. Tidak
// ada state yang tersimpan bila satu pemeriksaan gagal.
func (r *OperatorRegistry) RegisterOperator(ext Extension, op Operator) error {
	if r == nil {
		return fmt.Errorf("%w: nil operator registry", errs.ErrInvalidArgument)
	}
	if ext == nil || op == nil {
		return fmt.Errorf("%w: extension and operator are required", errs.ErrInvalidArgument)
	}
	extensionDescriptor, err := safeExtensionDescriptor(ext)
	if err != nil {
		return err
	}
	if err := extensionDescriptor.Validate(); err != nil {
		return err
	}
	if !declaresCapability(extensionDescriptor, CapabilityOperator) {
		return fmt.Errorf("%w: extension %q does not declare %q", ErrCapabilityNotDeclared, extensionDescriptor.Name, CapabilityOperator)
	}
	descriptor, err := safeOperatorDescriptor(op)
	if err != nil {
		return err
	}
	if err := descriptor.Validate(); err != nil {
		return err
	}
	namespace, _, _ := strings.Cut(descriptor.Name, ".")
	if namespace != extensionDescriptor.Name {
		return fmtInvalidArgument("operator %q must be namespaced under extension %q", descriptor.Name, extensionDescriptor.Name)
	}
	if err := runOperatorExamples(descriptor, op); err != nil {
		return err
	}
	return r.storeOperator(extensionDescriptor.Name, op, descriptor)
}

// safeExtensionDescriptor memanggil ext.Descriptor() dengan recover:
// descriptor extension yang panic harus menjadi error registrasi,
// bukan crash proses — sama seperti safeOperatorDescriptor.
func safeExtensionDescriptor(ext Extension) (descriptor Descriptor, err error) {
	defer func() {
		if recovered := recover(); recovered != nil {
			descriptor = Descriptor{}
			err = fmt.Errorf("%w: extension descriptor panicked: %v", ErrOperatorConformance, recovered)
		}
	}()
	return ext.Descriptor().Clone(), nil
}

func safeOperatorDescriptor(op Operator) (descriptor OperatorDescriptor, err error) {
	defer func() {
		if recovered := recover(); recovered != nil {
			descriptor = OperatorDescriptor{}
			err = fmt.Errorf("%w: descriptor panicked: %v", ErrOperatorConformance, recovered)
		}
	}()
	descriptor = op.OperatorDescriptor().Clone()
	if descriptor.Name == "" {
		return descriptor, fmtInvalidArgument("operator descriptor name is required")
	}
	return descriptor, nil
}

func (r *OperatorRegistry) storeOperator(extensionName string, op Operator, descriptor OperatorDescriptor) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.state != stateConfiguring {
		return fmt.Errorf("%w: operator registry is not accepting registrations", errs.ErrInvalidState)
	}
	if _, exists := r.operators[descriptor.Name]; exists {
		return fmtInvalidArgument("duplicate extension operator %q", descriptor.Name)
	}
	if len(r.operators) >= MaxOperators {
		return fmtInvalidArgument("operator limit %d exceeded", MaxOperators)
	}
	r.operators[descriptor.Name] = registeredOperator{
		extension:  extensionName,
		operator:   op,
		descriptor: descriptor,
		seq:        r.nextSeq,
	}
	r.kernels[descriptor.Name] = make(map[string]struct{})
	r.nextSeq++
	return nil
}

// InferOperator menjalankan hook inferensi dtype/shape untuk input konkret.
// Hook dipanggil tanpa lock registry; output divalidasi sebelum dikembalikan.
func (r *OperatorRegistry) InferOperator(name string, inputs []TensorType) ([]TensorType, error) {
	if r == nil {
		return nil, fmt.Errorf("%w: nil operator registry", errs.ErrInvalidArgument)
	}
	r.mu.RLock()
	if r.state == stateClosed || r.state == stateClosing || r.state == stateStarting {
		r.mu.RUnlock()
		return nil, fmt.Errorf("%w: operator registry is closed", errs.ErrInvalidState)
	}
	registered, ok := r.operators[name]
	r.mu.RUnlock()
	if !ok {
		return nil, fmt.Errorf("%w: unknown extension operator %q", errs.ErrUnsupportedOperation, name)
	}
	if len(inputs) != registered.descriptor.Inputs {
		return nil, fmtInvalidArgument("operator %q takes %d inputs, got %d", name, registered.descriptor.Inputs, len(inputs))
	}
	for i, input := range inputs {
		if err := input.Validate(); err != nil {
			return nil, fmt.Errorf("input %d: %w", i, err)
		}
		if !registered.descriptor.supportsDType(input.DType) {
			return nil, fmt.Errorf("%w: input %d uses undeclared dtype %s", errs.ErrUnsupportedDType, i, input.DType)
		}
	}
	outputs, err := callOperatorInfer(registered.operator, name, inputs)
	if err != nil {
		return nil, err
	}
	if err := validateOperatorOutputs(registered.descriptor, outputs); err != nil {
		return nil, fmt.Errorf("%w: %w", ErrOperatorInference, err)
	}
	return cloneTensorTypes(outputs), nil
}

// RegisterKernel mendaftarkan backend kernel untuk operator yang sudah ada.
// Jenis backend harus dideklarasikan descriptor dan identitas harus konsisten.
func (r *OperatorRegistry) RegisterKernel(operatorName string, identity compute.KernelIdentity, backend compute.Backend) error {
	if r == nil {
		return fmt.Errorf("%w: nil operator registry", errs.ErrInvalidArgument)
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.state != stateConfiguring {
		return fmt.Errorf("%w: operator registry is not accepting kernel registrations", errs.ErrInvalidState)
	}
	registered, ok := r.operators[operatorName]
	if !ok {
		return fmt.Errorf("%w: unknown extension operator %q", errs.ErrUnsupportedOperation, operatorName)
	}
	if !registered.descriptor.supportsBackend(identity.Backend) {
		return fmt.Errorf("%w: operator %q does not declare backend kind %d", errs.ErrUnsupportedBackend, operatorName, identity.Backend)
	}
	bound := r.kernels[operatorName]
	if _, exists := bound[identity.Name]; exists {
		return fmtInvalidArgument("operator %q already has kernel %q", operatorName, identity.Name)
	}
	if len(bound) >= MaxKernelsPerOperator {
		return fmtInvalidArgument("operator %q kernel limit %d exceeded", operatorName, MaxKernelsPerOperator)
	}
	if err := r.compute.RegisterKernel(identity, backend); err != nil {
		return err
	}
	bound[identity.Name] = struct{}{}
	return nil
}

// Kernels mengembalikan identitas kernel yang terikat ke operator dalam urutan
// seleksi compute registry.
func (r *OperatorRegistry) Kernels(operatorName string) []compute.KernelIdentity {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	if r.state == stateClosed {
		r.mu.RUnlock()
		return nil
	}
	if _, ok := r.operators[operatorName]; !ok {
		r.mu.RUnlock()
		return nil
	}
	bound := make(map[string]struct{}, len(r.kernels[operatorName]))
	for name := range r.kernels[operatorName] {
		bound[name] = struct{}{}
	}
	r.mu.RUnlock()
	if len(bound) == 0 {
		return nil
	}
	all := r.compute.Kernels()
	result := make([]compute.KernelIdentity, 0, len(bound))
	for _, identity := range all {
		if _, ok := bound[identity.Name]; ok {
			result = append(result, identity)
		}
	}
	return result
}

// Explain mengembalikan keputusan dispatch konkret dari compute registry privat.
func (r *OperatorRegistry) Explain(operatorName string, spec compute.KernelSpec, call compute.Invocation) (compute.DispatchDecision, error) {
	decision := compute.DispatchDecision{Operation: spec.Operation, DType: spec.DType, Layout: spec.Layout}
	if r == nil {
		return decision, fmt.Errorf("%w: nil operator registry", errs.ErrInvalidArgument)
	}
	r.mu.RLock()
	if r.state == stateClosed || r.state == stateClosing {
		r.mu.RUnlock()
		return decision, fmt.Errorf("%w: operator registry is closed", errs.ErrInvalidState)
	}
	if _, ok := r.operators[operatorName]; !ok {
		r.mu.RUnlock()
		return decision, fmt.Errorf("%w: unknown extension operator %q", errs.ErrUnsupportedOperation, operatorName)
	}
	r.mu.RUnlock()
	if spec.Operation != operatorName {
		return decision, fmtInvalidArgument("kernel spec operation %q does not match operator %q", spec.Operation, operatorName)
	}
	return r.compute.Explain(spec, call)
}

// OperatorDescriptors mengembalikan salinan descriptor terurut berdasarkan nama.
func (r *OperatorRegistry) OperatorDescriptors() []OperatorDescriptor {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	names := make([]string, 0, len(r.operators))
	for name := range r.operators {
		names = append(names, name)
	}
	sort.Strings(names)
	result := make([]OperatorDescriptor, 0, len(names))
	for _, name := range names {
		result = append(result, r.operators[name].descriptor.Clone())
	}
	return result
}

func declaresCapability(descriptor Descriptor, capability Capability) bool {
	for _, declared := range descriptor.Capabilities {
		if declared == capability {
			return true
		}
	}
	return false
}
