package extension

import "testing"

// Bug hunt: Descriptor() yang panic harus menjadi error registrasi,
// bukan crash proses — di kedua jalur registry.
func TestBughuntRegistryPanickingDescriptorReturnsError(t *testing.T) {
	if err := NewRegistry().Register(panicExtension{}); err == nil {
		t.Fatal("Register with panicking Descriptor must return error")
	}
	reg := NewOperatorRegistry()
	if err := reg.RegisterOperator(panicExtension{}, panicExtensionValue{}); err == nil {
		t.Fatal("RegisterOperator with panicking Descriptor must return error")
	}
}

type panicExtensionValue struct{}

func (panicExtensionValue) OperatorDescriptor() OperatorDescriptor { return OperatorDescriptor{} }
func (panicExtensionValue) Infer([]TensorType) ([]TensorType, error) {
	return nil, nil
}
