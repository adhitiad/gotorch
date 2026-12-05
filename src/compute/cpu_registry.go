package compute

// NewDefaultCPURegistry registers explicitly configured OpenBLAS and available
// architecture-specific SIMD backends before the mandatory scalar reference
// backend, with explicit precedence (OpenBLAS 10, SIMD 20, Reference 30).
// The reference backend remains the portable fallback for every unsupported
// kernel. Direct registry dispatch therefore prefers optimized backends when
// they support the concrete invocation; compiled execution may instead honor
// a plan selector preference via ExecuteWithBackendPreference.
func NewDefaultCPURegistry() (*Registry, error) {
	registry := NewRegistry()
	blas, err := NewOpenBLASCPUBackend(DefaultOpenBLASConfig())
	if err != nil {
		return nil, err
	}
	if blas != nil {
		identity := KernelIdentity{Name: blas.Name(), Version: 1, Backend: blas.Kind(), Precedence: KernelPrecedenceOpenBLAS}
		if err := registry.RegisterKernel(identity, blas); err != nil {
			return nil, err
		}
	}
	if backend := NewSIMDCPUBackend(); backend != nil {
		identity := KernelIdentity{Name: backend.Name(), Version: 1, Backend: backend.Kind(), Precedence: KernelPrecedenceSIMD}
		if err := registry.RegisterKernel(identity, backend); err != nil {
			return nil, err
		}
	}
	reference := NewReferenceCPUBackend()
	identity := KernelIdentity{Name: reference.Name(), Version: 1, Backend: reference.Kind(), Precedence: KernelPrecedenceReference}
	if err := registry.RegisterKernel(identity, reference); err != nil {
		return nil, err
	}
	return registry, nil
}
