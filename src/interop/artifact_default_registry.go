package interop

import "fmt"

// NewDefaultArtifactAdapterRegistry membuat registry instance baru
// dengan adapter kontrak built-in saat ini: SafeTensors, GGUF, native,
// ONNX, NPY, NPZ, dan manifest tensor raw (TASK_39). Setiap adapter
// adalah wrapper tipis di atas parser yang sudah ada atau parser
// subset terdokumentasi; registrasi di sini tidak mengubah parser,
// loader, atau executor jalur langsung mana pun.
func NewDefaultArtifactAdapterRegistry() (*ArtifactAdapterRegistry, error) {
	registry := NewArtifactAdapterRegistry()
	safetensors, err := NewDefaultSafetensorsArtifactAdapter()
	if err != nil {
		return nil, err
	}
	if err := registry.Register(safetensors); err != nil {
		return nil, fmt.Errorf("register safetensors artifact adapter: %w", err)
	}
	gguf, err := NewDefaultGGUFArtifactAdapter()
	if err != nil {
		return nil, err
	}
	if err := registry.Register(gguf); err != nil {
		return nil, fmt.Errorf("register gguf artifact adapter: %w", err)
	}
	nativeAdapter, err := NewDefaultNativeArtifactAdapter()
	if err != nil {
		return nil, err
	}
	if err := registry.Register(nativeAdapter); err != nil {
		return nil, fmt.Errorf("register native artifact adapter: %w", err)
	}
	onnxAdapter, err := NewDefaultONNXArtifactAdapter()
	if err != nil {
		return nil, err
	}
	if err := registry.Register(onnxAdapter); err != nil {
		return nil, fmt.Errorf("register onnx artifact adapter: %w", err)
	}
	npyAdapter, err := NewDefaultNPYArtifactAdapter()
	if err != nil {
		return nil, err
	}
	if err := registry.Register(npyAdapter); err != nil {
		return nil, fmt.Errorf("register npy artifact adapter: %w", err)
	}
	npzAdapter, err := NewDefaultNPZArtifactAdapter()
	if err != nil {
		return nil, err
	}
	if err := registry.Register(npzAdapter); err != nil {
		return nil, fmt.Errorf("register npz artifact adapter: %w", err)
	}
	rawAdapter, err := NewDefaultRawTensorArtifactAdapter()
	if err != nil {
		return nil, err
	}
	if err := registry.Register(rawAdapter); err != nil {
		return nil, fmt.Errorf("register raw-manifest artifact adapter: %w", err)
	}
	return registry, nil
}
