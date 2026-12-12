package interop

import "fmt"

// NewDefaultArtifactAdapterRegistry membuat registry instance baru
// dengan adapter kontrak built-in saat ini: SafeTensors, GGUF, native,
// dan ONNX. Setiap adapter adalah wrapper tipis di atas parser yang
// sudah ada; registrasi di sini tidak mengubah parser, loader, atau
// executor jalur langsung mana pun.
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
	return registry, nil
}
