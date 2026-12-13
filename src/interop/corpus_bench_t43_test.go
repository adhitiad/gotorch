package interop

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// Benchmark fase T43.3: pengukuran lokal jalur artefak GoTorch yang
// dipakai record TASK_43_COMPETITIVE_T43.3. Benchmark ini sengaja sempit
// (fixture korpus kecil) dan bukan perbandingan lintas framework; angka
// lintas framework yang tertahan tetap milik record T37.2.

func BenchmarkT43CorpusSafetensorsLoad(b *testing.B) {
	root, err := filepath.Abs("../..")
	if err != nil {
		b.Fatal(err)
	}
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		b.Fatal(err)
	}
	locator := ArtifactLocator{Path: filepath.Join(root, "src", "interop", "testdata", "corpus", "safetensors", "single-f32.safetensors")}
	limits := DefaultArtifactContractLimits()
	ctx := context.Background()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		handle, err := OpenArtifact(ctx, registry, locator, limits)
		if err != nil {
			b.Fatal(err)
		}
		storage, ok := handle.(StorageArtifactHandle)
		if !ok {
			handle.Close()
			b.Fatal("handle bukan storage")
		}
		value, err := storage.ReadTensor(ctx, "a.weight")
		if err != nil {
			handle.Close()
			b.Fatal(err)
		}
		value.Close()
		handle.Close()
	}
}

func BenchmarkT43SafetensorsMarshal(b *testing.B) {
	values := make([]float32, 64*64)
	for i := range values {
		values[i] = float32(i%31) - 15
	}
	value, err := tensor.From(values, 64, 64)
	if err != nil {
		b.Fatal(err)
	}
	defer value.Close()
	entries := []SafetensorsWriteEntry{{Name: "w", Tensor: value}}
	limits := DefaultSafetensorsLimits()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := MarshalSafetensors(entries, nil, limits); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkT43CorpusRawLoad(b *testing.B) {
	root, err := filepath.Abs("../..")
	if err != nil {
		b.Fatal(err)
	}
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		b.Fatal(err)
	}
	locator := ArtifactLocator{
		Path:           filepath.Join(root, "src", "interop", "testdata", "corpus", "raw", "tiny", "manifest.json"),
		FormatOverride: ArtifactFormatRawManifest,
	}
	limits := DefaultArtifactContractLimits()
	ctx := context.Background()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		handle, err := OpenArtifact(ctx, registry, locator, limits)
		if err != nil {
			b.Fatal(err)
		}
		storage, ok := handle.(StorageArtifactHandle)
		if !ok {
			handle.Close()
			b.Fatal("handle bukan storage")
		}
		value, err := storage.ReadTensor(ctx, "a.weight")
		if err != nil {
			handle.Close()
			b.Fatal(err)
		}
		value.Close()
		handle.Close()
	}
}
