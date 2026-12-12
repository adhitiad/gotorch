package interop

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestSafetensorsAdapterAttachesQuantizationFromSiblingConfig membuktikan
// integrasi registry T41.2: config.json pendamping dengan
// quantization_config GPTQ menempelkan ArtifactQuantization pada tensor
// Linear terkuantisasi saja, dan deklarasi yang tidak dikenal
// menggagalkan inspeksi.
func TestSafetensorsAdapterAttachesQuantizationFromSiblingConfig(t *testing.T) {
	dir := t.TempDir()
	qweight := mustTensor(t, []int32{1, 2}, 1, 2)
	defer qweight.Close()
	embed := mustTensor(t, []float32{1, 2}, 2)
	defer embed.Close()
	path := filepath.Join(dir, "model.safetensors")
	if err := WriteSafetensorsFile(path, []SafetensorsWriteEntry{
		{Name: "model.layers.0.self_attn.q_proj.qweight", Tensor: qweight},
		{Name: "model.embed_tokens.weight", Tensor: embed},
	}, nil, DefaultSafetensorsLimits()); err != nil {
		t.Fatalf("WriteSafetensorsFile: %v", err)
	}

	adapter, err := NewDefaultSafetensorsArtifactAdapter()
	if err != nil {
		t.Fatalf("NewDefaultSafetensorsArtifactAdapter: %v", err)
	}
	locator := ArtifactLocator{Path: path}

	// Tanpa config pendamping: tidak ada kuantisasi.
	inspection, err := adapter.Inspect(context.Background(), locator)
	if err != nil {
		t.Fatalf("Inspect without config: %v", err)
	}
	for _, entry := range inspection.TensorManifest.Tensors {
		if entry.Quantization != nil {
			t.Fatalf("tensor %s quantization = %+v without sibling config, want nil", entry.Name, *entry.Quantization)
		}
	}

	// Config GPTQ terpin: qweight terkuantisasi GPTQ, embed tetap dense.
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"quantization_config":`+pinnedGPTQQuantConfig+`}`), 0o644); err != nil {
		t.Fatalf("write config: %v", err)
	}
	inspection, err = adapter.Inspect(context.Background(), locator)
	if err != nil {
		t.Fatalf("Inspect with GPTQ config: %v", err)
	}
	found := false
	for _, entry := range inspection.TensorManifest.Tensors {
		if entry.Name == "model.layers.0.self_attn.q_proj.qweight" {
			found = true
			if entry.Quantization == nil || entry.Quantization.Encoding != "gptq" || entry.Quantization.Bits != 4 || entry.Quantization.GroupSize != 128 {
				t.Fatalf("qweight quantization = %+v, want gptq/4/128", entry.Quantization)
			}
		}
		if entry.Name == "model.embed_tokens.weight" && entry.Quantization != nil {
			t.Fatalf("embed tensor must stay dense, got quantization %+v", *entry.Quantization)
		}
	}
	if !found {
		t.Fatalf("qweight tensor missing from inspection")
	}
	if inspection.Capabilities.ArtifactReadable != true || inspection.Capabilities.TensorReadable != true {
		t.Fatalf("capabilities = %+v, want artifact+tensor readable", inspection.Capabilities)
	}

	// Open honours the same attachment and ReadTensor returns the packed tensor.
	handle, err := adapter.Open(context.Background(), locator)
	if err != nil {
		t.Fatalf("Open with GPTQ config: %v", err)
	}
	defer handle.Close()
	storageHandle, ok := handle.(StorageArtifactHandle)
	if !ok {
		t.Fatalf("handle %T is not a StorageArtifactHandle", handle)
	}
	values, err := storageHandle.ReadTensor(context.Background(), "model.layers.0.self_attn.q_proj.qweight")
	if err != nil {
		t.Fatalf("ReadTensor qweight: %v", err)
	}
	readBack, err := tensor.Read[int32](values)
	if err != nil {
		t.Fatalf("tensor.Read qweight: %v", err)
	}
	if len(readBack) != 2 || readBack[0] != 1 || readBack[1] != 2 {
		t.Fatalf("qweight readback = %v, want [1 2]", readBack)
	}
	if err := values.Close(); err != nil {
		t.Fatalf("close read tensor: %v", err)
	}

	// Deklarasi kuantisasi tidak dikenal menggagalkan inspeksi.
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"quantization_config":{"quant_method":"gguf"}}`), 0o644); err != nil {
		t.Fatalf("write bad config: %v", err)
	}
	if _, err := adapter.Inspect(context.Background(), locator); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("Inspect unsupported quantization error = %v, want ErrUnsupportedOperation", err)
	}
}
