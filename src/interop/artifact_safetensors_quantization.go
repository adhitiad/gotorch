package interop

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// Integrasi encoding kuantisasi T41.2 ke registry artefak kanonik: adapter
// SafeTensors tetap adapter storage; bila direktori pendamping memuat
// config.json dengan quantization_config yang dikenal (GPTQ/AWQ/EXL2),
// metadata kuantisasi T41.1 ditempelkan per-tensor pada tensor Linear
// terkuantisasi di manifest kanonik. Tensor dense (embed, norm, bias)
// tidak diberi kuantisasi. Capabilities adapter tidak berubah:
// artifact-readable dan tensor-readable saja — readable tidak berarti
// assemblable atau executable (assembly adalah T41.4). Checkpoint yang
// mendeklarasikan kuantisasi yang tidak dikenal atau rusak menggagalkan
// inspeksi, bukan diam-diam diperlakukan sebagai dense.

// attachSafetensorsQuantization menempelkan ringkasan ArtifactQuantization
// dari config.json pendamping ke tensor terkuantisasi inspection.
// Jalur sharded internal tidak memuat direktori pada inspection-nya;
// attachment saat ini berlaku untuk locator berkas tunggal.
func (a *SafetensorsArtifactAdapter) attachSafetensorsQuantization(ctx context.Context, inspection *ArtifactInspection, dir string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	configPath := filepath.Join(dir, "config.json")
	info, err := os.Stat(configPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return artifactStatError("stat safetensors sibling config", err)
	}
	if !info.Mode().IsRegular() {
		return fmt.Errorf("%w: safetensors sibling config %q is not a regular file", errs.ErrInvalidArgument, configPath)
	}
	data, err := readHuggingFaceFile(configPath, DefaultHuggingFaceLimits())
	if err != nil {
		return err
	}
	raw, found, err := HuggingFaceQuantizationConfigRaw(data, DefaultHuggingFaceLimits())
	if err != nil {
		return err
	}
	if !found {
		return nil
	}
	parsed, err := ParseHuggingFaceQuantizationConfig(raw, DefaultHuggingFaceLimits())
	if err != nil {
		return fmt.Errorf("safetensors sibling quantization_config: %w", err)
	}
	bridge, suffixes := artifactQuantizationBridge(parsed)
	if bridge == nil {
		return fmt.Errorf("%w: unsupported quantization in sibling config", errs.ErrUnsupportedOperation)
	}
	if err := bridge.Validate(a.contract); err != nil {
		return err
	}
	if inspection.TensorManifest == nil {
		return nil
	}
	attached := 0
	for i := range inspection.TensorManifest.Tensors {
		name := inspection.TensorManifest.Tensors[i].Name
		for _, suffix := range suffixes {
			if strings.HasSuffix(name, suffix) {
				copyValue := *bridge
				inspection.TensorManifest.Tensors[i].Quantization = &copyValue
				attached++
				break
			}
		}
	}
	if attached == 0 {
		return fmt.Errorf("%w: sibling quantization_config declares %s but no quantized linear tensors were found", errs.ErrInvalidArgument, bridge.Encoding)
	}
	return inspection.TensorManifest.Validate(a.contract)
}

func artifactQuantizationBridge(parsed *HuggingFaceQuantizationConfig) (*ArtifactQuantization, []string) {
	switch {
	case parsed.GPTQ != nil:
		return parsed.GPTQ.ArtifactQuantization(), []string{".qweight", ".qzeros", ".scales", ".g_idx"}
	case parsed.AWQ != nil:
		return parsed.AWQ.ArtifactQuantization(), []string{".qweight", ".qzeros", ".scales"}
	case parsed.EXL2 != nil:
		return &ArtifactQuantization{Encoding: "exl2", WeightDType: "int32", ComputeDType: "float32"},
			[]string{".q_weight", ".q_scale", ".q_scale_max", ".q_groups", ".q_invperm"}
	default:
		return nil, nil
	}
}
