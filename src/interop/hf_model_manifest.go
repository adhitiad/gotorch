package interop

import (
	"fmt"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// ModelManifestFor membangun manifest muatan untuk model yang baru
// dibangun dan dimuat. InferenceModes yang diklaim hanya yang benar-benar
// tersedia pada jalur ini: forward langsung pada model. Daftar shard dan
// aset tokenizer disalin terurut.
func ModelManifestFor(plan *HuggingFacePlan, report *ModelLoadReport, revision string, tokenizerAssets, weightShards []string, vocabularyDigest string) ModelLoadManifest {
	if plan == nil || report == nil {
		return ModelLoadManifest{}
	}
	assets := append([]string(nil), tokenizerAssets...)
	sort.Strings(assets)
	shards := append([]string(nil), weightShards...)
	sort.Strings(shards)
	return ModelLoadManifest{
		Architecture:        plan.Architecture.ModelType,
		GoTorchArchitecture: plan.Architecture.GoTorchArch,
		DescriptorID:        report.DescriptorID,
		DescriptorVersion:   report.DescriptorVersion,
		Revision:            revision,
		TokenizerAssets:     assets,
		VocabularyDigest:    vocabularyDigest,
		WeightShards:        shards,
		SourceDType:         plan.DType.String(),
		LoadDType:           report.TargetDType,
		TiedWeights:         report.TiedWeights,
		InferenceModes:      []string{"forward"},
		LoadedKeys:          report.LoadedKeys,
	}
}

// ModelLoadManifest adalah manifest muatan model hasil build: arsitektur,
// revisi, aset tokenizer, shard bobot, dtype sumber dan target, serta mode
// inferensi yang benar-benar didukung jalur ini. Manifest ini berbeda dari
// ModelCompatibilityManifest (governance fixture): yang ini mencatat
// muatan konkret yang baru saja dibangun dan divalidasi.
type ModelLoadManifest struct {
	Architecture        string   `json:"architecture"`
	GoTorchArchitecture string   `json:"gotorch_architecture"`
	DescriptorID        string   `json:"descriptor_id"`
	DescriptorVersion   int      `json:"descriptor_version"`
	Revision            string   `json:"revision,omitempty"`
	TokenizerAssets     []string `json:"tokenizer_assets,omitempty"`
	// VocabularyDigest adalah identitas kosakata tokenizer yang terikat
	// pada muatan ini ("sha256:<hex>", kosong bila tidak dinyatakan).
	VocabularyDigest string   `json:"vocabulary_digest,omitempty"`
	WeightShards     []string `json:"weight_shards,omitempty"`
	SourceDType      string   `json:"source_dtype"`
	LoadDType        string   `json:"load_dtype"`
	TiedWeights      bool     `json:"tied_weights"`
	InferenceModes   []string `json:"inference_modes"`
	LoadedKeys       int      `json:"loaded_keys"`
	// Checksums memetakan nama berkas bundle ke digest "sha256:<hex>".
	// Bila ada, loader memverifikasi isi berkas sebelum memuat bobot.
	Checksums map[string]string `json:"checksums,omitempty"`
	// Adapter mencatat adapter LoRA yang disertakan dalam bundle, bila ada.
	Adapter *AdapterManifestInfo `json:"adapter,omitempty"`
}

// maxBundleManifestEntries membatasi jumlah entri daftar/map manifest bundle
// agar direktori bundle buatan tidak memaksa pekerjaan tak terbatas di loader.
const maxBundleManifestEntries = 4096

// Validate memeriksa kelengkapan dan keunikan mansifest muatan.
func (m ModelLoadManifest) Validate() error {
	if strings.TrimSpace(m.Architecture) == "" || strings.TrimSpace(m.DescriptorID) == "" || m.DescriptorVersion < 1 {
		return fmt.Errorf("%w: manifest needs architecture and descriptor identity", errs.ErrInvalidArgument)
	}
	if strings.TrimSpace(m.LoadDType) == "" {
		return fmt.Errorf("%w: manifest needs load dtype", errs.ErrInvalidArgument)
	}
	if len(m.InferenceModes) == 0 {
		return fmt.Errorf("%w: manifest needs at least one inference mode", errs.ErrInvalidArgument)
	}
	for _, field := range []struct {
		name   string
		values []string
	}{
		{"tokenizer assets", m.TokenizerAssets},
		{"weight shards", m.WeightShards},
		{"inference modes", m.InferenceModes},
	} {
		if len(field.values) > maxBundleManifestEntries {
			return fmt.Errorf("%w: manifest %s count %d exceeds limit %d", errs.ErrInvalidArgument, field.name, len(field.values), maxBundleManifestEntries)
		}
		seen := make(map[string]struct{}, len(field.values))
		for _, v := range field.values {
			if strings.TrimSpace(v) == "" {
				return fmt.Errorf("%w: manifest %s contains an empty entry", errs.ErrInvalidArgument, field.name)
			}
			if _, dup := seen[v]; dup {
				return fmt.Errorf("%w: manifest %s contains duplicate %q", errs.ErrInvalidArgument, field.name, v)
			}
			seen[v] = struct{}{}
			// Aset tokenizer dan shard bobot adalah nama berkas dalam direktori
			// bundle; entri dengan separator path ditolak di manifest.
			if field.name != "inference modes" {
				if err := validateShardFileName(v); err != nil {
					return err
				}
			}
		}
	}
	if m.LoadedKeys < 0 {
		return fmt.Errorf("%w: manifest loaded keys must not be negative", errs.ErrInvalidArgument)
	}
	if m.VocabularyDigest != "" {
		if err := ValidateVocabularyDigest(m.VocabularyDigest); err != nil {
			return err
		}
	}
	if len(m.Checksums) > maxBundleManifestEntries {
		return fmt.Errorf("%w: manifest checksums count %d exceeds limit %d", errs.ErrInvalidArgument, len(m.Checksums), maxBundleManifestEntries)
	}
	for name, sum := range m.Checksums {
		if err := validateShardFileName(name); err != nil {
			return err
		}
		if !strings.HasPrefix(sum, "sha256:") || len(sum) != len("sha256:")+64 {
			return fmt.Errorf("%w: manifest checksum for %q has invalid format", errs.ErrInvalidArgument, name)
		}
	}
	if m.Adapter != nil {
		if strings.TrimSpace(m.Adapter.File) == "" || strings.TrimSpace(m.Adapter.RootName) == "" || m.Adapter.Rank <= 0 {
			return fmt.Errorf("%w: adapter manifest needs file, root name and positive rank", errs.ErrInvalidArgument)
		}
		if err := validateShardFileName(m.Adapter.File); err != nil {
			return err
		}
	}
	return nil
}
