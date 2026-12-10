package interop

import (
	"fmt"
	"net/url"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// ArtifactArchitectureRef menunjuk arsitektur model tanpa asumsi
// framework: model_type dan kelas produser adalah kosakata produser,
// descriptor_id adalah identitas arsitektur runtime bila dinyatakan.
type ArtifactArchitectureRef struct {
	ModelType    string `json:"model_type"`
	Class        string `json:"class,omitempty"`
	DescriptorID string `json:"descriptor_id,omitempty"`
}

// Validate memeriksa referensi arsitektur.
func (a ArtifactArchitectureRef) Validate(limits ArtifactContractLimits) error {
	if err := validateArtifactToken(a.ModelType, limits.MaxStringBytes, "artifact architecture model_type"); err != nil {
		return err
	}
	if a.Class != "" {
		if err := validateArtifactIdentifier(a.Class, limits.MaxStringBytes, "artifact architecture class"); err != nil {
			return err
		}
	}
	if a.DescriptorID != "" {
		if err := validateArtifactIdentifier(a.DescriptorID, limits.MaxStringBytes, "artifact architecture descriptor_id"); err != nil {
			return err
		}
	}
	return nil
}

// ArtifactTokenizerRef menunjuk aset tokenizer dan identitas kosakatanya.
// Format adalah kosakata produser (mis. "huggingface", "gguf-metadata");
// rinciannya tidak diasumsikan oleh kontrak inti.
type ArtifactTokenizerRef struct {
	Format           string   `json:"format"`
	Files            []string `json:"files,omitempty"`
	VocabularySize   int64    `json:"vocabulary_size,omitempty"`
	VocabularyDigest string   `json:"vocabulary_digest,omitempty"`
}

// Validate memeriksa referensi tokenizer.
func (t ArtifactTokenizerRef) Validate(limits ArtifactContractLimits) error {
	if err := validateArtifactToken(t.Format, limits.MaxStringBytes, "artifact tokenizer format"); err != nil {
		return err
	}
	for _, name := range t.Files {
		if err := validateArtifactContractString(name, limits.MaxStringBytes, "artifact tokenizer file", false); err != nil {
			return err
		}
		if err := validateShardFileName(name); err != nil {
			return err
		}
	}
	if !strictlyAscendingArtifactStrings(t.Files) {
		return fmt.Errorf("%w: artifact tokenizer files must be sorted and unique", errs.ErrInvalidArgument)
	}
	if t.VocabularySize < 0 {
		return fmt.Errorf("%w: artifact tokenizer vocabulary size must not be negative", errs.ErrInvalidArgument)
	}
	return validateArtifactDigestField(t.VocabularyDigest, "artifact tokenizer vocabulary digest")
}

// ArtifactQuantization mendeskripsikan encoding kuantisasi yang
// bersarang di dalam kontainer storage/graph. Encoding adalah kosakata
// produser (mis. "ggml-q4_0", "gptq", "awq", "exl2"); kontrak ini hanya
// mencatatnya dan tidak mengklaim dapat mengeksekusinya.
type ArtifactQuantization struct {
	Encoding     string `json:"encoding"`
	Bits         int    `json:"bits,omitempty"`
	GroupSize    int64  `json:"group_size,omitempty"`
	WeightDType  string `json:"weight_dtype,omitempty"`
	ComputeDType string `json:"compute_dtype,omitempty"`
}

// Validate memeriksa deklarasi kuantisasi.
func (q ArtifactQuantization) Validate(limits ArtifactContractLimits) error {
	if err := validateArtifactToken(q.Encoding, limits.MaxStringBytes, "artifact quantization encoding"); err != nil {
		return err
	}
	if q.Encoding == "none" {
		return fmt.Errorf("%w: artifact quantization encoding \"none\" must be represented by omitting quantization", errs.ErrInvalidArgument)
	}
	if q.Bits < 0 || q.Bits > 16 {
		return fmt.Errorf("%w: artifact quantization bits %d is out of range", errs.ErrInvalidArgument, q.Bits)
	}
	if q.GroupSize < 0 {
		return fmt.Errorf("%w: artifact quantization group size must not be negative", errs.ErrInvalidArgument)
	}
	for _, field := range []struct{ name, value string }{
		{"artifact quantization weight dtype", q.WeightDType},
		{"artifact quantization compute dtype", q.ComputeDType},
	} {
		if field.value != "" {
			if err := validateArtifactToken(field.value, limits.MaxStringBytes, field.name); err != nil {
				return err
			}
		}
	}
	return nil
}

// ArtifactProvenance mencatat asal artefak dengan semantik yang sama
// dengan manifest registry TASK_19 (publisher, URL sumber, commit).
type ArtifactProvenance struct {
	Publisher string `json:"publisher,omitempty"`
	SourceURL string `json:"source_url,omitempty"`
	Commit    string `json:"commit,omitempty"`
}

// Validate memeriksa provenance. URL dengan kredensial tertanam ditolak
// agar rahasia tidak pernah masuk ke manifest maupun pesan error.
func (p ArtifactProvenance) Validate(limits ArtifactContractLimits) error {
	if p.Publisher != "" {
		if err := validateArtifactContractString(p.Publisher, limits.MaxStringBytes, "artifact provenance publisher", false); err != nil {
			return err
		}
		if strings.TrimSpace(p.Publisher) != p.Publisher {
			return fmt.Errorf("%w: artifact provenance publisher has surrounding whitespace", errs.ErrInvalidArgument)
		}
	}
	if p.SourceURL != "" {
		if err := validateArtifactContractString(p.SourceURL, limits.MaxStringBytes, "artifact provenance source_url", false); err != nil {
			return err
		}
		parsed, err := url.Parse(p.SourceURL)
		if err != nil || (parsed.Scheme != "http" && parsed.Scheme != "https") || parsed.Host == "" || parsed.User != nil {
			return fmt.Errorf("%w: artifact provenance source_url must be an http(s) URL without credentials", errs.ErrInvalidArgument)
		}
	}
	if p.Commit != "" {
		if err := validateArtifactIdentifier(p.Commit, limits.MaxStringBytes, "artifact provenance commit"); err != nil {
			return err
		}
	}
	return nil
}

// ArtifactManifest adalah manifest typed satu artefak yang dapat
// diinspeksi: identitas stabil, jenis, format dan versi format konten,
