package interop

import (
	"fmt"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// ArtifactAdapterStatus adalah deskripsi kompatibilitas satu adapter
// terdaftar untuk rentang versinya. Status memakai SupportStatus yang
// sudah ada di matriks kompatibilitas; Evidence berisi referensi lokal
// repo yang terurut (path dokumen dan nama test), bukan URL eksternal.
// Status ini menggambarkan adapter kontrak, bukan klaim bahwa model di
// dalam artefak dapat dirakit atau dieksekusi.
type ArtifactAdapterStatus struct {
	Format       ArtifactFormatID       `json:"format"`
	Kind         ArtifactKind           `json:"kind"`
	VersionRange ArtifactVersionRange   `json:"version_range"`
	Status       SupportStatus          `json:"status"`
	Capabilities ArtifactCapabilities   `json:"capabilities"`
	Limits       ArtifactContractLimits `json:"limits"`
	Evidence     []string               `json:"evidence,omitempty"`
}

// Clone mengembalikan salinan status yang bebas alias.
func (s ArtifactAdapterStatus) Clone() ArtifactAdapterStatus {
	result := s
	result.Evidence = append([]string(nil), s.Evidence...)
	return result
}

// Validate memeriksa konsistensi status adapter. Adapter yang terdaftar
// selalu difilter registry menjadi StatusExperimental atau
// StatusSupported; nilai planned/unsupported hanya masuk akal untuk
// katalog di luar registry.
func (s ArtifactAdapterStatus) Validate() error {
	if err := s.Format.Validate(); err != nil {
		return err
	}
	kind, _ := s.Format.Kind()
	if s.Kind != kind {
		return fmt.Errorf("%w: artifact adapter status for %s declares kind %q, want %q", errs.ErrInvalidArgument, s.Format, s.Kind, kind)
	}
	if err := s.VersionRange.Validate(); err != nil {
		return err
	}
	known, _ := ArtifactFormatVersionRange(s.Format)
	if s.VersionRange.Min < known.Min || s.VersionRange.Max > known.Max {
		return fmt.Errorf("%w: artifact adapter status for %s declares version range %d..%d outside known %d..%d", errs.ErrInvalidArgument, s.Format, s.VersionRange.Min, s.VersionRange.Max, known.Min, known.Max)
	}
	if err := s.Status.Validate(); err != nil {
		return err
	}
	if err := s.Capabilities.Validate(); err != nil {
		return err
	}
	if err := s.Limits.Validate(); err != nil {
		return err
	}
	if s.Capabilities.Decompresses && s.Limits.MaxDecompressedBytes <= 0 {
		return fmt.Errorf("%w: artifact adapter status for %s declares decompression without a positive decompressed-byte budget", errs.ErrInvalidArgument, s.Format)
	}
	if !s.Capabilities.Decompresses && s.Limits.MaxDecompressedBytes != 0 {
		return fmt.Errorf("%w: artifact adapter status for %s declares a decompressed-byte budget without decompression", errs.ErrInvalidArgument, s.Format)
	}
	if s.Status == StatusSupported && len(s.Evidence) == 0 {
		return fmt.Errorf("%w: supported artifact adapter status for %s requires evidence", errs.ErrInvalidArgument, s.Format)
	}
	if len(s.Evidence) > 16 {
		return &ResourceLimitError{Limit: "artifact_adapter_status_evidence", Actual: int64(len(s.Evidence)), Allowed: 16}
	}
	for i, evidence := range s.Evidence {
		if err := validateArtifactAdapterEvidence(evidence); err != nil {
			return err
		}
		if i > 0 && s.Evidence[i-1] >= evidence {
			return fmt.Errorf("%w: artifact adapter status evidence for %s must be sorted and unique", errs.ErrInvalidArgument, s.Format)
		}
	}
	return nil
}

func validateArtifactAdapterEvidence(evidence string) error {
	if err := validateArtifactContractString(evidence, 512, "artifact adapter status evidence", false); err != nil {
		return err
	}
	if strings.TrimSpace(evidence) != evidence {
		return fmt.Errorf("%w: artifact adapter status evidence has surrounding whitespace", errs.ErrInvalidArgument)
	}
	if strings.Contains(evidence, "\\") || strings.Contains(evidence, "://") {
		return fmt.Errorf("%w: artifact adapter status evidence must be a local repository reference", errs.ErrInvalidArgument)
	}
	return nil
}

// ArtifactAdapterStatusProvider adalah antarmuka opsional yang dapat
// diimplementasikan adapter untuk melaporkan status dan bukti yang
// menyertainya. Registry menormalisasi deklarasi ini terhadap bidang
// adapter yang sebenarnya; status yang tidak cocok atau tidak valid
// tidak pernah diteruskan apa adanya.
type ArtifactAdapterStatusProvider interface {
	AdapterStatus() ArtifactAdapterStatus
}

// Statuses mengembalikan status kompatibilitas untuk setiap adapter
// terdaftar, terurut deterministik mengikuti urutan Adapters. Bidang
// format, jenis, rentang versi, kemampuan, dan batas selalu diambil
// dari adapter itu sendiri. Status dan bukti diambil dari provider
// opsional bila valid; selain itu adapter dilaporkan experimental
// dengan bukti validasi registrasi generik, sehingga setiap adapter
// terdaftar selalu memiliki status yang dapat diaudit.
func (r *ArtifactAdapterRegistry) Statuses() []ArtifactAdapterStatus {
	if r == nil {
		return nil
	}
	adapters := r.Adapters()
	statuses := make([]ArtifactAdapterStatus, 0, len(adapters))
	for _, adapter := range adapters {
		statuses = append(statuses, artifactAdapterStatus(adapter))
	}
	return statuses
}

func artifactAdapterStatus(adapter ArtifactAdapter) ArtifactAdapterStatus {
	format := adapter.Format()
	capabilities := adapter.Capabilities()
	limits := adapter.Limits()
	status := ArtifactAdapterStatus{
		Format:       format,
		Kind:         adapter.Kind(),
		VersionRange: adapter.VersionRange(),
		Status:       StatusExperimental,
		Capabilities: capabilities,
		Limits:       limits,
		Evidence:     []string{"adapter registration, lifecycle, and resource-budget validation"},
	}
	provider, ok := adapter.(ArtifactAdapterStatusProvider)
	if !ok || provider == nil {
		return status
	}
	declared := provider.AdapterStatus()
	if declared.Status != StatusExperimental && declared.Status != StatusSupported {
		return status
	}
	evidence := sanitizedArtifactAdapterEvidence(declared.Evidence)
	if len(evidence) == 0 {
		return status
	}
	status.Status = declared.Status
	status.Evidence = evidence
	if status.Validate() != nil {
		status.Status = StatusExperimental
		status.Evidence = []string{"adapter registration, lifecycle, and resource-budget validation"}
	}
	return status
}

func sanitizedArtifactAdapterEvidence(values []string) []string {
	cleaned := make([]string, 0, len(values))
	seen := make(map[string]struct{}, len(values))
	for _, value := range values {
		if validateArtifactAdapterEvidence(value) != nil {
			continue
		}
		if _, duplicate := seen[value]; duplicate {
			continue
		}
		seen[value] = struct{}{}
		cleaned = append(cleaned, value)
	}
	sort.Strings(cleaned)
	if len(cleaned) > 16 {
		cleaned = cleaned[:16]
	}
	return cleaned
}

func declaredArtifactAdapterStatus(adapter ArtifactAdapter, status SupportStatus, evidence []string) ArtifactAdapterStatus {
	return ArtifactAdapterStatus{
		Format:       adapter.Format(),
		Kind:         adapter.Kind(),
		VersionRange: adapter.VersionRange(),
		Status:       status,
		Capabilities: adapter.Capabilities(),
		Limits:       adapter.Limits(),
		Evidence:     append([]string(nil), evidence...),
	}
}
