package interop

import (
	"encoding/json"
	"fmt"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// Skema manifest tensor raw TASK_39 T39.3 (versi 1).
//
// Payload raw polos (.bin/.tensor/dll) tidak memiliki identitas format
// yang dapat dideteksi dari konten, sehingga adapter ini hanya dapat
// dibuka lewat manifest JSON eksplisit berikut di samping berkas
// payload. Tidak ada dimensi atau dtype yang pernah diinfer dari
// sufiks berkas. Bentuk kanoniknya dipetakan satu-satu ke
// CanonicalTensorManifest TASK_38 (format "raw-manifest"), sehingga
// tidak ada skema registry kedua.
//
// Aturan v1:
//   - "format" wajib tepat "gotorch-raw-tensor" dan "schema_version"
//     wajib 1.
//   - Berkas payload dan tensor terurut nama menaik ketat dan unik.
//   - Nama berkas adalah basename polos (tanpa separator/traversal);
//     payload diselesaikan relatif terhadap direktori manifest dan
//     symlink tidak boleh keluar dari direktori itu.
//   - Setiap berkas dan setiap tensor wajib SHA-256 ("sha256:<hex>").
//     SHA berkas diverifikasi penuh saat Open; SHA tensor diverifikasi
//     per ReadTensor sebelum tensor diterbitkan.
//   - Setiap tensor menyatakan dtype kanonik, shape, layout
//     "contiguous", byte_order eksplisit ("little"/"big"), offset dan
//     ukuran byte (wajib sama dengan numel*ukuran dtype dan selaras
//     ukuran dtype). Offset/ukuran overflow dan keluar berkas ditolak
//     oleh validasi CanonicalTensorManifest bersama.
//   - Rentang tensor yang overlap hanya sah untuk alias_id yang sama
//     persis (semantik bersama CanonicalTensorManifest).
const (
	RawTensorManifestSchemaVersion uint32 = 1
	RawTensorManifestFormat               = "gotorch-raw-tensor"
	rawTensorManifestPlaceholderID        = "raw-manifest:declared"
)

// RawTensorManifestFile mendeskripsikan satu berkas payload raw.
type RawTensorManifestFile struct {
	Name      string `json:"name"`
	SizeBytes int64  `json:"size_bytes"`
	SHA256    string `json:"sha256"`
}

// RawTensorManifestTensor mendeskripsikan satu tensor di dalam berkas
// payload raw. Semua medan semantik wajib dinyatakan eksplisit.
type RawTensorManifestTensor struct {
	Name       string  `json:"name"`
	File       string  `json:"file"`
	DType      string  `json:"dtype"`
	Shape      []int64 `json:"shape"`
	Layout     string  `json:"layout"`
	ByteOrder  string  `json:"byte_order"`
	ByteOffset int64   `json:"byte_offset"`
	ByteSize   int64   `json:"byte_size"`
	SHA256     string  `json:"sha256"`
	AliasID    string  `json:"alias_id,omitempty"`
}

// RawTensorManifest adalah manifest tensor raw berversi yang diurai
// adapter RawTensorArtifactAdapter.
type RawTensorManifest struct {
	SchemaVersion uint32                    `json:"schema_version"`
	Format        string                    `json:"format"`
	Files         []RawTensorManifestFile   `json:"files"`
	Tensors       []RawTensorManifestTensor `json:"tensors"`
}

// Validate memeriksa bentuk struktural manifest terhadap batas kontrak
// tanpa menyentuh berkas payload di disk.
func (m RawTensorManifest) Validate(limits ArtifactContractLimits) error {
	_, err := m.buildCanonical(limits, rawTensorManifestPlaceholderID)
	return err
}

func (m RawTensorManifest) buildCanonical(limits ArtifactContractLimits, artifactID string) (CanonicalTensorManifest, error) {
	if err := limits.Validate(); err != nil {
		return CanonicalTensorManifest{}, err
	}
	if m.SchemaVersion != RawTensorManifestSchemaVersion {
		return CanonicalTensorManifest{}, fmt.Errorf("%w: raw tensor manifest schema_version %d is not supported, want %d", errs.ErrUnsupportedSerializationVersion, m.SchemaVersion, RawTensorManifestSchemaVersion)
	}
	if m.Format != RawTensorManifestFormat {
		return CanonicalTensorManifest{}, fmt.Errorf("%w: raw tensor manifest format %q is not %q", errs.ErrInvalidSerialization, m.Format, RawTensorManifestFormat)
	}
	if len(m.Files) == 0 {
		return CanonicalTensorManifest{}, fmt.Errorf("%w: raw tensor manifest requires at least one payload file", errs.ErrInvalidArgument)
	}
	if len(m.Files) > limits.MaxFiles {
		return CanonicalTensorManifest{}, &ResourceLimitError{Limit: "raw_manifest_files", Actual: int64(len(m.Files)), Allowed: int64(limits.MaxFiles)}
	}
	files := make([]ArtifactFile, 0, len(m.Files))
	for i, file := range m.Files {
		if err := validateShardFileName(file.Name); err != nil {
			return CanonicalTensorManifest{}, err
		}
		if i > 0 && m.Files[i-1].Name >= file.Name {
			return CanonicalTensorManifest{}, fmt.Errorf("%w: raw tensor manifest files must be sorted by unique name", errs.ErrInvalidArgument)
		}
		if file.SizeBytes < 0 {
			return CanonicalTensorManifest{}, fmt.Errorf("%w: raw tensor manifest file %q size must not be negative", errs.ErrInvalidArgument, file.Name)
		}
		if err := validateRawRequiredDigest(file.SHA256, "raw tensor manifest file sha256"); err != nil {
			return CanonicalTensorManifest{}, err
		}
		files = append(files, ArtifactFile{Name: file.Name, Role: ArtifactFileRoleWeights, SizeBytes: file.SizeBytes, SHA256: file.SHA256})
	}
	if len(m.Tensors) == 0 {
		return CanonicalTensorManifest{}, fmt.Errorf("%w: raw tensor manifest requires at least one tensor", errs.ErrInvalidArgument)
	}
	if len(m.Tensors) > limits.MaxTensors {
		return CanonicalTensorManifest{}, &ResourceLimitError{Limit: "raw_manifest_tensors", Actual: int64(len(m.Tensors)), Allowed: int64(limits.MaxTensors)}
	}
	tensors := make([]CanonicalTensor, 0, len(m.Tensors))
	for i, tensorSpec := range m.Tensors {
		if i > 0 && m.Tensors[i-1].Name >= tensorSpec.Name {
			return CanonicalTensorManifest{}, fmt.Errorf("%w: raw tensor manifest tensors must be sorted by unique name", errs.ErrInvalidArgument)
		}
		if tensorSpec.Layout != "contiguous" {
			return CanonicalTensorManifest{}, fmt.Errorf("%w: raw tensor %q layout %q is not supported in schema version 1, want contiguous", errs.ErrInvalidArgument, tensorSpec.Name, tensorSpec.Layout)
		}
		if tensorSpec.ByteOrder != "little" && tensorSpec.ByteOrder != "big" {
			return CanonicalTensorManifest{}, fmt.Errorf("%w: raw tensor %q byte_order %q must be little or big", errs.ErrInvalidArgument, tensorSpec.Name, tensorSpec.ByteOrder)
		}
		elementSize, known := canonicalArtifactDTypeSize(tensorSpec.DType)
		if !known {
			return CanonicalTensorManifest{}, fmt.Errorf("%w: raw tensor %q dtype %q is not a known fixed-width token", errs.ErrUnsupportedDType, tensorSpec.Name, tensorSpec.DType)
		}
		if tensorSpec.ByteSize > 0 && elementSize > 0 && tensorSpec.ByteOffset%elementSize != 0 {
			return CanonicalTensorManifest{}, fmt.Errorf("%w: raw tensor %q byte_offset %d is not aligned to dtype size %d", errs.ErrInvalidArgument, tensorSpec.Name, tensorSpec.ByteOffset, elementSize)
		}
		if err := validateRawRequiredDigest(tensorSpec.SHA256, "raw tensor sha256"); err != nil {
			return CanonicalTensorManifest{}, err
		}
		tensors = append(tensors, CanonicalTensor{
			Name:            tensorSpec.Name,
			Shape:           append([]int64(nil), tensorSpec.Shape...),
			DType:           tensorSpec.DType,
			Layout:          "contiguous",
			ByteOrder:       tensorSpec.ByteOrder,
			StorageEncoding: "raw",
			File:            tensorSpec.File,
			ByteOffset:      tensorSpec.ByteOffset,
			ByteSize:        tensorSpec.ByteSize,
			AliasID:         tensorSpec.AliasID,
		})
	}
	canonical := CanonicalTensorManifest{
		SchemaVersion: CanonicalTensorManifestSchemaVersion,
		ArtifactID:    artifactID,
		Format:        ArtifactFormatRawManifest,
		FormatVersion: fmt.Sprintf("%d", RawTensorManifestSchemaVersion),
		Files:         files,
		Tensors:       tensors,
	}
	if err := canonical.Validate(limits); err != nil {
		return CanonicalTensorManifest{}, err
	}
	return canonical, nil
}

func validateRawRequiredDigest(value string, field string) error {
	if value == "" {
		return fmt.Errorf("%w: %s is required", errs.ErrInvalidArgument, field)
	}
	if err := validateArtifactDigestField(value, field); err != nil {
		return err
	}
	return nil
}

// ParseRawTensorManifest mengurai JSON secara ketat (field asing dan
// kunci duplikat ditolak, ukuran dibatasi MaxManifestBytes) lalu
// memvalidasi semantik schema v1 terhadap batas kontrak. Ia tidak
// menyentuh berkas payload.
func ParseRawTensorManifest(data []byte, limits ArtifactContractLimits) (*RawTensorManifest, error) {
	var manifest RawTensorManifest
	if err := decodeArtifactJSONStrict(data, limits, &manifest); err != nil {
		return nil, err
	}
	if err := manifest.Validate(limits); err != nil {
		return nil, err
	}
	return &manifest, nil
}

// MarshalRawTensorManifest memvalidasi manifest lalu menghasilkan JSON
// deterministik (urutan field struct tetap; daftar wajib terurut).
func MarshalRawTensorManifest(m RawTensorManifest, limits ArtifactContractLimits) ([]byte, error) {
	if err := m.Validate(limits); err != nil {
		return nil, err
	}
	sorted := m
	sorted.Files = append([]RawTensorManifestFile(nil), m.Files...)
	sorted.Tensors = append([]RawTensorManifestTensor(nil), m.Tensors...)
	sort.Slice(sorted.Files, func(i, j int) bool { return sorted.Files[i].Name < sorted.Files[j].Name })
	sort.Slice(sorted.Tensors, func(i, j int) bool { return sorted.Tensors[i].Name < sorted.Tensors[j].Name })
	data, err := json.Marshal(sorted)
	if err != nil {
		return nil, fmt.Errorf("marshal raw tensor manifest: %w", err)
	}
	return data, nil
}

func rawDigestHex(value string) string {
	return strings.TrimPrefix(value, "sha256:")
}
