// Package registry menyimpan metadata model lokal dan memverifikasi artefaknya.
// Berkas registry diperlakukan sebagai data tidak tepercaya: dibaca dengan batas
// eksplisit, field tertutup, serta jalur relatif yang tidak boleh keluar dari
// direktori registry. Paket ini tidak memuat bobot atau menjalankan model.
package registry

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
	"github.com/adhitiad/gotorch/src/inspect"
	"github.com/adhitiad/gotorch/src/interop"
)

const (
	// SchemaVersion adalah versi berkas metadata registry yang ditulis.
	SchemaVersion = 2
	// SchemaVersionV1 adalah versi lama yang masih dapat dibaca.
	SchemaVersionV1 = 1
	// DefaultFileName adalah nama berkas registry yang dipakai contoh CLI.
	DefaultFileName = "models.json"

	// MaxEntries membatasi jumlah model dalam satu registry.
	MaxEntries = 256
	// MaxArtifacts membatasi artefak per model.
	MaxArtifacts = 64
	// MaxNameBytes membatasi panjang nama model.
	MaxNameBytes = 64
	// MaxVersionBytes membatasi panjang versi model.
	MaxVersionBytes = 32
	// MaxDescriptionBytes membatasi panjang deskripsi.
	MaxDescriptionBytes = 256
	// MaxPathBytes membatasi panjang jalur relatif dan jalur berkas registry.
	MaxPathBytes = 1024
	// MaxRevisionBytes membatasi panjang revisi immutable.
	MaxRevisionBytes = 128
	// MaxTags membatasi jumlah tag/alias.
	MaxTags = 16
	// MaxTagBytes membatasi panjang tag/alias.
	MaxTagBytes = 64
	// MaxMetadataEntries membatasi jumlah metadata.
	MaxMetadataEntries = 32
	// MaxMetadataKeyBytes membatasi panjang key metadata.
	MaxMetadataKeyBytes = 64
	// MaxMetadataValueBytes membatasi panjang value metadata.
	MaxMetadataValueBytes = 256
	// MaxLicenseBytes membatasi panjang lisensi.
	MaxLicenseBytes = 128
	// MaxRuntimeBytes membatasi panjang runtime identifier.
	MaxRuntimeBytes = 128
)

// Limits mengumpulkan batas berkas registry dan batas inspeksi model.
type Limits struct {
	FileMaxBytes int64          `json:"file_max_bytes"`
	Inspect      inspect.Limits `json:"inspect"`
}

// DefaultLimits mengembalikan batas konservatif untuk berkas dan artefak.
func DefaultLimits() Limits {
	return Limits{
		FileMaxBytes: 1 << 20,
		Inspect:      inspect.DefaultLimits(),
	}
}

// Validate memeriksa batas berkas registry dan batas inspeksi model.
func (l Limits) Validate() error {
	if l.FileMaxBytes <= 0 || l.FileMaxBytes > 16<<20 {
		return fmt.Errorf("%w: invalid registry file byte limit", errs.ErrInvalidArgument)
	}
	return l.Inspect.Validate()
}

// Artifact adalah berkas lokal yang digest SHA-256-nya dicatat di registry.
// Digest adalah verifikasi integritas, bukan autentikasi identitas atau tanda tangan.
type Artifact struct {
	Path   string `json:"path"`
	Digest string `json:"digest"`
}

// Entry adalah satu model dalam registry lokal. Directory harus relatif terhadap
// berkas registry agar berkas tersebut dapat dipindah bersama modelnya.
type Entry struct {
	Name           string            `json:"name"`
	Version        string            `json:"version"`
	Directory      string            `json:"directory"`
	Description    string            `json:"description"`
	Artifacts      []Artifact        `json:"artifacts"`
	Revision       string            `json:"revision,omitempty"`
	Tags           []string          `json:"tags,omitempty"`
	Aliases        []string          `json:"aliases,omitempty"`
	Metadata       map[string]string `json:"metadata,omitempty"`
	License        string            `json:"license,omitempty"`
	Runtime        string            `json:"runtime,omitempty"`
	Architecture   string            `json:"architecture,omitempty"`
	Tokenizer      string            `json:"tokenizer,omitempty"`
	DType          string            `json:"dtype,omitempty"`
	ArtifactFormat string            `json:"artifact_format,omitempty"`
	Manifest       string            `json:"manifest,omitempty"`
	// Owner adalah tenant pemilik entri (T22.4). Nil berarti entri
	// lokal/bersama tanpa scope tenant; jalur ctx-aware
	// menegakkan owner bila terisi. Field opsional agar berkas lama
	// tetap terbaca.
	Owner *identity.ResourceOwner `json:"owner,omitempty"`
}

// Clone mengembalikan salinan bebas alias dari entry.
func (e Entry) Clone() Entry {
	e.Artifacts = append([]Artifact(nil), e.Artifacts...)
	e.Tags = append([]string(nil), e.Tags...)
	e.Aliases = append([]string(nil), e.Aliases...)
	if e.Metadata != nil {
		m := make(map[string]string, len(e.Metadata))
		for k, v := range e.Metadata {
			m[k] = v
		}
		e.Metadata = m
	}
	if e.Owner != nil {
		owner := *e.Owner
		e.Owner = &owner
	}
	return e
}

// Validate memeriksa nama, versi, jalur, deskripsi dan daftar artefak.
func (e Entry) Validate() error {
	if err := validateName(e.Name); err != nil {
		return err
	}
	if err := validateVersion(e.Version); err != nil {
		return err
	}
	if err := validateRelativePath(e.Directory, MaxPathBytes, "directory"); err != nil {
		return err
	}
	if e.Description == "" || len(e.Description) > MaxDescriptionBytes {
		return fmt.Errorf("%w: description must be between 1 and %d bytes", errs.ErrInvalidArgument, MaxDescriptionBytes)
	}
	if len(e.Artifacts) > MaxArtifacts {
		return fmt.Errorf("%w: artifact limit %d exceeded", errs.ErrInvalidArgument, MaxArtifacts)
	}
	for _, artifact := range e.Artifacts {
		if err := validateRelativePath(artifact.Path, MaxPathBytes, "artifact path"); err != nil {
			return err
		}
		if err := validateDigest(artifact.Digest); err != nil {
			return err
		}
	}
	if e.Revision != "" {
		if err := validateSlug(e.Revision, MaxRevisionBytes, "revision"); err != nil {
			return err
		}
	}
	if err := validateStringList(e.Tags, MaxTags, MaxTagBytes, "tag"); err != nil {
		return err
	}
	if err := validateStringList(e.Aliases, MaxTags, MaxTagBytes, "alias"); err != nil {
		return err
	}
	for _, alias := range e.Aliases {
		if alias == e.Name {
			return fmt.Errorf("%w: alias %q conflicts with model name", errs.ErrInvalidArgument, alias)
		}
	}
	if err := validateMetadata(e.Metadata); err != nil {
		return err
	}
	if err := validateOptionalText(e.License, MaxLicenseBytes, "license"); err != nil {
		return err
	}
	if err := validateOptionalText(e.Runtime, MaxRuntimeBytes, "runtime"); err != nil {
		return err
	}
	if err := validateOptionalSlug(e.Architecture, MaxNameBytes, "architecture"); err != nil {
		return err
	}
	if err := validateOptionalSlug(e.Tokenizer, MaxNameBytes, "tokenizer"); err != nil {
		return err
	}
	if err := validateOptionalSlug(e.DType, MaxNameBytes, "dtype"); err != nil {
		return err
	}
	if err := validateOptionalSlug(e.ArtifactFormat, MaxNameBytes, "artifact_format"); err != nil {
		return err
	}
	if e.Manifest != "" {
		if err := validateRelativePath(e.Manifest, MaxPathBytes, "manifest"); err != nil {
			return err
		}
	}
	if e.Owner != nil {
		if err := e.Owner.Validate(); err != nil {
			return err
		}
	}
	return nil
}

// Registry menyimpan entri unik dalam urutan nama terurut. Registry aman untuk
// banyak goroutine dan tidak menyimpan jalur absolut.
type Registry struct {
	mu      sync.RWMutex
	entries map[string]Entry
}

// NewRegistry membuat registry kosong.
func NewRegistry() *Registry {
	return &Registry{entries: make(map[string]Entry)}
}

// Add menambahkan satu entri yang sudah divalidasi. Nama duplikat ditolak.
func (r *Registry) Add(entry Entry) error {
	if r == nil {
		return fmt.Errorf("%w: nil model registry", errs.ErrInvalidArgument)
	}
	if err := entry.Validate(); err != nil {
		return err
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, exists := r.entries[entry.Name]; exists {
		return fmt.Errorf("%w: duplicate model %q", errs.ErrInvalidArgument, entry.Name)
	}
	for name, existing := range r.entries {
		if entry.Revision != "" && existing.Revision != "" && entry.Revision == existing.Revision {
			return fmt.Errorf("%w: duplicate revision %q", errs.ErrInvalidArgument, entry.Revision)
		}
		for _, alias := range entry.Aliases {
			if alias == name {
				return fmt.Errorf("%w: alias %q conflicts with model %q", errs.ErrInvalidArgument, alias, name)
			}
			for _, ea := range existing.Aliases {
				if alias == ea {
					return fmt.Errorf("%w: duplicate alias %q", errs.ErrInvalidArgument, alias)
				}
			}
		}
		for _, ea := range existing.Aliases {
			if ea == entry.Name {
				return fmt.Errorf("%w: model name %q conflicts with alias", errs.ErrInvalidArgument, entry.Name)
			}
		}
	}
	if len(r.entries) >= MaxEntries {
		return fmt.Errorf("%w: model registry limit %d exceeded", errs.ErrInvalidArgument, MaxEntries)
	}
	r.entries[entry.Name] = entry.Clone()
	return nil
}

// Lookup mengembalikan salinan entri berdasarkan nama.
func (r *Registry) Lookup(name string) (Entry, bool) {
	if r == nil {
		return Entry{}, false
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	entry, ok := r.entries[name]
	return entry.Clone(), ok
}

// Resolve mengembalikan entri berdasarkan nama, alias, atau referensi
// "name@revision". Resolusi bersifat read-only dan deterministik.
func (r *Registry) Resolve(ref string) (Entry, bool) {
	if r == nil || ref == "" {
		return Entry{}, false
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	if entry, ok := r.entries[ref]; ok {
		return entry.Clone(), true
	}
	for _, entry := range r.entries {
		if entry.Revision != "" && ref == entry.Name+"@"+entry.Revision {
			return entry.Clone(), true
		}
		for _, alias := range entry.Aliases {
			if alias == ref {
				return entry.Clone(), true
			}
		}
	}
	return Entry{}, false
}

// Entries mengembalikan salinan semua entri dalam urutan nama terurut.
func (r *Registry) Entries() []Entry {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	names := make([]string, 0, len(r.entries))
	for name := range r.entries {
		names = append(names, name)
	}
	sortStrings(names)
	result := make([]Entry, 0, len(names))
	for _, name := range names {
		result = append(result, r.entries[name].Clone())
	}
	return result
}

type registryFile struct {
	SchemaVersion int     `json:"schema_version"`
	Entries       []Entry `json:"entries"`
}

// Parse mengurai berkas registry dengan field tertutup dan batas eksplisit.
func Parse(data []byte, limits Limits) (*Registry, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	if int64(len(data)) > limits.FileMaxBytes {
		return nil, &interop.ResourceLimitError{
			Limit: "registry_file_bytes", Actual: int64(len(data)), Allowed: limits.FileMaxBytes,
		}
	}
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	decoder.UseNumber()
	var file registryFile
	if err := decoder.Decode(&file); err != nil {
		return nil, fmt.Errorf("%w: model registry: %v", errs.ErrInvalidSerialization, err)
	}
	if err := decoder.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		return nil, fmt.Errorf("%w: model registry has trailing JSON", errs.ErrInvalidSerialization)
	}
	if file.SchemaVersion != SchemaVersion && file.SchemaVersion != SchemaVersionV1 {
		return nil, fmt.Errorf("%w: model registry schema version %d, want %d or %d",
			errs.ErrUnsupportedSerializationVersion, file.SchemaVersion, SchemaVersionV1, SchemaVersion)
	}
	if len(file.Entries) > MaxEntries {
		return nil, fmt.Errorf("%w: model registry limit %d exceeded", errs.ErrInvalidArgument, MaxEntries)
	}
	reg := NewRegistry()
	for _, entry := range file.Entries {
		if err := reg.Add(entry); err != nil {
			return nil, err
		}
	}
	return reg, nil
}

// ReadFile membaca registry dari path. Jalur berkas tidak dibatasi ke direktori
// tertentu; isi berkas tetap sepenuhnya divalidasi.
func ReadFile(path string, limits Limits) (*Registry, error) {
	if err := validateFilePath(path); err != nil {
		return nil, err
	}
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	file, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("read model registry: %w", err)
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return nil, fmt.Errorf("read model registry: %w", err)
	}
	if info.Size() > limits.FileMaxBytes {
		return nil, &interop.ResourceLimitError{Limit: "registry_file_bytes", Actual: info.Size(), Allowed: limits.FileMaxBytes}
	}
	data, err := io.ReadAll(io.LimitReader(file, limits.FileMaxBytes+1))
	if err != nil {
		return nil, fmt.Errorf("read model registry: %w", err)
	}
	return Parse(data, limits)
}

// WriteFile menulis registry setelah seluruh isi divalidasi secara atomic:
// tulis ke file sementara di direktori yang sama, sync, lalu rename. Jika
// gagal di tengah jalan, berkas tujuan yang sudah ada tetap utuh.
func WriteFile(path string, reg *Registry, limits Limits) error {
	if err := validateFilePath(path); err != nil {
		return err
	}
	if err := limits.Validate(); err != nil {
		return err
	}
	if reg == nil {
		return fmt.Errorf("%w: nil model registry", errs.ErrInvalidArgument)
	}
	entries := reg.Entries()
	if len(entries) > MaxEntries {
		return fmt.Errorf("%w: model registry limit %d exceeded", errs.ErrInvalidArgument, MaxEntries)
	}
	data, err := json.MarshalIndent(registryFile{SchemaVersion: SchemaVersion, Entries: entries}, "", "  ")
	if err != nil {
		return fmt.Errorf("encode model registry: %w", err)
	}
	data = append(data, '\n')
	if int64(len(data)) > limits.FileMaxBytes {
		return fmt.Errorf("%w: encoded registry exceeds %d bytes", errs.ErrInvalidArgument, limits.FileMaxBytes)
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), ".registry-*.tmp")
	if err != nil {
		return fmt.Errorf("create model registry temp: %w", err)
	}
	tmpName := tmp.Name()
	cleanup := func() {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
	}
	if _, err := tmp.Write(data); err != nil {
		cleanup()
		return fmt.Errorf("write model registry temp: %w", err)
	}
	if err := tmp.Sync(); err != nil {
		cleanup()
		return fmt.Errorf("sync model registry temp: %w", err)
	}
	if err := tmp.Close(); err != nil {
		cleanup()
		return fmt.Errorf("close model registry temp: %w", err)
	}
	if err := os.Rename(tmpName, path); err != nil {
		_ = os.Remove(tmpName)
		return fmt.Errorf("rename model registry: %w", err)
	}
	return nil
}
