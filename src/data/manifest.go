package data

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

const (
	// ManifestFormatVersion adalah versi format manifest dataset yang didukung.
	ManifestFormatVersion = 1
	// DefaultMaxManifestBytes membatasi ukuran file manifest yang dibaca.
	DefaultMaxManifestBytes int64 = 1 << 20 // 1 MiB
	// DefaultMaxManifestShards membatasi jumlah shard dalam satu manifest.
	DefaultMaxManifestShards = 16384
	// DefaultMaxManifestSplits membatasi jumlah split dalam satu manifest.
	DefaultMaxManifestSplits = 256
)

// ManifestChecksum adalah digest artefak yang terikat ke algoritma bernama.
// Nilai digest adalah hex lowercase/uppercase yang dinormalisasi saat verifikasi.
type ManifestChecksum struct {
	Algorithm string `json:"algorithm"`
	Value     string `json:"value"`
}

// ManifestSource mendeskripsikan asal data. Kind adalah kelas sumber
// ("local", "object-store", "hub", atau nilai lain yang eksplisit);
// Key/URI adalah pengenal lokasi dan tidak pernah diambil otomatis oleh core.
type ManifestSource struct {
	Kind     string `json:"kind"`
	URI      string `json:"uri,omitempty"`
	Key      string `json:"key,omitempty"`
	Format   string `json:"format,omitempty"`
	Encoding string `json:"encoding,omitempty"`
}

// ManifestShardLayout mendeskripsikan satu shard fisik dataset.
type ManifestShardLayout struct {
	ID          string             `json:"id"`
	Split       string             `json:"split,omitempty"`
	Key         string             `json:"key"`
	RecordCount int64              `json:"record_count,omitempty"`
	SizeBytes   int64              `json:"size_bytes,omitempty"`
	Checksums   []ManifestChecksum `json:"checksums,omitempty"`
}

// ManifestSplit mendeskripsikan split dataset (train/valid/test/dsb.).
type ManifestSplit struct {
	Name        string   `json:"name"`
	ShardIDs    []string `json:"shard_ids,omitempty"`
	RecordCount int64    `json:"record_count,omitempty"`
}

// ManifestLicense mencatat metadata lisensi; verifikasi lisensi adalah
// tanggung jawab pemanggil/kebijakan organisasi, bukan parser ini.
type ManifestLicense struct {
	Name   string `json:"name,omitempty"`
	SPDX   string `json:"spdx,omitempty"`
	URL    string `json:"url,omitempty"`
	Terms  string `json:"terms,omitempty"`
	Notice string `json:"notice,omitempty"`
}

// ManifestProvenance mencatat asal artefak secara terpisah dari checksum.
// Checksum membuktikan integritas bit; provenance menjawab asal/siapa/kapan.
type ManifestProvenance struct {
	SourceSystem string `json:"source_system,omitempty"`
	Publisher    string `json:"publisher,omitempty"`
	DatasetURI   string `json:"dataset_uri,omitempty"`
	Revision     string `json:"revision,omitempty"`
	CollectedAt  string `json:"collected_at,omitempty"`
	Notes        string `json:"notes,omitempty"`
}

// TrustPolicy mendefinisikan kebijakan kepercayaan artefak. Kebijakan ini
// dievaluasi terpisah dari checksum: checksum valid tidak otomatis berarti
// sumber tepercaya.
type TrustPolicy struct {
	RequireProvenance  bool     `json:"require_provenance,omitempty"`
	RequireChecksums   bool     `json:"require_checksums,omitempty"`
	AllowedSourceKinds []string `json:"allowed_source_kinds,omitempty"`
	AllowedPublishers  []string `json:"allowed_publishers,omitempty"`
	AllowUnverified    bool     `json:"allow_unverified,omitempty"`
}

// DatasetLimits membatasi input dataset yang diproses. Nilai nol berarti
// "tidak dibatasi oleh field ini" (pemanggil tetap boleh menerapkan default).
type DatasetLimits struct {
	MaxCompressedBytes   int64 `json:"max_compressed_bytes,omitempty"`
	MaxUncompressedBytes int64 `json:"max_uncompressed_bytes,omitempty"`
	MaxRecords           int64 `json:"max_records,omitempty"`
	MaxRecordBytes       int64 `json:"max_record_bytes,omitempty"`
	MaxFieldBytes        int64 `json:"max_field_bytes,omitempty"`
	MaxNestedDepth       int   `json:"max_nested_depth,omitempty"`
	MaxImagePixels       int64 `json:"max_image_pixels,omitempty"`
	MaxImageDimension    int   `json:"max_image_dimension,omitempty"`
}

// PrivacyRetentionPolicy mencatat pertimbangan privasi/retensi untuk log,
// cache, dan artefak turunan. Kebijakan ini adalah metadata yang harus
// dihormati oleh pipeline; ia tidak mengenkripsi data secara otomatis.
type PrivacyRetentionPolicy struct {
	ContainsPersonalData bool   `json:"contains_personal_data,omitempty"`
	ContainsSensitive    bool   `json:"contains_sensitive_data,omitempty"`
	Retention            string `json:"retention,omitempty"`
	CacheAllowed         bool   `json:"cache_allowed"`
	LogFields            string `json:"log_fields,omitempty"` // mis. "none", "ids-only", "metadata"
	Notes                string `json:"notes,omitempty"`
}

// DatasetManifest adalah manifest dataset berversi yang dapat diidentifikasi,
// divalidasi, dan dipakai ulang secara reproducible.
type DatasetManifest struct {
	FormatVersion int                    `json:"format_version"`
	Name          string                 `json:"name"`
	Version       string                 `json:"version"`
	Description   string                 `json:"description,omitempty"`
	Source        ManifestSource         `json:"source"`
	Splits        []ManifestSplit        `json:"splits,omitempty"`
	SchemaName    string                 `json:"schema_name,omitempty"`
	SchemaVersion int                    `json:"schema_version,omitempty"`
	Encoding      string                 `json:"encoding,omitempty"`
	Compression   string                 `json:"compression,omitempty"`
	Shards        []ManifestShardLayout  `json:"shards,omitempty"`
	Checksums     []ManifestChecksum     `json:"checksums,omitempty"`
	License       ManifestLicense        `json:"license,omitempty"`
	Provenance    ManifestProvenance     `json:"provenance,omitempty"`
	Trust         TrustPolicy            `json:"trust,omitempty"`
	Limits        DatasetLimits          `json:"limits,omitempty"`
	Privacy       PrivacyRetentionPolicy `json:"privacy,omitempty"`
}

// Identity mengembalikan identitas dataset untuk manifest.
func (m DatasetManifest) Identity() DatasetIdentity {
	return DatasetIdentity{Name: m.Name, Version: m.Version}
}

func (m DatasetManifest) Validate() error {
	if m.FormatVersion != ManifestFormatVersion {
		return fmt.Errorf("%w: unsupported manifest format_version %d", errs.ErrInvalidArgument, m.FormatVersion)
	}
	if strings.TrimSpace(m.Name) == "" {
		return fmt.Errorf("%w: manifest name must not be empty", errs.ErrInvalidArgument)
	}
	if strings.TrimSpace(m.Version) == "" {
		return fmt.Errorf("%w: manifest version must not be empty", errs.ErrInvalidArgument)
	}
	if err := validateManifestName(m.Name); err != nil {
		return err
	}
	if err := validateManifestName(m.Version); err != nil {
		return fmt.Errorf("%w: manifest version %q invalid: %v", errs.ErrInvalidArgument, m.Version, err)
	}
	if strings.TrimSpace(m.Source.Kind) == "" {
		return fmt.Errorf("%w: manifest source kind must not be empty", errs.ErrInvalidArgument)
	}
	if err := m.Limits.Validate(); err != nil {
		return err
	}
	if len(m.Splits) > DefaultMaxManifestSplits {
		return fmt.Errorf("%w: manifest splits %d exceed limit %d", errs.ErrInvalidArgument, len(m.Splits), DefaultMaxManifestSplits)
	}
	if len(m.Shards) > DefaultMaxManifestShards {
		return fmt.Errorf("%w: manifest shards %d exceed limit %d", errs.ErrInvalidArgument, len(m.Shards), DefaultMaxManifestShards)
	}
	shardIDs := make(map[string]struct{}, len(m.Shards))
	for i, shard := range m.Shards {
		if strings.TrimSpace(shard.ID) == "" {
			return fmt.Errorf("%w: manifest shard[%d] id must not be empty", errs.ErrInvalidArgument, i)
		}
		if _, exists := shardIDs[shard.ID]; exists {
			return fmt.Errorf("%w: duplicate manifest shard id %q", errs.ErrInvalidArgument, shard.ID)
		}
		shardIDs[shard.ID] = struct{}{}
		if strings.TrimSpace(shard.Key) == "" {
			return fmt.Errorf("%w: manifest shard %q key must not be empty", errs.ErrInvalidArgument, shard.ID)
		}
		if err := ValidateRelativePath(shard.Key); err != nil {
			return fmt.Errorf("%w: manifest shard %q key: %v", errs.ErrInvalidArgument, shard.ID, err)
		}
		if shard.RecordCount < 0 || shard.SizeBytes < 0 {
			return fmt.Errorf("%w: manifest shard %q has negative count/size", errs.ErrInvalidArgument, shard.ID)
		}
		for _, sum := range shard.Checksums {
			if err := sum.Validate(); err != nil {
				return fmt.Errorf("manifest shard %q checksum: %w", shard.ID, err)
			}
		}
	}
	splitNames := make(map[string]struct{}, len(m.Splits))
	for i, split := range m.Splits {
		if strings.TrimSpace(split.Name) == "" {
			return fmt.Errorf("%w: manifest split[%d] name must not be empty", errs.ErrInvalidArgument, i)
		}
		if _, exists := splitNames[split.Name]; exists {
			return fmt.Errorf("%w: duplicate manifest split %q", errs.ErrInvalidArgument, split.Name)
		}
		splitNames[split.Name] = struct{}{}
		if split.RecordCount < 0 {
			return fmt.Errorf("%w: manifest split %q has negative record_count", errs.ErrInvalidArgument, split.Name)
		}
		for _, id := range split.ShardIDs {
			if _, ok := shardIDs[id]; !ok {
				return fmt.Errorf("%w: manifest split %q references unknown shard %q", errs.ErrInvalidArgument, split.Name, id)
			}
		}
	}
	for _, sum := range m.Checksums {
		if err := sum.Validate(); err != nil {
			return fmt.Errorf("manifest checksum: %w", err)
		}
	}
	if err := m.Trust.Validate(m); err != nil {
		return err
	}
	return nil
}

func (c ManifestChecksum) Validate() error {
	algo := strings.ToLower(strings.TrimSpace(c.Algorithm))
	if algo != "sha256" {
		return fmt.Errorf("%w: unsupported checksum algorithm %q", errs.ErrInvalidArgument, c.Algorithm)
	}
	value := strings.TrimSpace(c.Value)
	if len(value) != sha256.Size*2 {
		return fmt.Errorf("%w: sha256 checksum must be %d hex chars", errs.ErrInvalidArgument, sha256.Size*2)
	}
	if _, err := hex.DecodeString(value); err != nil {
		return fmt.Errorf("%w: checksum is not valid hex", errs.ErrInvalidArgument)
	}
	return nil
}

func (l DatasetLimits) Validate() error {
	values := []int64{l.MaxCompressedBytes, l.MaxUncompressedBytes, l.MaxRecords, l.MaxRecordBytes, l.MaxFieldBytes, l.MaxImagePixels}
	for _, v := range values {
		if v < 0 {
			return fmt.Errorf("%w: dataset limit must not be negative", errs.ErrInvalidArgument)
		}
	}
	if l.MaxNestedDepth < 0 || l.MaxImageDimension < 0 {
		return fmt.Errorf("%w: dataset limit must not be negative", errs.ErrInvalidArgument)
	}
	return nil
}

func (p TrustPolicy) Validate(m DatasetManifest) error {
	if len(p.AllowedSourceKinds) > 0 {
		allowed := false
		for _, kind := range p.AllowedSourceKinds {
			if strings.TrimSpace(kind) == "" {
				return fmt.Errorf("%w: trust policy has empty allowed source kind", errs.ErrInvalidArgument)
			}
			if kind == m.Source.Kind {
				allowed = true
			}
		}
		if !allowed && !p.AllowUnverified {
			return fmt.Errorf("%w: manifest source kind %q is not allowed by trust policy", errs.ErrInvalidArgument, m.Source.Kind)
		}
	}
	if p.RequireProvenance && !p.AllowUnverified {
		if strings.TrimSpace(m.Provenance.SourceSystem) == "" || strings.TrimSpace(m.Provenance.Publisher) == "" {
			return fmt.Errorf("%w: trust policy requires provenance source_system and publisher", errs.ErrInvalidArgument)
		}
	}
	if p.RequireChecksums && !p.AllowUnverified {
		if len(m.Checksums) == 0 {
			hasShardChecksum := false
			for _, shard := range m.Shards {
				if len(shard.Checksums) > 0 {
					hasShardChecksum = true
					break
				}
			}
			if !hasShardChecksum {
				return fmt.Errorf("%w: trust policy requires checksums", errs.ErrInvalidArgument)
			}
		}
	}
	if len(p.AllowedPublishers) > 0 && !p.AllowUnverified {
		pub := strings.TrimSpace(m.Provenance.Publisher)
		ok := false
		for _, allowed := range p.AllowedPublishers {
			if strings.TrimSpace(allowed) == pub && pub != "" {
				ok = true
				break
			}
		}
		if !ok {
			return fmt.Errorf("%w: manifest publisher %q is not allowed by trust policy", errs.ErrInvalidArgument, m.Provenance.Publisher)
		}
	}
	return nil
}

func validateManifestName(value string) error {
	if strings.TrimSpace(value) == "" {
		return fmt.Errorf("%w: name must not be empty", errs.ErrInvalidArgument)
	}
	if len(value) > 256 {
		return fmt.Errorf("%w: name too long", errs.ErrInvalidArgument)
	}
	for _, r := range value {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9':
		case r == '-', r == '_', r == '.':
		default:
			return fmt.Errorf("%w: name %q contains unsafe character %q", errs.ErrInvalidArgument, value, r)
		}
	}
	if value == "." || value == ".." {
		return fmt.Errorf("%w: name %q is not allowed", errs.ErrInvalidArgument, value)
	}
	return nil
}

// LoadManifest membaca manifest JSON dengan batas ukuran.
func LoadManifest(path string, maxBytes int64) (DatasetManifest, error) {
	if maxBytes <= 0 {
		maxBytes = DefaultMaxManifestBytes
	}
	if err := ValidateRelativePath(filepathBaseName(path)); err != nil {
		// path can be absolute on disk; only reject empty/traversal-like final name.
		if strings.TrimSpace(path) == "" {
			return DatasetManifest{}, fmt.Errorf("%w: empty manifest path", errs.ErrInvalidArgument)
		}
	}
	f, err := os.Open(path)
	if err != nil {
		return DatasetManifest{}, fmt.Errorf("open manifest %q: %w", path, err)
	}
	defer f.Close()
	return ReadManifest(f, maxBytes)
}

// ReadManifest membaca manifest JSON dari reader dengan batas ukuran.
func ReadManifest(r io.Reader, maxBytes int64) (DatasetManifest, error) {
	if maxBytes <= 0 {
		maxBytes = DefaultMaxManifestBytes
	}
	data, err := io.ReadAll(io.LimitReader(r, maxBytes+1))
	if err != nil {
		return DatasetManifest{}, fmt.Errorf("read manifest: %w", err)
	}
	if int64(len(data)) > maxBytes {
		return DatasetManifest{}, fmt.Errorf("%w: manifest exceeds max size %d bytes", errs.ErrInvalidArgument, maxBytes)
	}
	var m DatasetManifest
	if err := json.Unmarshal(data, &m); err != nil {
		return DatasetManifest{}, fmt.Errorf("%w: decode manifest: %v", errs.ErrInvalidArgument, err)
	}
	if err := m.Validate(); err != nil {
		return DatasetManifest{}, err
	}
	return m, nil
}

// SaveManifest menulis manifest tervalidasi sebagai JSON.
func SaveManifest(path string, manifest DatasetManifest) error {
	if err := manifest.Validate(); err != nil {
		return err
	}
	data, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		return fmt.Errorf("encode manifest: %w", err)
	}
	data = append(data, '\n')
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o600); err != nil {
		return fmt.Errorf("write manifest temp %q: %w", tmp, err)
	}
	if err := os.Rename(tmp, path); err != nil {
		// Windows rename tidak menggantikan target yang sudah ada.
		_ = os.Remove(path)
		if err2 := os.Rename(tmp, path); err2 != nil {
			_ = os.Remove(tmp)
			return fmt.Errorf("rename manifest %q: %w", path, err)
		}
	}
	return nil
}

// VerifySHA256 memverifikasi bahwa isi reader cocok dengan checksum SHA-256.
func VerifySHA256(r io.Reader, expected ManifestChecksum, maxBytes int64) error {
	if err := expected.Validate(); err != nil {
		return err
	}
	if maxBytes < 0 {
		return fmt.Errorf("%w: negative max bytes", errs.ErrInvalidArgument)
	}
	h := sha256.New()
	var n int64
	var err error
	if maxBytes > 0 {
		n, err = io.Copy(h, io.LimitReader(r, maxBytes+1))
	} else {
		n, err = io.Copy(h, r)
	}
	if err != nil {
		return fmt.Errorf("read checksum payload: %w", err)
	}
	if maxBytes > 0 && n > maxBytes {
		return fmt.Errorf("%w: payload exceeds max size %d bytes", errs.ErrInvalidArgument, maxBytes)
	}
	got := hex.EncodeToString(h.Sum(nil))
	want := strings.ToLower(strings.TrimSpace(expected.Value))
	if got != want {
		return fmt.Errorf("%w: sha256 mismatch: got %s want %s", errs.ErrInvalidArgument, got, want)
	}
	return nil
}

func filepathBaseName(path string) string {
	// local helper to avoid importing filepath in this file for one use.
	path = strings.ReplaceAll(path, "\\", "/")
	if i := strings.LastIndex(path, "/"); i >= 0 {
		return path[i+1:]
	}
	return path
}
