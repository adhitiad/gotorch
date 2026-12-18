package interop

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/errs"
)

// Berkas ini mendefinisikan compiled cache opsional di dalam model bundle:
// direktori "compiled/" berisi artefak compiler terserialisasi dan satu indeks
// yang mengikat setiap artefak ke versi IR, fingerprint graf dan digest
// SHA-256-nya.
//
// Level yang didukung saat ini adalah graf compiler IR (compiler.Graph.MarshalIR).
// ExecutionPlan belum memiliki format serialisasi, jadi bundle tidak pernah
// memuat plan siap-eksekusi dan tidak ada plan dari bundle yang dipercaya untuk
// dieksekusi: aplikasi memuat IR tervalidasi lalu mengompilasinya secara lokal.
// Compiled cache bersifat opsional - ketiadaannya bukan error, dan entri yang
// rusak/tidak cocok diabaikan dengan alasan, bukan menggagalkan bundle.

const (
	// ModelBundleCompiledDir adalah subdirektori compiled cache di bundle.
	ModelBundleCompiledDir = "compiled"
	// ModelBundleCompiledIndexFile adalah indeks compiled cache.
	ModelBundleCompiledIndexFile = "compiled-index.json"
	// CompiledCacheIndexVersion adalah versi skema indeks compiled cache.
	CompiledCacheIndexVersion = 1
	// CompiledCacheArtifactSuffix adalah akhiran berkas artefak IR.
	CompiledCacheArtifactSuffix = ".ir"

	maxCompiledCacheEntries       = 64
	maxCompiledCacheIndexBytes    = 1 << 20
	maxCompiledCacheArtifactBytes = 16 << 20
)

// CompiledCacheKind menandai jenis artefak compiled cache.
type CompiledCacheKind string

// CompiledCacheKindIR adalah graf compiler IR terserialisasi (Graph.MarshalIR).
const CompiledCacheKindIR CompiledCacheKind = "ir"

// CompiledCacheEntry mengikat satu artefak compiled cache ke identitasnya.
type CompiledCacheEntry struct {
	File             string            `json:"file"`
	Kind             CompiledCacheKind `json:"kind"`
	IRVersion        int               `json:"ir_version"`
	GraphFingerprint string            `json:"graph_fingerprint"`
	Sha256           string            `json:"sha256"`
}

// CompiledCacheIndex adalah indeks compiled cache di dalam bundle.
type CompiledCacheIndex struct {
	Version   uint32               `json:"version"`
	IRVersion int                  `json:"ir_version"`
	Entries   []CompiledCacheEntry `json:"entries"`
}

// Validate memeriksa indeks aman dipakai: versi didukung, jumlah entri
// berbatas, nama berkas polos dan unik, jenis dikenal, serta identitas graf.
func (i CompiledCacheIndex) Validate() error {
	if i.Version != CompiledCacheIndexVersion {
		return fmt.Errorf("%w: compiled cache index version %d, supported %d", errs.ErrUnsupportedSerializationVersion, i.Version, CompiledCacheIndexVersion)
	}
	if i.IRVersion != compiler.IRVersion {
		return fmt.Errorf("%w: compiled cache ir version %d, supported %d", errs.ErrUnsupportedSerializationVersion, i.IRVersion, compiler.IRVersion)
	}
	if len(i.Entries) > maxCompiledCacheEntries {
		return fmt.Errorf("%w: compiled cache entries %d exceed limit %d", errs.ErrInvalidArgument, len(i.Entries), maxCompiledCacheEntries)
	}
	seen := make(map[string]struct{}, len(i.Entries))
	for _, e := range i.Entries {
		if err := validateCompiledCacheEntry(e); err != nil {
			return err
		}
		if _, dup := seen[e.File]; dup {
			return fmt.Errorf("%w: duplicate compiled cache file %q", errs.ErrInvalidArgument, e.File)
		}
		seen[e.File] = struct{}{}
	}
	return nil
}

func validateCompiledCacheEntry(e CompiledCacheEntry) error {
	if err := validateShardFileName(e.File); err != nil {
		return err
	}
	if e.Kind != CompiledCacheKindIR {
		return fmt.Errorf("%w: compiled cache kind %q is not supported", errs.ErrInvalidArgument, e.Kind)
	}
	if e.IRVersion != compiler.IRVersion {
		return fmt.Errorf("%w: compiled cache artifact ir version %d, supported %d", errs.ErrUnsupportedSerializationVersion, e.IRVersion, compiler.IRVersion)
	}
	if len(e.GraphFingerprint) == 0 || len(e.GraphFingerprint) > 128 || strings.ContainsAny(e.GraphFingerprint, "\x00\r\n") {
		return fmt.Errorf("%w: invalid graph fingerprint", errs.ErrInvalidArgument)
	}
	if err := validateSHA256Digest(e.Sha256); err != nil {
		return err
	}
	return nil
}

func validateSHA256Digest(digest string) error {
	const prefix = "sha256:"
	if !strings.HasPrefix(digest, prefix) {
		return fmt.Errorf("%w: digest %q must start with %q", errs.ErrInvalidArgument, digest, prefix)
	}
	hexPart := strings.TrimPrefix(digest, prefix)
	if len(hexPart) != sha256.Size*2 {
		return fmt.Errorf("%w: digest %q has wrong length", errs.ErrInvalidArgument, digest)
	}
	for _, r := range hexPart {
		if (r < '0' || r > '9') && (r < 'a' || r > 'f') {
			return fmt.Errorf("%w: digest %q must be lowercase hex", errs.ErrInvalidArgument, digest)
		}
	}
	return nil
}

// Alasan entri compiled cache diabaikan (himpunan stabil, token snake_case).
const (
	CompiledCacheReasonMissingArtifact     = "missing_artifact"
	CompiledCacheReasonChecksumMismatch    = "checksum_mismatch"
	CompiledCacheReasonInvalidIR           = "invalid_ir"
	CompiledCacheReasonIRVersionMismatch   = "ir_version_mismatch"
	CompiledCacheReasonFingerprintMismatch = "fingerprint_mismatch"
)

// CompiledCacheEntryStatus melaporkan hasil per entri: dimuat atau diabaikan
// beserta alasannya.
type CompiledCacheEntryStatus struct {
	File   string
	Loaded bool
	Reason string
}

// CompiledCache adalah hasil LoadCompiledCache: graf IR tervalidasi per berkas
// plus status setiap entri indeks.
type CompiledCache struct {
	Graphs   map[string]*compiler.Graph
	Statuses []CompiledCacheEntryStatus
}

// Loaded mengembalikan jumlah entri yang berhasil dimuat.
func (c *CompiledCache) Loaded() int {
	if c == nil {
		return 0
	}
	n := 0
	for _, s := range c.Statuses {
		if s.Loaded {
			n++
		}
	}
	return n
}

// WriteCompiledCache menulis graf ke <dir>/compiled/<nama>.ir beserta indeksnya.
// Nama kunci harus nama berkas polos; graf divalidasi dan diserialisasi dengan
// MarshalIR sebelum ditulis. Berkas lama yang tidak tereferensi indeks baru
// tidak dibaca lagi oleh LoadCompiledCache.
func WriteCompiledCache(dir string, graphs map[string]*compiler.Graph) error {
	if dir == "" {
		return fmt.Errorf("%w: empty model bundle directory", errs.ErrInvalidArgument)
	}
	if len(graphs) > maxCompiledCacheEntries {
		return fmt.Errorf("%w: compiled cache entries %d exceed limit %d", errs.ErrInvalidArgument, len(graphs), maxCompiledCacheEntries)
	}
	names := make([]string, 0, len(graphs))
	for name := range graphs {
		names = append(names, name)
	}
	sort.Strings(names)

	compiledDir := filepath.Join(dir, ModelBundleCompiledDir)
	if len(names) > 0 {
		if err := os.MkdirAll(compiledDir, 0o755); err != nil {
			return err
		}
	}
	index := CompiledCacheIndex{Version: CompiledCacheIndexVersion, IRVersion: compiler.IRVersion}
	for _, name := range names {
		g := graphs[name]
		if g == nil {
			return fmt.Errorf("%w: compiled graph %q is nil", errs.ErrInvalidArgument, name)
		}
		file := name + CompiledCacheArtifactSuffix
		if err := validateShardFileName(file); err != nil {
			return err
		}
		payload, err := g.MarshalIR()
		if err != nil {
			return fmt.Errorf("marshal compiled graph %q: %w", name, err)
		}
		if int64(len(payload)) > maxCompiledCacheArtifactBytes {
			return fmt.Errorf("%w: compiled graph %q exceeds %d bytes", errs.ErrResourceExhausted, name, maxCompiledCacheArtifactBytes)
		}
		fingerprint, err := g.Fingerprint()
		if err != nil {
			return fmt.Errorf("fingerprint compiled graph %q: %w", name, err)
		}
		sum := sha256.Sum256(payload)
		if err := os.WriteFile(filepath.Join(compiledDir, file), payload, 0o644); err != nil {
			return err
		}
		index.Entries = append(index.Entries, CompiledCacheEntry{
			File:             file,
			Kind:             CompiledCacheKindIR,
			IRVersion:        g.IRVersion(),
			GraphFingerprint: fingerprint,
			Sha256:           "sha256:" + hex.EncodeToString(sum[:]),
		})
	}
	encoded, err := json.MarshalIndent(index, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(compiledDir, ModelBundleCompiledIndexFile), encoded, 0o644)
}

// LoadCompiledCache memuat compiled cache dari bundle. Direktori/indeks yang
// tidak ada berarti bundle tanpa compiled cache (hasil kosong, bukan error).
// Indeks yang tidak valid ditolak; artefak per entri yang rusak atau tidak
// cocok dengan indeks diabaikan dengan alasan, tidak menggagalkan bundle.
func LoadCompiledCache(dir string) (*CompiledCache, error) {
	if dir == "" {
		return nil, fmt.Errorf("%w: empty model bundle directory", errs.ErrInvalidArgument)
	}
	cache := &CompiledCache{Graphs: map[string]*compiler.Graph{}}
	compiledDir := filepath.Join(dir, ModelBundleCompiledDir)
	data, err := readBoundedFile(filepath.Join(compiledDir, ModelBundleCompiledIndexFile), maxCompiledCacheIndexBytes)
	if err != nil {
		if os.IsNotExist(err) {
			return cache, nil
		}
		return nil, err
	}
	var index CompiledCacheIndex
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&index); err != nil {
		return nil, fmt.Errorf("%w: decode compiled cache index: %v", errs.ErrInvalidSerialization, err)
	}
	if dec.More() {
		return nil, fmt.Errorf("%w: compiled cache index has trailing data", errs.ErrInvalidSerialization)
	}
	if err := index.Validate(); err != nil {
		return nil, err
	}
	for _, e := range index.Entries {
		status := CompiledCacheEntryStatus{File: e.File}
		raw, err := readBoundedFile(filepath.Join(compiledDir, e.File), maxCompiledCacheArtifactBytes)
		if err != nil {
			status.Reason = CompiledCacheReasonMissingArtifact
			cache.Statuses = append(cache.Statuses, status)
			continue
		}
		sum := sha256.Sum256(raw)
		if "sha256:"+hex.EncodeToString(sum[:]) != e.Sha256 {
			status.Reason = CompiledCacheReasonChecksumMismatch
			cache.Statuses = append(cache.Statuses, status)
			continue
		}
		g, err := compiler.UnmarshalIR(raw)
		if err != nil {
			status.Reason = CompiledCacheReasonInvalidIR
			cache.Statuses = append(cache.Statuses, status)
			continue
		}
		if g.IRVersion() != e.IRVersion || e.IRVersion != compiler.IRVersion {
			status.Reason = CompiledCacheReasonIRVersionMismatch
			cache.Statuses = append(cache.Statuses, status)
			continue
		}
		fingerprint, err := g.Fingerprint()
		if err != nil {
			status.Reason = CompiledCacheReasonInvalidIR
			cache.Statuses = append(cache.Statuses, status)
			continue
		}
		if fingerprint != e.GraphFingerprint {
			status.Reason = CompiledCacheReasonFingerprintMismatch
			cache.Statuses = append(cache.Statuses, status)
			continue
		}
		status.Loaded = true
		cache.Graphs[e.File] = g
		cache.Statuses = append(cache.Statuses, status)
	}
	return cache, nil
}
