package interop

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
)

// RawTensorArtifactAdapter adalah adapter storage TASK_39 T39.3 untuk
// payload tensor raw yang hanya dapat dibuka lewat manifest JSON
// berversi eksplisit (lihat RawTensorManifest). Payload diakses lewat
// handle storage TASK_15 (storage.OpenReadOnlyStorage: mmap dengan
// fallback file ReadAt), dan ReadTensor menyalin rentang tensor yang
// sudah terverifikasi checksum-nya menjadi tensor owned pemanggil,
// sehingga tidak ada tensor borrowed yang hidup melampaui handle.
//
// Open memverifikasi ukuran dan SHA-256 penuh setiap berkas payload
// sebelum handle diterbitkan (integritas sebelum publikasi, T39.4);
// Inspect hanya memvalidasi struktur manifest dan stat berkas.
type RawTensorArtifactAdapter struct {
	contract ArtifactContractLimits
}

// NewRawTensorArtifactAdapter membuat adapter raw dengan budget
// kontrak eksplisit. Raw tidak terkompresi; budget dekompresi wajib nol.
func NewRawTensorArtifactAdapter(contractLimits ArtifactContractLimits) (*RawTensorArtifactAdapter, error) {
	if err := contractLimits.Validate(); err != nil {
		return nil, err
	}
	if contractLimits.MaxDecompressedBytes != 0 {
		return nil, fmt.Errorf("%w: raw tensor artifact adapter does not decompress; decompressed-byte budget must be zero", errs.ErrInvalidArgument)
	}
	return &RawTensorArtifactAdapter{contract: contractLimits}, nil
}

// NewDefaultRawTensorArtifactAdapter membuat adapter raw default.
func NewDefaultRawTensorArtifactAdapter() (*RawTensorArtifactAdapter, error) {
	return NewRawTensorArtifactAdapter(DefaultArtifactContractLimits())
}

// Format mengembalikan format adapter.
func (a *RawTensorArtifactAdapter) Format() ArtifactFormatID { return ArtifactFormatRawManifest }

// Kind mengembalikan jenis taksonomi adapter.
func (a *RawTensorArtifactAdapter) Kind() ArtifactKind { return ArtifactKindStorage }

// VersionRange mengembalikan versi skema manifest raw yang diterima.
func (a *RawTensorArtifactAdapter) VersionRange() ArtifactVersionRange {
	return ArtifactVersionRange{Min: 1, Max: 1}
}

// Capabilities melaporkan kemampuan sebenarnya adapter raw.
func (a *RawTensorArtifactAdapter) Capabilities() ArtifactCapabilities {
	return ArtifactCapabilities{
		ArtifactReadable: true,
		TensorReadable:   true,
		LoadingMode:      ArtifactLoadingOnDemand,
	}
}

// Limits melaporkan budget efektif adapter ini.
func (a *RawTensorArtifactAdapter) Limits() ArtifactContractLimits { return a.contract }

// AdapterStatus melaporkan status kompatibilitas adapter raw.
func (a *RawTensorArtifactAdapter) AdapterStatus() ArtifactAdapterStatus {
	return declaredArtifactAdapterStatus(a, StatusExperimental, []string{
		"src/interop/artifact_conformance_test.go:TestArtifactAdapterConformance",
		"src/interop/artifact_raw_test.go:TestRawManifestAdapterInspectOpenReadAndLifecycle",
		"src/interop/artifact_raw_manifest.go:ParseRawTensorManifest",
	})
}

type rawParsedManifest struct {
	manifest   *RawTensorManifest
	canonical  CanonicalTensorManifest
	inspection ArtifactInspection
	dir        string
	size       int64
}

func (a *RawTensorArtifactAdapter) parseRawManifest(ctx context.Context, locator ArtifactLocator) (*rawParsedManifest, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := validateArtifactAdapterLocator(locator, ArtifactFormatRawManifest); err != nil {
		return nil, err
	}
	info, err := os.Stat(locator.Path)
	if err != nil {
		return nil, artifactStatError("stat raw tensor manifest", err)
	}
	if info.IsDir() {
		return nil, fmt.Errorf("%w: artifact path is a directory", errs.ErrInvalidArgument)
	}
	if !info.Mode().IsRegular() {
		return nil, fmt.Errorf("%w: artifact path is not a regular file", errs.ErrInvalidArgument)
	}
	if info.Size() > a.contract.MaxManifestBytes {
		return nil, &ResourceLimitError{Limit: "raw_manifest_bytes", Actual: info.Size(), Allowed: a.contract.MaxManifestBytes}
	}
	file, err := os.Open(locator.Path)
	if err != nil {
		return nil, artifactStatError("open raw tensor manifest", err)
	}
	data, err := io.ReadAll(io.LimitReader(file, a.contract.MaxManifestBytes+1))
	_ = file.Close()
	if err != nil {
		return nil, fmt.Errorf("%w: reading raw tensor manifest failed", errs.ErrInvalidState)
	}
	if int64(len(data)) > a.contract.MaxManifestBytes {
		return nil, &ResourceLimitError{Limit: "raw_manifest_bytes", Actual: int64(len(data)), Allowed: a.contract.MaxManifestBytes}
	}
	manifest, err := ParseRawTensorManifest(data, a.contract)
	if err != nil {
		if errors.Is(err, context.Canceled) || IsResourceLimit(err) {
			return nil, err
		}
		return nil, artifactAdapterParserError(ArtifactFormatRawManifest, int64(RawTensorManifestSchemaVersion), err)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	base := filepath.Base(locator.Path)
	artifactID := artifactSingleFileInspectionID(ArtifactFormatRawManifest, base, info.Size(), len(manifest.Tensors))
	canonical, err := manifest.buildCanonical(a.contract, artifactID)
	if err != nil {
		return nil, err
	}
	manifestFiles := append([]ArtifactFile(nil), canonical.Files...)
	artifactManifest := ArtifactManifest{
		SchemaVersion: ArtifactSchemaVersion,
		ArtifactID:    artifactID,
		Kind:          ArtifactKindStorage,
		Format:        ArtifactFormatRawManifest,
		FormatVersion: fmt.Sprintf("%d", RawTensorManifestSchemaVersion),
		Files:         manifestFiles,
	}
	if err := artifactManifest.Validate(a.contract); err != nil {
		return nil, err
	}
	inspection := ArtifactInspection{
		Detection: ArtifactDetection{
			Kind:     ArtifactKindStorage,
			Format:   ArtifactFormatRawManifest,
			Version:  int64(RawTensorManifestSchemaVersion),
			Evidence: ArtifactEvidenceContent,
			Size:     info.Size(),
		},
		Manifest:       artifactManifest,
		TensorManifest: &canonical,
		Capabilities:   a.Capabilities(),
	}
	absPath, err := filepath.Abs(locator.Path)
	if err != nil {
		return nil, artifactStatError("resolve raw tensor manifest", err)
	}
	return &rawParsedManifest{
		manifest: manifest, canonical: canonical, inspection: inspection,
		dir: filepath.Dir(absPath), size: info.Size(),
	}, nil
}

// resolveContainedFile menyelesaikan nama berkas polos di dalam
// direktori basis, termasuk penolakan symlink yang keluar dari
// direktori itu setelah resolusi (pola yang sama dengan
// storage.ShardManifest.Validate TASK_15). Dipakai bersama loader
// shard SafeTensors dan adapter raw.
func resolveContainedFile(dir string, name string) (string, error) {
	realDir, err := filepath.EvalSymlinks(dir)
	if err != nil {
		return "", artifactStatError("resolve artifact directory", err)
	}
	joined := filepath.Join(dir, name)
	realJoined, err := filepath.EvalSymlinks(joined)
	if err != nil {
		return "", artifactStatError("resolve artifact file", err)
	}
	rel, err := filepath.Rel(realDir, realJoined)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("%w: artifact file %q escapes its base directory", errs.ErrInvalidArgument, name)
	}
	return realJoined, nil
}

func (p *rawParsedManifest) statPayloads() (map[string]string, error) {
	paths := make(map[string]string, len(p.manifest.Files))
	for _, file := range p.manifest.Files {
		resolved, err := resolveContainedFile(p.dir, file.Name)
		if err != nil {
			return nil, err
		}
		info, err := os.Stat(resolved)
		if err != nil {
			return nil, artifactStatError("stat raw tensor payload", err)
		}
		if info.IsDir() || !info.Mode().IsRegular() {
			return nil, fmt.Errorf("%w: raw tensor payload %q is not a regular file", errs.ErrInvalidArgument, file.Name)
		}
		if info.Size() != file.SizeBytes {
			return nil, fmt.Errorf("%w: raw tensor payload %q size does not match manifest", errs.ErrInvalidSerialization, file.Name)
		}
		paths[file.Name] = resolved
	}
	return paths, nil
}

// Inspect memvalidasi manifest dan keberadaan/ukuran berkas payload
// tanpa memverifikasi checksum payload penuh.
func (a *RawTensorArtifactAdapter) Inspect(ctx context.Context, locator ArtifactLocator) (ArtifactInspection, error) {
	parsed, err := a.parseRawManifest(ctx, locator)
	if err != nil {
		return ArtifactInspection{}, err
	}
	if _, err := parsed.statPayloads(); err != nil {
		return ArtifactInspection{}, err
	}
	if err := ctx.Err(); err != nil {
		return ArtifactInspection{}, err
	}
	return parsed.inspection, nil
}

type rawFileSource struct {
	name    string
	storage storage.Storage
}

// Open memvalidasi manifest, memverifikasi SHA-256 penuh setiap
// berkas payload, lalu membuka handle storage TASK_15 per berkas.
// Kegagalan pada berkas mana pun me-rollback semua handle yang sudah
// dibuka dan tidak menerbitkan handle parsial.
func (a *RawTensorArtifactAdapter) Open(ctx context.Context, locator ArtifactLocator) (ArtifactHandle, error) {
	parsed, err := a.parseRawManifest(ctx, locator)
	if err != nil {
		return nil, err
	}
	paths, err := parsed.statPayloads()
	if err != nil {
		return nil, err
	}
	sources := make(map[string]*rawFileSource, len(parsed.manifest.Files))
	rollback := func() {
		for _, source := range sources {
			_ = source.storage.Release()
		}
	}
	for _, file := range parsed.manifest.Files {
		if err := ctx.Err(); err != nil {
			rollback()
			return nil, err
		}
		resolved := paths[file.Name]
		if err := verifyRawFileSHA256(ctx, resolved, file.SizeBytes, file.SHA256); err != nil {
			rollback()
			return nil, err
		}
		handle, err := storage.OpenReadOnlyStorage(ctx, resolved, true)
		if err != nil {
			rollback()
			return nil, fmt.Errorf("%w: opening raw tensor payload storage failed", errs.ErrInvalidState)
		}
		if handle.Size() != file.SizeBytes {
			_ = handle.Release()
			rollback()
			return nil, fmt.Errorf("%w: raw tensor payload %q size changed while opening", errs.ErrInvalidState, file.Name)
		}
		sources[file.Name] = &rawFileSource{name: file.Name, storage: handle}
	}
	if err := ctx.Err(); err != nil {
		rollback()
		return nil, err
	}
	tensors := make(map[string]*rawTensorEntry, len(parsed.manifest.Tensors))
	for _, spec := range parsed.manifest.Tensors {
		specCopy := spec
		target, _ := canonicalDTypeFromToken(spec.DType)
		var order binary.ByteOrder = binary.LittleEndian
		if spec.ByteOrder == "big" {
			order = binary.BigEndian
		}
		tensors[spec.Name] = &rawTensorEntry{spec: &specCopy, dtype: target, order: order}
	}
	return &rawArtifactHandle{inspection: parsed.inspection, sources: sources, tensors: tensors}, nil
}

func verifyRawFileSHA256(ctx context.Context, path string, declaredSize int64, declaredDigest string) error {
	file, err := os.Open(path)
	if err != nil {
		return artifactStatError("open raw tensor payload", err)
	}
	defer file.Close()
	hash := sha256.New()
	// contextReader memeriksa ctx per potongan (32 KiB bawaan io.Copy),
	// sehingga cancel di tengah hashing berkas besar berhenti cepat.
	copied, err := io.Copy(hash, io.LimitReader(&contextReader{ctx: ctx, r: file}, declaredSize+1))
	if err != nil {
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			return err
		}
		return fmt.Errorf("%w: reading raw tensor payload failed", errs.ErrInvalidState)
	}
	if copied != declaredSize {
		return fmt.Errorf("%w: raw tensor payload size changed while hashing", errs.ErrInvalidState)
	}
	got := hex.EncodeToString(hash.Sum(nil))
	if got != rawDigestHex(declaredDigest) {
		return fmt.Errorf("%w: raw tensor payload sha256 mismatch", ErrIntegrityMismatch)
	}
	return nil
}
