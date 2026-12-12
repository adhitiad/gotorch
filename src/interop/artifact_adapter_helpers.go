package interop

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"

	"github.com/adhitiad/gotorch/src/errs"
)

// statRegularFile melakukan Stat SEBELUM Open dan menolak direktori
// serta berkas non-reguler (FIFO/device). Membuka FIFO tanpa penulis
// di jalur lama (tanpa parameter ctx) menggantung selamanya dan tidak
// dapat dibatalkan; pola yang sama sudah dipakai artifact_detect.go
// dan readSafetensorsHeaderFile. Mengembalikan ukuran berkas.
func statRegularFile(path string) (int64, error) {
	info, err := os.Stat(path)
	if err != nil {
		return 0, artifactStatError("stat artifact file", err)
	}
	if info.IsDir() {
		return 0, fmt.Errorf("%w: artifact path is a directory", errs.ErrInvalidArgument)
	}
	if !info.Mode().IsRegular() {
		return 0, fmt.Errorf("%w: artifact path is not a regular file", errs.ErrInvalidArgument)
	}
	return info.Size(), nil
}

// writeBytesAtomically menulis data ke path secara atomik melalui
// berkas temp eksklusif (os.CreateTemp: O_CREATE|O_EXCL dengan nama
// acak di direktori yang sama) lalu Rename. Path temp terprediksi
// (path+".tmp") mengikuti symlink yang ditanam penyerang dan
// menimpa targetnya; dua writer konkuren juga saling menimpa temp
// yang sama. Kegagalan di titik mana pun membersihkan berkas temp.
func writeBytesAtomically(path string, data []byte) error {
	dir := filepath.Dir(path)
	tmpFile, err := os.CreateTemp(dir, ".gotorch-*.tmp")
	if err != nil {
		return fmt.Errorf("create atomic temp file: %w", err)
	}
	tmpPath := tmpFile.Name()
	cleanup := func() {
		_ = tmpFile.Close()
		_ = os.Remove(tmpPath)
	}
	// Mode berkas hasil: pertahankan mode berkas tujuan lama bila
	// ada; bila baru, ikuti 0666 &^ umask seperti os.WriteFile lama.
	// Chmod(0o644) paksa dulu mengabaikan umask (mis. 077) sehingga
	// berkas model di direktori bersama selalu world-readable
	// (regresi D1-4).
	mode := os.FileMode(0o666 &^ currentUmask())
	if info, err := os.Stat(path); err == nil {
		mode = info.Mode().Perm()
	}
	if err := tmpFile.Chmod(mode); err != nil {
		cleanup()
		return fmt.Errorf("chmod atomic temp file: %w", err)
	}
	if _, err := tmpFile.Write(data); err != nil {
		cleanup()
		return fmt.Errorf("write atomic temp file: %w", err)
	}
	if err := tmpFile.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return fmt.Errorf("close atomic temp file: %w", err)
	}
	if err := os.Rename(tmpPath, path); err != nil {
		_ = os.Remove(tmpPath)
		return fmt.Errorf("rename atomic temp file: %w", err)
	}
	return nil
}

// contextReader memeriksa ctx sebelum setiap Read, sehingga operasi
// baca panjang yang kooperatif (dekompresi NPZ, hashing payload raw)
// berhenti pada potongan berikutnya setelah pembatalan. Ini bukan
// preemption: satu Read yang sedang berjalan di lapisan bawah tetap
// berjalan sampai selesai.
type contextReader struct {
	ctx context.Context
	r   io.Reader
}

func (c *contextReader) Read(p []byte) (int, error) {
	if c.ctx != nil {
		if err := c.ctx.Err(); err != nil {
			return 0, err
		}
	}
	return c.r.Read(p)
}

// validateArtifactAdapterLocator memeriksa locator terhadap satu format
// adapter. Override yang berbeda tidak pernah mengalahkan identitas
// adapter yang dipilih registry; ia dilaporkan sebagai diagnostik ambigu
// yang aman dibagikan.
func validateArtifactAdapterLocator(locator ArtifactLocator, format ArtifactFormatID) error {
	if err := locator.Validate(); err != nil {
		return err
	}
	if locator.FormatOverride != "" && locator.FormatOverride != format {
		return newArtifactDiagnosticError(ArtifactDiagnosticAmbiguousFormat, locator.FormatOverride, 0, "locator override %s does not match %s adapter format", locator.FormatOverride, format)
	}
	return nil
}

func artifactSingleFileInspectionID(format ArtifactFormatID, base string, size int64, itemCount int) string {
	candidate := string(format) + ":" + base
	if err := validateArtifactIdentifier(candidate, DefaultArtifactContractLimits().MaxStringBytes, "artifact_id"); err == nil {
		return candidate
	}
	return fmt.Sprintf("%s:unnamed-%d-bytes-%d-items", format, size, itemCount)
}

// buildArtifactSingleFileInspection membentuk ArtifactInspection untuk
// adapter satu berkas. TensorManifest boleh nil untuk format yang
// payload internalnya bukan rentang byte berkas langsung (native dan
// ONNX); manifest artefak selalu divalidasi dengan batas efektif
// adapter sebelum diterbitkan.
func buildArtifactSingleFileInspection(
	format ArtifactFormatID,
	kind ArtifactKind,
	version int64,
	evidence ArtifactDetectionEvidence,
	base string,
	size int64,
	role ArtifactFileRole,
	itemCount int,
	tensorManifest *CanonicalTensorManifest,
	limits ArtifactContractLimits,
	capabilities ArtifactCapabilities,
) (ArtifactInspection, error) {
	fileEntry := ArtifactFile{Name: base, Role: role, SizeBytes: size}
	if err := fileEntry.Validate(limits); err != nil {
		return ArtifactInspection{}, err
	}
	manifest := ArtifactManifest{
		SchemaVersion: ArtifactSchemaVersion,
		ArtifactID:    artifactSingleFileInspectionID(format, base, size, itemCount),
		Kind:          kind,
		Format:        format,
		FormatVersion: strconv.FormatInt(version, 10),
		Files:         []ArtifactFile{fileEntry},
	}
	if err := manifest.Validate(limits); err != nil {
		return ArtifactInspection{}, err
	}
	if tensorManifest != nil {
		if err := tensorManifest.Validate(limits); err != nil {
			return ArtifactInspection{}, err
		}
	}
	return ArtifactInspection{
		Detection: ArtifactDetection{
			Kind:     kind,
			Format:   format,
			Version:  version,
			Evidence: evidence,
			Size:     size,
		},
		Manifest:       manifest,
		TensorManifest: tensorManifest,
		Capabilities:   capabilities,
	}, nil
}

// artifactAdapterParserError memetakan kegagalan parser format ke
// diagnostik kontrak yang stabil. Resource limit dan konteks dibatalkan
// dipertahankan apa adanya supaya errors.Is/As tetap bekerja; pesan
// diagnostik tidak pernah menyalin path lokal, isi berkas, atau teks
// parser yang dapat memuat nilai tak tepercaya.
func artifactAdapterParserError(format ArtifactFormatID, version int64, err error) error {
	if err == nil {
		return nil
	}
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return err
	}
	if IsResourceLimit(err) {
		return err
	}
	code := ArtifactDiagnosticMalformed
	switch {
	case errors.Is(err, errs.ErrUnsupportedSerializationVersion):
		code = ArtifactDiagnosticUnsupportedVersion
	case errors.Is(err, errs.ErrUnsupportedOperation):
		code = ArtifactDiagnosticUnsupportedFormat
	case errors.Is(err, errs.ErrInvalidSerialization), errors.Is(err, ErrIntegrityMismatch),
		errors.Is(err, errs.ErrInvalidArgument):
		code = ArtifactDiagnosticMalformed
	default:
		var pathErr *fs.PathError
		if errors.As(err, &pathErr) {
			return artifactStatError("artifact file access", err)
		}
		return err
	}
	return newArtifactDiagnosticError(code, format, version, "artifact parser rejected the input")
}

// artifactStatError menyanitasi error stat/open berkas: pesan tidak
// pernah memuat path lokal (PathError asli dibuang), sementara sentinel
// fs.ErrNotExist/fs.ErrPermission tetap dapat dideteksi errors.Is.
func artifactStatError(what string, err error) error {
	switch {
	case errors.Is(err, fs.ErrNotExist):
		return fmt.Errorf("%s: %w", what, fs.ErrNotExist)
	case errors.Is(err, fs.ErrPermission):
		return fmt.Errorf("%s: %w", what, fs.ErrPermission)
	default:
		return fmt.Errorf("%s failed", what)
	}
}

func validateArtifactShapeBudget(name string, dims []int64, limits ArtifactContractLimits, allowUnknown bool) error {
	if len(dims) > limits.MaxRank {
		return &ResourceLimitError{Limit: "artifact_tensor_rank", Actual: int64(len(dims)), Allowed: int64(limits.MaxRank)}
	}
	for _, dim := range dims {
		if dim < 0 {
			if !allowUnknown {
				return fmt.Errorf("%w: artifact tensor %q has a negative dimension", errs.ErrInvalidArgument, name)
			}
			continue
		}
		if dim > limits.MaxDimension {
			return &ResourceLimitError{Limit: "artifact_tensor_dimension", Actual: dim, Allowed: limits.MaxDimension}
		}
	}
	productDims := make([]int64, len(dims))
	copy(productDims, dims)
	if allowUnknown {
		for i, dim := range productDims {
			if dim < 0 {
				productDims[i] = 1
			}
		}
	}
	numel, err := canonicalArtifactCheckedNumel(productDims)
	if err != nil {
		return err
	}
	if !allowUnknown && numel > limits.MaxElements {
		return &ResourceLimitError{Limit: "artifact_tensor_elements", Actual: numel, Allowed: limits.MaxElements}
	}
	if allowUnknown {
		hasUnknown := false
		for _, dim := range dims {
			if dim < 0 {
				hasUnknown = true
				break
			}
		}
		if !hasUnknown && numel > limits.MaxElements {
			return &ResourceLimitError{Limit: "artifact_tensor_elements", Actual: numel, Allowed: limits.MaxElements}
		}
	}
	return nil
}

func artifactMetadataMapBytes(metadata map[string]string) (int64, error) {
	var total int64
	for key, value := range metadata {
		next, err := checkedArtifactAdd(total, int64(len(key)+len(value)))
		if err != nil {
			return 0, err
		}
		total = next
	}
	return total, nil
}

func enforceArtifactMetadataBudget(total int64, limits ArtifactContractLimits, limitName string) error {
	if total > limits.MaxMetadataBytes {
		return &ResourceLimitError{Limit: limitName, Actual: total, Allowed: limits.MaxMetadataBytes}
	}
	return nil
}
