// Package interop menyediakan pemuatan tensor data eksternal ONNX yang
// terikat untuk TASK_14 (P18). File ini mengimplementasikan resolusi path
// yang aman (tanpa absolute path, traversal, atau symlink escape),
// pembacaan payload terikat, dan verifikasi checksum SHA-256 opsional.
//
// Model ONNX, metadata-nya, dan berkas eksternal yang dirujuk semuanya
// diperlakukan sebagai data tidak terpercaya. Setiap pemeriksaan ukuran
// dan kontainmen dilakukan sebelum alokasi payload.
package interop

import (
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// parseStringStringEntry mengurai satu entri StringStringEntryProto
// (field 1 = key, field 2 = value) dari pesan external_data TensorProto.
func parseStringStringEntry(r *pbReader) (string, string, error) {
	var key, value string
	var seenKey, seenValue bool
	for r.pos < len(r.data) {
		field, wire, err := r.tag()
		if err != nil {
			return "", "", err
		}
		switch field {
		case 1:
			if seenKey {
				return "", "", fmt.Errorf("%w: duplicate external_data key field", errs.ErrInvalidSerialization)
			}
			key, err = readStringField(r, wire, r.limits.MaxStringBytes, "external_data key")
			seenKey = err == nil
		case 2:
			if seenValue {
				return "", "", fmt.Errorf("%w: duplicate external_data value field", errs.ErrInvalidSerialization)
			}
			value, err = readStringField(r, wire, r.limits.MaxStringBytes, "external_data value")
			seenValue = err == nil
		default:
			err = r.skip(wire)
		}
		if err != nil {
			return "", "", err
		}
	}
	if !seenKey {
		return "", "", fmt.Errorf("%w: external_data entry without key", errs.ErrInvalidSerialization)
	}
	return key, value, nil
}

// parseExternalDecimal mengurai nilai desimal non-negatif dari entri
// external_data (kunci "offset" atau "length").
func parseExternalDecimal(raw, key string) (int64, error) {
	if raw == "" {
		return 0, fmt.Errorf("%w: external_data %s is empty", errs.ErrInvalidSerialization, key)
	}
	value, err := strconv.ParseInt(raw, 10, 64)
	if err != nil {
		return 0, fmt.Errorf("%w: external_data %s %q is not a decimal integer", errs.ErrInvalidSerialization, key, raw)
	}
	if value < 0 {
		return 0, fmt.Errorf("%w: external_data %s must not be negative", errs.ErrInvalidSerialization, key)
	}
	return value, nil
}

// resolveONNXExternalPath menyelesaikan lokasi tensor eksternal terhadap
// direktori basis dengan jaminan kontainmen. Path absolut, volume,
// segmen "..", dan symlink yang keluar dari direktori basis (atau
// evaluasinya) ditolak.
func resolveONNXExternalPath(baseDir, location string) (string, error) {
	if strings.TrimSpace(location) == "" {
		return "", fmt.Errorf("%w: external_data location is required", errs.ErrInvalidSerialization)
	}
	if filepath.IsAbs(location) || filepath.VolumeName(location) != "" {
		return "", fmt.Errorf("%w: external_data location %q must be relative", errs.ErrInvalidArgument, location)
	}
	// Tolak segmen ".." pada kedua separator, bahkan sebelum pembersihan.
	for _, seg := range strings.FieldsFunc(location, func(r rune) bool { return r == '/' || r == '\\' }) {
		if seg == ".." {
			return "", fmt.Errorf("%w: external_data location %q escapes the model directory", errs.ErrInvalidArgument, location)
		}
	}
	cleaned := filepath.Clean(location)
	if cleaned == "." || cleaned == ".." || strings.HasPrefix(cleaned, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("%w: external_data location %q escapes the model directory", errs.ErrInvalidArgument, location)
	}
	baseAbs, err := filepath.Abs(baseDir)
	if err != nil {
		return "", fmt.Errorf("resolve external base dir: %w", err)
	}
	joined := filepath.Join(baseAbs, cleaned)
	if !pathWithinDir(baseAbs, joined) {
		return "", fmt.Errorf("%w: external_data location %q escapes the model directory", errs.ErrInvalidArgument, location)
	}
	// Evaluasi symlink bila target (atau induknya) ada, lalu periksa ulang
	// kontainmen terhadap direktori basis yang telah dievaluasi.
	if resolvedBase, err := filepath.EvalSymlinks(baseAbs); err == nil {
		baseAbs = resolvedBase
		if resolvedJoined, err := filepath.EvalSymlinks(joined); err == nil {
			joined = resolvedJoined
		}
		if !pathWithinDir(baseAbs, joined) {
			return "", fmt.Errorf("%w: external_data location %q escapes the model directory via symlink", errs.ErrInvalidArgument, location)
		}
	}
	return joined, nil
}

func pathWithinDir(dir, path string) bool {
	if path == dir {
		return true
	}
	prefix := dir
	if !strings.HasSuffix(prefix, string(filepath.Separator)) {
		prefix += string(filepath.Separator)
	}
	return strings.HasPrefix(path, prefix)
}

// readONNXExternalBytes membaca tepat length byte pada offset dari path
// yang telah diresolusi, dengan batas total yang ditegakkan pemanggil.
func readONNXExternalBytes(path string, offset, length int64) ([]byte, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open external tensor %q: %w", path, err)
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return nil, fmt.Errorf("stat external tensor %q: %w", path, err)
	}
	if info.IsDir() {
		return nil, fmt.Errorf("%w: external tensor %q is a directory", errs.ErrInvalidSerialization, path)
	}
	if offset < 0 || length < 0 || offset > info.Size() || length > info.Size()-offset {
		return nil, fmt.Errorf("%w: external tensor range [%d,+%d) exceeds file size %d", errs.ErrInvalidSerialization, offset, length, info.Size())
	}
	data := make([]byte, length)
	if length > 0 {
		if _, err := file.ReadAt(data, offset); err != nil {
			return nil, fmt.Errorf("read external tensor %q: %w", path, err)
		}
	}
	return data, nil
}

// verifyONNXExternalChecksum memverifikasi checksum opsional pada entri
// external_data. Hanya "sha256:<hex>" dan hex SHA-256 polos yang didukung;
// skema lain ditolak secara eksplisit. Perbandingan dilakukan waktu-konstan.
func verifyONNXExternalChecksum(checksum string, data []byte) error {
	if checksum == "" {
		return nil
	}
	hexDigest := checksum
	if idx := strings.IndexByte(checksum, ':'); idx >= 0 {
		scheme := strings.ToLower(strings.TrimSpace(checksum[:idx]))
		if scheme != "sha256" {
			return fmt.Errorf("%w: external_data checksum scheme %q is not supported (want sha256)", errs.ErrUnsupportedOperation, scheme)
		}
		hexDigest = checksum[idx+1:]
	}
	hexDigest = strings.ToLower(strings.TrimSpace(hexDigest))
	want, err := hex.DecodeString(hexDigest)
	if err != nil {
		return fmt.Errorf("%w: external_data checksum is not valid hex", errs.ErrInvalidSerialization)
	}
	sum := sha256.Sum256(data)
	if len(want) != len(sum) || subtle.ConstantTimeCompare(want, sum[:]) != 1 {
		return fmt.Errorf("%w: external_data checksum mismatch", ErrIntegrityMismatch)
	}
	return nil
}
