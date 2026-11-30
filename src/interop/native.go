package interop

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/adhitiad/gotorch/src/errs"
)

// ErrIntegrityMismatch menandakan digest native tidak cocok dengan isi file.
var ErrIntegrityMismatch = errors.New("gotorch interop: integrity mismatch")

const (
	nativeVersion     uint32 = 1
	nativeMagicBytes         = 8
	nativePrefixBytes        = nativeMagicBytes + 4 + 4 + sha256.Size
	maxNativeInt64           = int64(^uint64(0) >> 1)
)

var nativeMagic = [nativeMagicBytes]byte{'G', 'O', 'T', 'M', 'O', 'D', 'E', 'L'}

// NativeKind mengidentifikasi payload yang dibungkus kontainer native.
type NativeKind string

const (
	// NativeKindState adalah payload nn.StateDict.
	NativeKindState NativeKind = "nn.StateDict"
	// NativeKindCheckpoint adalah payload training.Checkpoint.
	NativeKindCheckpoint NativeKind = "training.Checkpoint"
)

// Validate memeriksa apakah jenis payload dikenal.
func (k NativeKind) Validate() error {
	switch k {
	case NativeKindState, NativeKindCheckpoint:
		return nil
	default:
		return fmt.Errorf("%w: native kind %q", errs.ErrInvalidArgument, string(k))
	}
}

// NativeLimits membatasi alokasi saat menulis dan membaca kontainer native.
type NativeLimits struct {
	MaxFileBytes       int64 `json:"max_file_bytes"`
	MaxHeaderBytes     int64 `json:"max_header_bytes"`
	MaxPayloadBytes    int64 `json:"max_payload_bytes"`
	MaxMetadataEntries int   `json:"max_metadata_entries"`
	MaxStringBytes     int   `json:"max_string_bytes"`
}

// DefaultNativeLimits mengembalikan batas konservatif untuk file lokal.
func DefaultNativeLimits() NativeLimits {
	return NativeLimits{
		MaxFileBytes:       1 << 30,
		MaxHeaderBytes:     1 << 20,
		MaxPayloadBytes:    1 << 30,
		MaxMetadataEntries: 1024,
		MaxStringBytes:     4096,
	}
}

// Validate memeriksa konsistensi batas native.
func (l NativeLimits) Validate() error {
	if l.MaxFileBytes <= 0 || l.MaxHeaderBytes <= 0 || l.MaxPayloadBytes <= 0 {
		return fmt.Errorf("%w: native size limits must be positive", errs.ErrInvalidArgument)
	}
	if l.MaxMetadataEntries <= 0 || l.MaxStringBytes <= 0 {
		return fmt.Errorf("%w: native metadata limits must be positive", errs.ErrInvalidArgument)
	}
	if l.MaxHeaderBytes > l.MaxFileBytes || l.MaxPayloadBytes > l.MaxFileBytes {
		return fmt.Errorf("%w: native component limit must not exceed file limit", errs.ErrInvalidArgument)
	}
	return nil
}

// NativeFile adalah kontainer native yang sudah divalidasi. Header dan payload
// disimpan sebagai salinan sendiri.
type NativeFile struct {
	Version        uint32
	Kind           NativeKind
	PayloadVersion uint32
	Metadata       map[string]string

	header        []byte
	headerDigest  [sha256.Size]byte
	payloadDigest [sha256.Size]byte
	payload       []byte
}

type nativeHeader struct {
	Kind           string            `json:"kind"`
	PayloadVersion uint32            `json:"payload_version"`
	PayloadBytes   uint64            `json:"payload_bytes"`
	PayloadSHA256  string            `json:"payload_sha256"`
	Metadata       map[string]string `json:"metadata,omitempty"`
}

// MarshalNative membungkus payload dengan header berversi dan digest SHA-256.
func MarshalNative(kind NativeKind, payloadVersion uint32, payload []byte, metadata map[string]string, limits NativeLimits) ([]byte, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	if err := kind.Validate(); err != nil {
		return nil, err
	}
	if payloadVersion == 0 {
		return nil, fmt.Errorf("%w: payload version must be positive", errs.ErrInvalidArgument)
	}
	if int64(len(payload)) > limits.MaxPayloadBytes {
		return nil, &ResourceLimitError{
			Limit: "native_payload_bytes", Actual: int64(len(payload)), Allowed: limits.MaxPayloadBytes,
		}
	}
	header, err := buildNativeHeader(kind, payloadVersion, payload, metadata, limits)
	if err != nil {
		return nil, err
	}
	total, err := nativeTotalSize(int64(len(header)), int64(len(payload)))
	if err != nil {
		return nil, err
	}
	if int64(len(header)) > limits.MaxHeaderBytes {
		return nil, &ResourceLimitError{
			Limit: "native_header_bytes", Actual: int64(len(header)), Allowed: limits.MaxHeaderBytes,
		}
	}
	if total > limits.MaxFileBytes {
		return nil, &ResourceLimitError{
			Limit: "native_file_bytes", Actual: total, Allowed: limits.MaxFileBytes,
		}
	}

	headerDigest := sha256.Sum256(header)
	result := make([]byte, 0, total)
	result = append(result, nativeMagic[:]...)
	result = appendNativeU32(result, nativeVersion)
	result = appendNativeU32(result, uint32(len(header)))
	result = append(result, headerDigest[:]...)
	result = append(result, header...)
	result = append(result, payload...)
	return result, nil
}

// ParseNative memvalidasi magic, versi, header, panjang payload dan digest.
func ParseNative(data []byte, limits NativeLimits) (*NativeFile, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	if int64(len(data)) > limits.MaxFileBytes {
		return nil, &ResourceLimitError{
			Limit: "native_file_bytes", Actual: int64(len(data)), Allowed: limits.MaxFileBytes,
		}
	}
	if len(data) < nativePrefixBytes {
		return nil, fmt.Errorf("%w: native header prefix is truncated", errs.ErrInvalidSerialization)
	}
	if !bytes.Equal(data[:nativeMagicBytes], nativeMagic[:]) {
		return nil, fmt.Errorf("%w: invalid native magic", errs.ErrInvalidSerialization)
	}
	version := binary.LittleEndian.Uint32(data[nativeMagicBytes : nativeMagicBytes+4])
	if version != nativeVersion {
		return nil, fmt.Errorf("%w: native container version %d, want %d", errs.ErrUnsupportedSerializationVersion, version, nativeVersion)
	}
	headerLength := uint64(binary.LittleEndian.Uint32(data[nativeMagicBytes+4 : nativeMagicBytes+8]))
	if headerLength > uint64(limits.MaxHeaderBytes) {
		return nil, &ResourceLimitError{
			Limit: "native_header_bytes", Actual: int64(headerLength), Allowed: limits.MaxHeaderBytes,
		}
	}
	if headerLength > uint64(len(data)-nativePrefixBytes) {
		return nil, fmt.Errorf("%w: native header is truncated", errs.ErrInvalidSerialization)
	}
	headerEnd := nativePrefixBytes + int(headerLength)
	header := data[nativePrefixBytes:headerEnd]
	wantHeaderDigest := data[nativeMagicBytes+4+4 : nativePrefixBytes]
	computedHeaderDigest := sha256.Sum256(header)
	if !bytes.Equal(wantHeaderDigest, computedHeaderDigest[:]) {
		return nil, fmt.Errorf("%w: native header digest", ErrIntegrityMismatch)
	}

	parsed, err := decodeNativeHeader(header, limits)
	if err != nil {
		return nil, err
	}
	payload := data[headerEnd:]
	if parsed.PayloadBytes > uint64(limits.MaxPayloadBytes) {
		return nil, &ResourceLimitError{
			Limit: "native_payload_bytes", Actual: int64(parsed.PayloadBytes), Allowed: limits.MaxPayloadBytes,
		}
	}
	if parsed.PayloadBytes != uint64(len(payload)) {
		return nil, fmt.Errorf("%w: native payload is %d bytes, header declares %d", errs.ErrInvalidSerialization, len(payload), parsed.PayloadBytes)
	}
	wantPayloadDigest, err := hex.DecodeString(parsed.PayloadSHA256)
	if err != nil || len(wantPayloadDigest) != sha256.Size {
		return nil, fmt.Errorf("%w: native payload digest is not a SHA-256 hex string", errs.ErrInvalidSerialization)
	}
	computedPayloadDigest := sha256.Sum256(payload)
	if !bytes.Equal(wantPayloadDigest, computedPayloadDigest[:]) {
		return nil, fmt.Errorf("%w: native payload digest", ErrIntegrityMismatch)
	}

	return &NativeFile{
		Version:        version,
		Kind:           NativeKind(parsed.Kind),
		PayloadVersion: parsed.PayloadVersion,
		Metadata:       copyNativeMetadata(parsed.Metadata),
		header:         append([]byte(nil), header...),
		headerDigest:   computedHeaderDigest,
		payloadDigest:  computedPayloadDigest,
		payload:        append([]byte(nil), payload...),
	}, nil
}

// ReadNativeFile membaca file dengan batas ukuran yang diberikan.
func ReadNativeFile(path string, limits NativeLimits) (*NativeFile, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	file, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open native file: %w", err)
	}
	defer file.Close()

	readLimit := limits.MaxFileBytes
	if readLimit < maxNativeInt64 {
		readLimit++
	}
	data, err := io.ReadAll(io.LimitReader(file, readLimit))
	if err != nil {
		return nil, fmt.Errorf("read native file: %w", err)
	}
	return ParseNative(data, limits)
}

// WriteNativeFile menulis kontainer secara atomik.
func WriteNativeFile(path string, kind NativeKind, payloadVersion uint32, payload []byte, metadata map[string]string, limits NativeLimits) error {
	data, err := MarshalNative(kind, payloadVersion, payload, metadata, limits)
	if err != nil {
		return err
	}
	return writeNativeBytes(path, data)
}

func writeNativeBytes(path string, data []byte) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("create native dir: %w", err)
	}
	tmpPath := path + ".tmp"
	if err := os.WriteFile(tmpPath, data, 0o644); err != nil {
		return fmt.Errorf("write native tmp: %w", err)
	}
	if err := os.Rename(tmpPath, path); err != nil {
		return fmt.Errorf("rename native file: %w", err)
	}
	return nil
}

// Payload mengembalikan salinan payload mentah.
func (f *NativeFile) Payload() []byte {
	if f == nil {
		return nil
	}
	return append([]byte(nil), f.payload...)
}

// CustomMetadata mengembalikan salinan metadata pengguna.
func (f *NativeFile) CustomMetadata() map[string]string {
	if f == nil {
		return nil
	}
	return copyNativeMetadata(f.Metadata)
}

// PayloadDigest mengembalikan digest SHA-256 payload dalam bentuk hex.
func (f *NativeFile) PayloadDigest() string {
	if f == nil {
		return ""
	}
	return hex.EncodeToString(f.payloadDigest[:])
}

// Verify menghitung ulang digest header dan payload yang sudah disimpan.
func (f *NativeFile) Verify() error {
	if f == nil {
		return fmt.Errorf("%w: nil native file", errs.ErrInvalidArgument)
	}
	headerDigest := sha256.Sum256(f.header)
	if !bytes.Equal(headerDigest[:], f.headerDigest[:]) {
		return fmt.Errorf("%w: cached native header digest", ErrIntegrityMismatch)
	}
	payloadDigest := sha256.Sum256(f.payload)
	if !bytes.Equal(payloadDigest[:], f.payloadDigest[:]) {
		return fmt.Errorf("%w: cached native payload digest", ErrIntegrityMismatch)
	}
	return nil
}
