package interop

import (
	"encoding/binary"
	"fmt"
	"io"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// Parser subset NPY yang terdokumentasi untuk TASK_39 T39.2.
//
// Spesifikasi yang di-pin: format NPY NumPy (numpy.lib.format,
// https://numpy.org/doc/stable/reference/generated/numpy.lib.format.html,
// diretrieval 2026-12-12). Versi format yang diterima: 1.0, 2.0, 3.0
// (nomor mayor 1..3, minor wajib 0). Header adalah literal dict Python
// dengan tepat tiga kunci (descr, fortran_order, shape); parser ini
// BUKAN evaluator Python: ia hanya menerima token yang dihasilkan
// writer NumPy untuk subset di bawah dan menolak bentuk lain sebelum
// alokasi payload.
//
// Subset dtype yang diterima (descr kanonik NumPy): b1 (bool), i1/i2/
// i4/i8, u1/u2/u4/u8, f2/f4/f8, c8/c16, serta alias ukuran l/L/q/Q
// (long/longlong per ukuran byte). Byte order '<', '>', '|' (hanya
// untuk elemen 1 byte), '=' dan tanpa awalan (native; semua platform
// yang didukung GoTorch adalah little-endian, jadi '=' = little).
// Ditolak eksplisit: object/pickle ('O'), void/structured ('V'),
// string ('S'/'U'), datetime ('M'/'m'), dan kind lain di luar subset.
const (
	npyMagic          = "\x93NUMPY"
	npyHeaderPrefixV1 = 10 // magic(6) + versi(2) + uint16 HEADER_LEN
	npyHeaderPrefixV2 = 12 // magic(6) + versi(2) + uint32 HEADER_LEN
)

type parsedNPYHeader struct {
	VersionMajor  int
	VersionMinor  int
	DType         dtype.DType
	ByteOrder     binary.ByteOrder
	ByteOrderName string
	Fortran       bool
	Shape         []int64
	HeaderBytes   int64
	DataOffset    int64
	Numel         int64
	PayloadBytes  int64
}

// readNPYHeader membaca dan memvalidasi header NPY dari r, yang harus
// menghasilkan tepat remaining byte secara keseluruhan (ukuran berkas
// .npy atau ukuran entri .npy yang dideklarasikan di NPZ). Batas header,
// rank, dimensi, dan elemen dari limits ditegakkan sebelum payload
// dihitung; payload tidak dibaca oleh fungsi ini.
func readNPYHeader(r io.Reader, limits ArtifactContractLimits, remaining int64) (parsedNPYHeader, error) {
	var parsed parsedNPYHeader
	if remaining < npyHeaderPrefixV1 {
		return parsed, fmt.Errorf("%w: NPY stream is too short for its header prefix", errs.ErrInvalidSerialization)
	}
	var fixed [npyHeaderPrefixV1]byte
	if _, err := io.ReadFull(r, fixed[:]); err != nil {
		return parsed, fmt.Errorf("%w: NPY header prefix is truncated", errs.ErrInvalidSerialization)
	}
	if string(fixed[:len(npyMagic)]) != npyMagic {
		return parsed, fmt.Errorf("%w: NPY magic is missing", errs.ErrInvalidSerialization)
	}
	parsed.VersionMajor = int(fixed[len(npyMagic)])
	parsed.VersionMinor = int(fixed[len(npyMagic)+1])
	if parsed.VersionMajor < 1 || parsed.VersionMajor > 3 || parsed.VersionMinor != 0 {
		return parsed, fmt.Errorf("%w: NPY format version %d.%d is not supported, want major 1..3 with minor 0", errs.ErrUnsupportedSerializationVersion, parsed.VersionMajor, parsed.VersionMinor)
	}
	prefixBytes := int64(npyHeaderPrefixV1)
	var headerLen uint32
	if parsed.VersionMajor == 1 {
		headerLen = uint32(binary.LittleEndian.Uint16(fixed[8:10]))
	} else {
		var extra [2]byte
		if _, err := io.ReadFull(r, extra[:]); err != nil {
			return parsed, fmt.Errorf("%w: NPY header length is truncated", errs.ErrInvalidSerialization)
		}
		headerLen = binary.LittleEndian.Uint32(append(fixed[8:10], extra[:]...))
		prefixBytes = npyHeaderPrefixV2
	}
	parsed.HeaderBytes = int64(headerLen)
	if headerLen == 0 {
		return parsed, fmt.Errorf("%w: NPY header length is zero", errs.ErrInvalidSerialization)
	}
	if int64(headerLen) > limits.MaxHeaderBytes {
		return parsed, &ResourceLimitError{Limit: "npy_header_bytes", Actual: int64(headerLen), Allowed: limits.MaxHeaderBytes}
	}
	if int64(headerLen) > remaining-prefixBytes {
		return parsed, fmt.Errorf("%w: NPY header extends beyond the stream", errs.ErrInvalidSerialization)
	}
	header := make([]byte, int(headerLen))
	if _, err := io.ReadFull(r, header); err != nil {
		return parsed, fmt.Errorf("%w: NPY header is truncated", errs.ErrInvalidSerialization)
	}
	descr, fortran, shapeDims, err := parseNPYHeaderDict(header, parsed.VersionMajor)
	if err != nil {
		return parsed, err
	}
	parsed.Fortran = fortran
	parsed.Shape = shapeDims
	target, order, orderName, err := parseNPYDescr(descr)
	if err != nil {
		return parsed, err
	}
	parsed.DType = target
	parsed.ByteOrder = order
	parsed.ByteOrderName = orderName
	if len(shapeDims) > limits.MaxRank {
		return parsed, &ResourceLimitError{Limit: "npy_shape_rank", Actual: int64(len(shapeDims)), Allowed: int64(limits.MaxRank)}
	}
	for _, dim := range shapeDims {
		if dim > limits.MaxDimension {
			return parsed, &ResourceLimitError{Limit: "npy_dimension", Actual: dim, Allowed: limits.MaxDimension}
		}
	}
	numel, err := canonicalArtifactCheckedNumel(shapeDims)
	if err != nil {
		return parsed, err
	}
	if numel > limits.MaxElements {
		return parsed, &ResourceLimitError{Limit: "npy_elements", Actual: numel, Allowed: limits.MaxElements}
	}
	payload, err := checkedSafetensorsBytes(numel, target)
	if err != nil {
		return parsed, err
	}
	parsed.Numel = numel
	parsed.PayloadBytes = payload
	parsed.DataOffset = prefixBytes + int64(headerLen)
	if parsed.DataOffset+payload != remaining {
		return parsed, fmt.Errorf("%w: NPY payload size does not match shape and dtype", errs.ErrInvalidSerialization)
	}
	return parsed, nil
}
