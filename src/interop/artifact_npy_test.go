package interop

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// buildNPYBytes membangun fixture NPY persis bentuk writer NumPy:
// magic, versi, HEADER_LEN, dict Python terurut alfabet dengan padding
// spasi + newline hingga total 64-byte aligned, lalu payload mentah.
func buildNPYBytes(descr string, fortran bool, shape []int64, payload []byte, major int) []byte {
	fortranWord := "False"
	if fortran {
		fortranWord = "True"
	}
	var shapeText string
	if len(shape) == 0 {
		shapeText = "()"
	} else {
		parts := make([]string, len(shape))
		for i, dim := range shape {
			parts[i] = fmt.Sprintf("%d", dim)
		}
		shapeText = "(" + strings.Join(parts, ", ")
		if len(shape) == 1 {
			shapeText += ","
		}
		shapeText += ")"
	}
	dict := fmt.Sprintf("{'descr': '%s', 'fortran_order': %s, 'shape': %s, }", descr, fortranWord, shapeText)
	prefixLen := npyHeaderPrefixV1
	if major > 1 {
		prefixLen = npyHeaderPrefixV2
	}
	headerLen := ((prefixLen + len(dict) + 1 + 63) / 64) * 64
	headerLen -= prefixLen
	header := dict + strings.Repeat(" ", headerLen-len(dict)-1) + "\n"
	out := make([]byte, 0, prefixLen+headerLen+len(payload))
	out = append(out, npyMagic...)
	out = append(out, byte(major), 0)
	if major == 1 {
		var lenBuf [2]byte
		binary.LittleEndian.PutUint16(lenBuf[:], uint16(headerLen))
		out = append(out, lenBuf[:]...)
	} else {
		var lenBuf [4]byte
		binary.LittleEndian.PutUint32(lenBuf[:], uint32(headerLen))
		out = append(out, lenBuf[:]...)
	}
	out = append(out, header...)
	out = append(out, payload...)
	return out
}

func npyF32LEPayload(values ...float32) []byte {
	out := make([]byte, 4*len(values))
	for i, v := range values {
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
	}
	return out
}

func npyF32BEPayload(values ...float32) []byte {
	out := make([]byte, 4*len(values))
	for i, v := range values {
		binary.BigEndian.PutUint32(out[i*4:], math.Float32bits(v))
	}
	return out
}

func writeNPYFixture(t *testing.T, name string, data []byte) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestNPYHeaderParseAndDecodeDtypes(t *testing.T) {
	limits := DefaultArtifactContractLimits()
	cases := []struct {
		name    string
		descr   string
		shape   []int64
		payload []byte
		dtype   dtype.DType
	}{
		{"f4le", "<f4", []int64{2, 2}, npyF32LEPayload(1, 2, 3, 4), dtype.Float32},
		{"f4be", ">f4", []int64{2}, npyF32BEPayload(1.5, -2.5), dtype.Float32},
		{"scalar", "<i4", []int64{}, []byte{7, 0, 0, 0}, dtype.Int32},
		{"empty", "<f8", []int64{0}, nil, dtype.Float64},
		{"bool", "|b1", []int64{3}, []byte{1, 0, 1}, dtype.Bool},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			data := buildNPYBytes(tc.descr, false, tc.shape, tc.payload, 1)
			parsed, err := readNPYHeader(bytes.NewReader(data), limits, int64(len(data)))
			if err != nil {
				t.Fatalf("readNPYHeader: %v", err)
			}
			if parsed.DType != tc.dtype {
				t.Fatalf("dtype = %s, want %s", parsed.DType, tc.dtype)
			}
			got, err := decodeTypedPayload(parsed.DType, parsed.ByteOrder, parsed.Shape, data[parsed.DataOffset:], parsed.Fortran)
			if err != nil {
				t.Fatalf("decode: %v", err)
			}
			defer got.Close()
			meta, err := got.Metadata()
			if err != nil {
				t.Fatal(err)
			}
			if meta.DType() != tc.dtype {
				t.Fatalf("tensor dtype = %s, want %s (no silent conversion)", meta.DType(), tc.dtype)
			}
		})
	}
	// Nilai big-endian harus persis.
	data := buildNPYBytes(">f4", false, []int64{2}, npyF32BEPayload(1.5, -2.5), 1)
	parsed, err := readNPYHeader(bytes.NewReader(data), limits, int64(len(data)))
	if err != nil {
		t.Fatal(err)
	}
	got, err := decodeTypedPayload(parsed.DType, parsed.ByteOrder, parsed.Shape, data[parsed.DataOffset:], false)
	if err != nil {
		t.Fatal(err)
	}
	defer got.Close()
	values, err := tensor.Read[float32](got)
	if err != nil {
		t.Fatal(err)
	}
	if values[0] != 1.5 || values[1] != -2.5 {
		t.Fatalf("big-endian values = %v, want [1.5 -2.5]", values)
	}
}

func TestNPYFortranOrderReorder(t *testing.T) {
	// Bentuk logis (2,3); urutan berkas Fortran menyimpan kolom:
	// berkas [1,4,2,5,3,6] secara logis adalah [[1,2,3],[4,5,6]].
	data := buildNPYBytes("<f4", true, []int64{2, 3}, npyF32LEPayload(1, 4, 2, 5, 3, 6), 2)
	limits := DefaultArtifactContractLimits()
	parsed, err := readNPYHeader(bytes.NewReader(data), limits, int64(len(data)))
	if err != nil {
		t.Fatal(err)
	}
	if parsed.VersionMajor != 2 || !parsed.Fortran {
		t.Fatalf("parsed = %+v, want v2 fortran", parsed)
	}
	got, err := decodeTypedPayload(parsed.DType, parsed.ByteOrder, parsed.Shape, data[parsed.DataOffset:], parsed.Fortran)
	if err != nil {
		t.Fatal(err)
	}
	defer got.Close()
	values, err := tensor.Read[float32](got)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{1, 2, 3, 4, 5, 6}
	for i := range want {
		if values[i] != want[i] {
			t.Fatalf("fortran reorder values = %v, want %v", values, want)
		}
	}
	// Versi 3.0 memakai encoding header yang sama untuk subset ASCII.
	data3 := buildNPYBytes("<f4", false, []int64{1}, npyF32LEPayload(9), 3)
	parsed3, err := readNPYHeader(bytes.NewReader(data3), limits, int64(len(data3)))
	if err != nil {
		t.Fatalf("v3 header: %v", err)
	}
	if parsed3.VersionMajor != 3 {
		t.Fatalf("version = %d, want 3", parsed3.VersionMajor)
	}
}

func TestNPYRejections(t *testing.T) {
	limits := DefaultArtifactContractLimits()
	valid := buildNPYBytes("<f4", false, []int64{2}, npyF32LEPayload(1, 2), 1)
	cases := map[string][]byte{
		"object dtype":       buildNPYBytes("|O8", false, []int64{1}, make([]byte, 8), 1),
		"void dtype":         buildNPYBytes("|V8", false, []int64{1}, make([]byte, 8), 1),
		"string dtype":       buildNPYBytes("|S4", false, []int64{1}, make([]byte, 4), 1),
		"truncated":          valid[:len(valid)-1],
		"trailing junk":      append(append([]byte(nil), valid...), 0x41),
		"bad magic":          append([]byte("XXXXXX\x01\x00\x02\x00{}"), valid[10:]...),
		"version 4":          buildNPYBytes("<f4", false, []int64{1}, npyF32LEPayload(1), 4),
		"fortran pipe multi": buildNPYBytes("|f4", false, []int64{1}, npyF32LEPayload(1), 1),
	}
	for name, data := range cases {
		t.Run(name, func(t *testing.T) {
			if _, err := readNPYHeader(bytes.NewReader(data), limits, int64(len(data))); err == nil {
				t.Fatalf("readNPYHeader(%s) succeeded, want rejection", name)
			}
		})
	}
	// Dict dengan kunci asing, kunci hilang, dan ekspresi Python
	// (bukan literal milik writer NumPy) harus ditolak tanpa evaluasi.
	mkDict := func(dict string) []byte {
		prefixLen := npyHeaderPrefixV1
		headerLen := ((prefixLen + len(dict) + 1 + 63) / 64) * 64
		headerLen -= prefixLen
		header := dict + strings.Repeat(" ", headerLen-len(dict)-1) + "\n"
		out := []byte(npyMagic)
		out = append(out, 1, 0)
		var lenBuf [2]byte
		binary.LittleEndian.PutUint16(lenBuf[:], uint16(headerLen))
		out = append(out, lenBuf[:]...)
		out = append(out, header...)
		return append(out, npyF32LEPayload(1)...)
	}
	for name, dict := range map[string]string{
		"unknown key": "{'descr': '<f4', 'fortran_order': False, 'shape': (1,), 'evil': 1, }",
		"missing key": "{'descr': '<f4', 'shape': (1,), }",
		"expression":  "{'descr': '<f4', 'fortran_order': False, 'shape': eval('1'), }",
		"duplicate":   "{'descr': '<f4', 'descr': '<f4', 'fortran_order': False, 'shape': (1,), }",
		"negative":    "{'descr': '<f4', 'fortran_order': False, 'shape': (-1,), }",
	} {
		data := mkDict(dict)
		if _, err := readNPYHeader(bytes.NewReader(data), limits, int64(len(data))); err == nil {
			t.Fatalf("dict %s succeeded, want rejection", name)
		}
	}
	// Batas elemen: bentuk yang numel-nya melampaui budget ditolak
	// sebelum payload apa pun dibaca (header diganti; payload sengaja
	// pendek sehingga penolakan harus datang dari budget, bukan ukuran).
	data := buildNPYBytes("<f4", false, []int64{100}, npyF32LEPayload(1, 2, 3), 1)
	small := limits
	small.MaxElements = 10
	if _, err := readNPYHeader(bytes.NewReader(data), small, int64(len(data))); !IsResourceLimit(err) {
		t.Fatalf("element budget error = %v, want ResourceLimitError", err)
	}
}

func TestNPYAdapterInspectOpenReadAndLifecycle(t *testing.T) {
	data := buildNPYBytes(">i2", false, []int64{3}, []byte{0, 1, 0, 2, 0xFF, 0xFF}, 1)
	path := writeNPYFixture(t, "weights.npy", data)
	adapter, err := NewDefaultNPYArtifactAdapter()
	if err != nil {
		t.Fatal(err)
	}
	insp, err := adapter.Inspect(context.Background(), ArtifactLocator{Path: path})
	if err != nil {
		t.Fatal(err)
	}
	if insp.Detection.Format != ArtifactFormatNPY || insp.Detection.Version != 1 || insp.Capabilities.LoadingMode != ArtifactLoadingOnDemand {
		t.Fatalf("inspection = %+v caps %+v", insp.Detection, insp.Capabilities)
	}
	if insp.TensorManifest == nil || len(insp.TensorManifest.Tensors) != 1 {
		t.Fatalf("tensor manifest = %+v", insp.TensorManifest)
	}
	canonical := insp.TensorManifest.Tensors[0]
	if canonical.Name != "weights" || canonical.DType != "int16" || canonical.ByteOrder != "big" || canonical.ByteSize != 6 {
		t.Fatalf("canonical = %+v, want weights/int16/big/6", canonical)
	}
	handle, err := adapter.Open(context.Background(), ArtifactLocator{Path: path})
	if err != nil {
		t.Fatal(err)
	}
	storageHandle := handle.(StorageArtifactHandle)
	got, err := storageHandle.ReadTensor(context.Background(), "weights")
	if err != nil {
		t.Fatal(err)
	}
	values, err := tensor.Read[int16](got)
	if err != nil {
		t.Fatal(err)
	}
	if values[0] != 1 || values[1] != 2 || values[2] != -1 {
		t.Fatalf("values = %v, want [1 2 -1]", values)
	}
	if err := got.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := storageHandle.ReadTensor(context.Background(), "missing"); !errors.Is(err, errs.ErrMissingWeights) {
		t.Fatalf("missing error = %v, want ErrMissingWeights", err)
	}
	if err := handle.Close(); err != nil {
		t.Fatal(err)
	}
	if err := handle.Close(); err != nil {
		t.Fatalf("second Close must be idempotent: %v", err)
	}
	if _, err := storageHandle.ReadTensor(context.Background(), "weights"); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("read after close error = %v, want ErrInvalidState", err)
	}
	// Konten NPY di berkas bernama .gguf tetap terdeteksi sebagai NPY
	// lewat registry (nama/sufiks bukan bukti).
	spoofPath := writeNPYFixture(t, "model.gguf", data)
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		t.Fatal(err)
	}
	det, err := DetectArtifactFile(spoofPath, "", DefaultArtifactContractLimits())
	if err != nil {
		t.Fatal(err)
	}
	if det.Format != ArtifactFormatNPY {
		t.Fatalf("spoofed-extension detection = %+v, want npy", det)
	}
	regHandle, err := OpenArtifact(context.Background(), registry, ArtifactLocator{Path: spoofPath}, DefaultArtifactContractLimits())
	if err != nil {
		t.Fatal(err)
	}
	defer regHandle.Close()
	// Nama tensor NPY tunggal adalah basename berkas tanpa sufiks .npy
	// bila ada; di sini basename penuhnya dipakai karena sufiksnya .gguf.
	regGot, err := regHandle.(StorageArtifactHandle).ReadTensor(context.Background(), "model.gguf")
	if err != nil {
		t.Fatal(err)
	}
	defer regGot.Close()
}
