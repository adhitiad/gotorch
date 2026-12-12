package interop

import (
	"archive/zip"
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

func buildNPZFixture(t *testing.T, entries []npzZipEntry) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for _, entry := range entries {
		w, err := zw.CreateHeader(&zip.FileHeader{Name: entry.name, Method: entry.method})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write(entry.data); err != nil {
			t.Fatal(err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

type rawZipWriteCloser struct{ io.Writer }

func (rawZipWriteCloser) Close() error { return nil }

type npzZipEntry struct {
	name   string
	method uint16
	data   []byte
}

func TestNPZAdapterInspectOpenReadAndLifecycle(t *testing.T) {
	aData := buildNPYBytes("<f4", false, []int64{2}, npyF32LEPayload(1, 2), 1)
	bData := buildNPYBytes("<i4", false, []int64{1}, []byte{42, 0, 0, 0}, 2)
	archive := buildNPZFixture(t, []npzZipEntry{
		{name: "b.weight.npy", method: zip.Deflate, data: bData},
		{name: "a.weight.npy", method: zip.Store, data: aData},
	})
	path := writeNPYFixture(t, "model.npz", archive)
	adapter, err := NewDefaultNPZArtifactAdapter()
	if err != nil {
		t.Fatal(err)
	}
	if !adapter.Capabilities().Decompresses || adapter.Limits().MaxDecompressedBytes <= 0 {
		t.Fatalf("npz capabilities/limits = %+v / %+v, want decompresses with positive budget", adapter.Capabilities(), adapter.Limits())
	}
	insp, err := adapter.Inspect(context.Background(), ArtifactLocator{Path: path})
	if err != nil {
		t.Fatal(err)
	}
	if insp.TensorManifest == nil || len(insp.TensorManifest.Tensors) != 2 {
		t.Fatalf("tensor manifest = %+v", insp.TensorManifest)
	}
	// Deterministik: terurut nama tensor walau urutan arsip berbeda.
	if insp.TensorManifest.Tensors[0].Name != "a.weight" || insp.TensorManifest.Tensors[1].Name != "b.weight" {
		t.Fatalf("tensor order = %v/%v, want a.weight then b.weight", insp.TensorManifest.Tensors[0].Name, insp.TensorManifest.Tensors[1].Name)
	}
	if insp.TensorManifest.Tensors[0].StorageEncoding != "zip-entry" {
		t.Fatalf("storage encoding = %q, want zip-entry", insp.TensorManifest.Tensors[0].StorageEncoding)
	}
	handle, err := adapter.Open(context.Background(), ArtifactLocator{Path: path})
	if err != nil {
		t.Fatal(err)
	}
	storageHandle := handle.(StorageArtifactHandle)
	got, err := storageHandle.ReadTensor(context.Background(), "a.weight")
	if err != nil {
		t.Fatal(err)
	}
	values, err := tensor.Read[float32](got)
	if err != nil {
		t.Fatal(err)
	}
	if values[0] != 1 || values[1] != 2 {
		t.Fatalf("values = %v, want [1 2]", values)
	}
	_ = got.Close()
	gotB, err := storageHandle.ReadTensor(context.Background(), "b.weight")
	if err != nil {
		t.Fatal(err)
	}
	intValues, err := tensor.Read[int32](gotB)
	if err != nil {
		t.Fatal(err)
	}
	if intValues[0] != 42 {
		t.Fatalf("b values = %v, want [42]", intValues)
	}
	_ = gotB.Close()
	if err := handle.Close(); err != nil {
		t.Fatal(err)
	}
	if err := handle.Close(); err != nil {
		t.Fatal(err)
	}

	// Tanpa override eksplisit, zip generik tetap ambigu (bisa jadi
	// checkpoint pickle) walau isinya NPZ yang sah.
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := DetectArtifactFile(path, "", DefaultArtifactContractLimits()); err == nil {
		t.Fatal("NPZ without override must stay ambiguous")
	}
	regHandle, err := OpenArtifact(context.Background(), registry, ArtifactLocator{Path: path, FormatOverride: ArtifactFormatNPZ}, adapter.Limits())
	if err != nil {
		t.Fatalf("NPZ with override via registry: %v", err)
	}
	defer regHandle.Close()
}

func TestNPZRejections(t *testing.T) {
	good := buildNPYBytes("<f4", false, []int64{2}, npyF32LEPayload(1, 2), 1)
	cases := map[string][]npzZipEntry{
		"traversal":    {{name: "../evil.npy", method: zip.Store, data: good}},
		"subdir":       {{name: "sub/evil.npy", method: zip.Store, data: good}},
		"backslash":    {{name: "sub\\evil.npy", method: zip.Store, data: good}},
		"non-npy":      {{name: "notes.txt", method: zip.Store, data: []byte("x")}},
		"duplicate":    {{name: "a.npy", method: zip.Store, data: good}, {name: "a.npy", method: zip.Store, data: good}},
		"not npy data": {{name: "a.npy", method: zip.Store, data: []byte("not an npy file at all......")}},
	}
	adapter, err := NewDefaultNPZArtifactAdapter()
	if err != nil {
		t.Fatal(err)
	}
	for name, entries := range cases {
		t.Run(name, func(t *testing.T) {
			path := writeNPYFixture(t, "bad.npz", buildNPZFixture(t, entries))
			if _, err := adapter.Inspect(context.Background(), ArtifactLocator{Path: path}); err == nil {
				t.Fatalf("NPZ %s succeeded, want rejection", name)
			}
		})
	}
	// Budget dekompresi: arsip sah tetapi budget kecil ditolak.
	path := writeNPYFixture(t, "model.npz", buildNPZFixture(t, []npzZipEntry{{name: "a.npy", method: zip.Store, data: good}}))
	budget := DefaultArtifactContractLimits()
	budget.MaxDecompressedBytes = 8
	smallAdapter, err := NewNPZArtifactAdapter(budget)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := smallAdapter.Inspect(context.Background(), ArtifactLocator{Path: path}); !IsResourceLimit(err) {
		t.Fatalf("decompression budget error = %v, want ResourceLimitError", err)
	}
	// Metode kompresi di luar Store/Deflate (12 = bzip2 per spesifikasi
	// zip) ditolak dari header sebelum dekompresi apa pun. Writer uji
	// mendaftarkan "kompresor" mentah khusus metode 12 hanya untuk
	// membuat fixture dengan medan metode itu.
	zip.RegisterCompressor(12, func(w io.Writer) (io.WriteCloser, error) {
		return rawZipWriteCloser{Writer: w}, nil
	})
	bzipPath := writeNPYFixture(t, "bzip2.npz", buildNPZFixture(t, []npzZipEntry{{name: "a.npy", method: 12, data: good}}))
	if _, err := adapter.Inspect(context.Background(), ArtifactLocator{Path: bzipPath}); err == nil {
		t.Fatal("NPZ with bzip2 entry method succeeded, want rejection")
	}
	// CRC rusak: inspeksi header boleh lulus, tetapi ReadTensor yang
	// mendekompresi penuh wajib gagal.
	corrupt := buildNPZFixture(t, []npzZipEntry{{name: "a.npy", method: zip.Store, data: good}})
	// Balikkan satu byte payload di dalam data tersimpan (Store).
	payloadAt := bytes.Index(corrupt, npyF32LEPayload(1, 2))
	if payloadAt < 0 {
		t.Fatal("stored payload not found in fixture")
	}
	corrupt[payloadAt] ^= 0xFF
	corruptPath := writeNPYFixture(t, "corrupt.npz", corrupt)
	handle, err := adapter.Open(context.Background(), ArtifactLocator{Path: corruptPath})
	if err != nil {
		t.Fatalf("Open corrupt-CRC npz: %v", err)
	}
	defer handle.Close()
	if _, err := handle.(StorageArtifactHandle).ReadTensor(context.Background(), "a"); err == nil {
		t.Fatal("ReadTensor with corrupt CRC succeeded, want rejection")
	}
}

// TestNPZHighlyCompressedEntryIsAccepted adalah regresi bug-hunt
// 2026-12-12: ByteSize NPZ adalah ukuran entri tak-terkompresi
// (offset virtual), yang untuk entri terkompresi baik melampaui
// ukuran berkas .npz fisik. Validasi manifest tidak boleh menolaknya
// karena itu; sebagai gantinya total zip-entry per berkas dibatasi
// budget dekompresi kontrak.
func TestNPZHighlyCompressedEntryIsAccepted(t *testing.T) {
	payload := make([]byte, 4*1000000) // float32 nol, sangat kompresibel
	entry := buildNPYBytes("<f4", false, []int64{1000000}, payload, 1)
	archive := buildNPZFixture(t, []npzZipEntry{{name: "zeros.npy", method: zip.Deflate, data: entry}})
	if int64(len(archive)) >= int64(len(entry)) {
		t.Fatalf("fixture not actually compressed: archive %d bytes, entry %d", len(archive), len(entry))
	}
	path := writeNPYFixture(t, "zeros.npz", archive)
	adapter, err := NewDefaultNPZArtifactAdapter()
	if err != nil {
		t.Fatal(err)
	}
	insp, err := adapter.Inspect(context.Background(), ArtifactLocator{Path: path})
	if err != nil {
		t.Fatalf("Inspect highly compressed NPZ: %v", err)
	}
	if insp.TensorManifest == nil || len(insp.TensorManifest.Tensors) != 1 {
		t.Fatalf("tensor manifest = %+v", insp.TensorManifest)
	}
	handle, err := adapter.Open(context.Background(), ArtifactLocator{Path: path})
	if err != nil {
		t.Fatalf("Open highly compressed NPZ: %v", err)
	}
	defer handle.Close()
	got, err := handle.(StorageArtifactHandle).ReadTensor(context.Background(), "zeros")
	if err != nil {
		t.Fatal(err)
	}
	defer got.Close()
	meta, err := got.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	if numel, err := meta.Numel(); err != nil || numel != 1000000 {
		t.Fatalf("numel = %d/%v, want 1000000", numel, err)
	}

	// Manifest kanonik zip-entry yang totalnya melampaui budget
	// dekompresi tetap harus ditolak validasi level-manifest.
	limits := DefaultArtifactContractLimits()
	limits.MaxDecompressedBytes = 1024
	manifest := CanonicalTensorManifest{
		SchemaVersion: CanonicalTensorManifestSchemaVersion,
		ArtifactID:    "npz:zeros.npz",
		Format:        ArtifactFormatNPZ,
		FormatVersion: "1",
		Files:         []ArtifactFile{{Name: "zeros.npz", Role: ArtifactFileRoleWeights, SizeBytes: int64(len(archive))}},
		Tensors: []CanonicalTensor{{
			Name: "zeros", Shape: []int64{1000000}, DType: "float32", Layout: "contiguous",
			ByteOrder: "little", StorageEncoding: "zip-entry", File: "zeros.npz",
			ByteOffset: 0, ByteSize: int64(len(entry)),
		}},
	}
	if err := manifest.Validate(limits); err == nil {
		t.Fatal("zip-entry manifest exceeding decompressed budget must be rejected")
	}
}

// Regresi A6: jumlah entri NPZ dipra-periksa dari EOCD (termasuk
// rantai zip64) sebelum zip.NewReader mematerialisasi direktori.
func TestNPZDeclaredEntryCountPrecheck(t *testing.T) {
	good := buildNPYBytes("<f4", false, []int64{1}, npyF32LEPayload(1), 1)
	path := writeNPYFixture(t, "three.npz", buildNPZFixture(t, []npzZipEntry{
		{name: "a.npy", method: zip.Store, data: good},
		{name: "b.npy", method: zip.Store, data: good},
		{name: "c.npy", method: zip.Store, data: good},
	}))
	file, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		t.Fatal(err)
	}
	count, known := npzDeclaredEntryCount(file, info.Size())
	if !known || count != 3 {
		t.Fatalf("declared count = %d/%v, want 3/true", count, known)
	}
	// Batas entri ditegakkan adapter sebelum isi dibaca.
	limits := DefaultArtifactContractLimits()
	limits.MaxTensors = 2
	limits.MaxDecompressedBytes = 1 << 20
	adapter, err := NewNPZArtifactAdapter(limits)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := adapter.Inspect(context.Background(), ArtifactLocator{Path: path}); !IsResourceLimit(err) {
		t.Fatalf("Inspect over-limit entries err = %v, want ResourceLimitError", err)
	}
}

func TestNPZDeclaredEntryCountZip64(t *testing.T) {
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for i := 0; i < 65536; i++ {
		w, err := zw.CreateHeader(&zip.FileHeader{Name: fmt.Sprintf("e%d.npy", i), Method: zip.Store})
		if err != nil {
			t.Fatal(err)
		}
		_ = w
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	path := writeNPYFixture(t, "many.npz", buf.Bytes())
	file, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		t.Fatal(err)
	}
	count, known := npzDeclaredEntryCount(file, info.Size())
	if !known || count != 65536 {
		t.Fatalf("zip64 declared count = %d/%v, want 65536/true", count, known)
	}
}

type cancelAfterFirstReader struct {
	ctx   context.CancelFunc
	reads int
}

func (r *cancelAfterFirstReader) Read(p []byte) (int, error) {
	r.reads++
	p[0] = 'x'
	r.ctx()
	return 1, nil
}

// Regresi A8 (helper): contextReader memeriksa ctx sebelum setiap
// Read sehingga pembatalan di tengah stream berhenti pada potongan
// berikutnya tanpa menyentuh reader lagi.
func TestContextReaderStopsAfterCancel(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	src := &cancelAfterFirstReader{ctx: cancel}
	reader := &contextReader{ctx: ctx, r: src}
	buf := make([]byte, 4)
	if n, err := reader.Read(buf); n != 1 || err != nil {
		t.Fatalf("first read = %d/%v, want 1/nil", n, err)
	}
	if _, err := reader.Read(buf); !errors.Is(err, context.Canceled) {
		t.Fatalf("second read err = %v, want context.Canceled", err)
	}
	if src.reads != 1 {
		t.Fatalf("underlying reads = %d, want 1 (ctx checked before touching reader)", src.reads)
	}
}

func FuzzNPYHeaderDecode(f *testing.F) {
	valid := buildNPYBytes("<f4", false, []int64{2, 2}, npyF32LEPayload(1, 2, 3, 4), 1)
	f.Add(valid)
	f.Add([]byte{})
	f.Add([]byte("\x93NUMPY\x01\x00"))
	f.Add(buildNPYBytes("|O8", false, []int64{1}, make([]byte, 8), 1))
	f.Fuzz(func(t *testing.T, data []byte) {
		limits := DefaultArtifactContractLimits()
		parsed, err := readNPYHeader(bytes.NewReader(data), limits, int64(len(data)))
		if err != nil {
			return
		}
		if parsed.DataOffset+parsed.PayloadBytes != int64(len(data)) {
			t.Fatalf("accepted header with inconsistent sizes: %+v len=%d", parsed, len(data))
		}
		_, _ = decodeTypedPayload(parsed.DType, parsed.ByteOrder, parsed.Shape, data[parsed.DataOffset:], parsed.Fortran)
	})
}
