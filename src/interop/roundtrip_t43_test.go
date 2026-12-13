package interop

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Klasifikasi round-trip T43.2 dinyatakan eksplisit per jalur tulis/baca.
// "lossless" berarti nilai terbaca bit-identik (toleransi nol) untuk dtype
// yang dinyatakan; "lossy" hanya lewat Cast eksplisit dengan toleransi
// yang dideklarasikan; format tanpa writer produksi diklasifikasikan
// no-writer dan hanya dibaca, tidak pernah diklaim round-trip.
type t43RoundTripClass string

const (
	t43RoundTripLossless t43RoundTripClass = "lossless"
	t43RoundTripLossy    t43RoundTripClass = "lossy-cast"
	t43RoundTripNoWriter t43RoundTripClass = "no-writer-read-only"
)

func t43RequireTypedValues[T tensor.Element](t *testing.T, got *tensor.Tensor, wantShape []int64, want []T) {
	t.Helper()
	meta, err := got.Metadata()
	if err != nil {
		t.Fatalf("tensor metadata: %v", err)
	}
	if !slices.Equal(meta.Shape().Dims(), wantShape) {
		t.Fatalf("shape = %v, want %v", meta.Shape().Dims(), wantShape)
	}
	values, err := tensor.Read[T](got)
	if err != nil {
		t.Fatalf("tensor.Read: %v", err)
	}
	if !slices.Equal(values, want) {
		t.Fatalf("values = %v, want %v", values, want)
	}
}

func t43WriteTempArtifact(t *testing.T, name string, data []byte) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func t43ReadViaRegistry(t *testing.T, registry *ArtifactAdapterRegistry, locator ArtifactLocator, tensorName string) *tensor.Tensor {
	t.Helper()
	handle, err := OpenArtifact(context.Background(), registry, locator, DefaultArtifactContractLimits())
	if err != nil {
		t.Fatalf("OpenArtifact(%s): %v", locator.Path, err)
	}
	defer handle.Close()
	storage, ok := handle.(StorageArtifactHandle)
	if !ok {
		t.Fatalf("handle %T bukan StorageArtifactHandle", handle)
	}
	value, err := storage.ReadTensor(context.Background(), tensorName)
	if err != nil {
		t.Fatalf("ReadTensor(%q): %v", tensorName, err)
	}
	return value
}

// TestT43RoundTripClassificationTable mengunci klasifikasi setiap format
// terdaftar: format dengan writer produksi harus lossless pada dtype yang
// dinyatakan, format tanpa writer produksi tetap read-only.
func TestT43RoundTripClassificationTable(t *testing.T) {
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		format ArtifactFormatID
		class  t43RoundTripClass
	}{
		{ArtifactFormatSafetensors, t43RoundTripLossless},
		{ArtifactFormatNative, t43RoundTripLossless},
		{ArtifactFormatRawManifest, t43RoundTripLossless},
		{ArtifactFormatONNX, t43RoundTripLossless},
		{ArtifactFormatNPY, t43RoundTripNoWriter},
		{ArtifactFormatNPZ, t43RoundTripNoWriter},
		{ArtifactFormatGGUF, t43RoundTripNoWriter},
	}
	if len(registry.Formats()) != len(cases) {
		t.Fatalf("registered formats = %v, classification table %d", registry.Formats(), len(cases))
	}
	for _, tc := range cases {
		rng, _ := ArtifactFormatVersionRange(tc.format)
		adapter, err := registry.Lookup(tc.format, rng.Min)
		if err != nil {
			t.Fatal(err)
		}
		if !adapter.Capabilities().TensorReadable {
			t.Fatalf("format %s harus tetap TensorReadable", tc.format)
		}
	}
	// Klasifikasi no-writer adalah fakta kode saat ini, bukan opini:
	// writer produksi NPY/NPZ/GGUF tidak ada (hanya builder test), dan
	// menambahkan satu kelak wajib menggagalkan test ini agar tabel
	// direklasifikasi secara sadar.
	sources := t43InteropNonTestSources(t)
	for _, fn := range []string{"func MarshalSafetensors", "func MarshalNativeState", "func MarshalRawTensorManifest", "func MarshalONNX"} {
		if !containsAnySource(sources, fn) {
			t.Fatalf("writer produksi %q tidak ditemukan; klasifikasi tabel usang", fn)
		}
	}
	for _, fn := range []string{"func MarshalNPY", "func MarshalNPZ", "func MarshalGGUF", "func WriteNPY", "func WriteNPZ", "func WriteGGUF"} {
		if containsAnySource(sources, fn) {
			t.Fatalf("writer produksi %q kini ada; klasifikasi no-writer NPY/NPZ/GGUF wajib diperbarui", fn)
		}
	}
}

// TestT43SafetensorsRoundTripLossless membuktikan round-trip SafeTensors
// lossless (bit-identik, toleransi nol) untuk seluruh dtype yang didukung
// writer produksi, dan menolak complex secara eksplisit (unsupported).
func TestT43SafetensorsRoundTripLossless(t *testing.T) {
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		t.Fatal(err)
	}
	type sweepCase struct {
		name   string
		value  *tensor.Tensor
		shape  []int64
		verify func(t *testing.T, got *tensor.Tensor)
	}
	cases := []sweepCase{
		{"t_bool", mustTensor(t, []bool{true, false, true}, 3), []int64{3}, func(t *testing.T, got *tensor.Tensor) {
			t43RequireTypedValues(t, got, []int64{3}, []bool{true, false, true})
		}},
		{"t_int8", mustTensor(t, []int8{-5, 0, 7}, 3), []int64{3}, func(t *testing.T, got *tensor.Tensor) {
			t43RequireTypedValues(t, got, []int64{3}, []int8{-5, 0, 7})
		}},
		{"t_uint8", mustTensor(t, []uint8{0, 255, 3}, 3), []int64{3}, func(t *testing.T, got *tensor.Tensor) {
			t43RequireTypedValues(t, got, []int64{3}, []uint8{0, 255, 3})
		}},
		{"t_int16", mustTensor(t, []int16{-300, 42}, 2), []int64{2}, func(t *testing.T, got *tensor.Tensor) {
			t43RequireTypedValues(t, got, []int64{2}, []int16{-300, 42})
		}},
		{"t_uint16", mustTensor(t, []uint16{0, 65000}, 2), []int64{2}, func(t *testing.T, got *tensor.Tensor) {
			t43RequireTypedValues(t, got, []int64{2}, []uint16{0, 65000})
		}},
		{"t_int32", mustTensor(t, []int32{-70000, 42}, 2), []int64{2}, func(t *testing.T, got *tensor.Tensor) {
			t43RequireTypedValues(t, got, []int64{2}, []int32{-70000, 42})
		}},
		{"t_uint32", mustTensor(t, []uint32{0, 4000000000}, 2), []int64{2}, func(t *testing.T, got *tensor.Tensor) {
			t43RequireTypedValues(t, got, []int64{2}, []uint32{0, 4000000000})
		}},
		{"t_int64", mustTensor(t, []int64{-1234567890123, 42}, 2), []int64{2}, func(t *testing.T, got *tensor.Tensor) {
			t43RequireTypedValues(t, got, []int64{2}, []int64{-1234567890123, 42})
		}},
		{"t_uint64", mustTensor(t, []uint64{0, ^uint64(0)}, 2), []int64{2}, func(t *testing.T, got *tensor.Tensor) {
			t43RequireTypedValues(t, got, []int64{2}, []uint64{0, ^uint64(0)})
		}},
		{"t_float16", mustTensor(t, []tensor.Float16Bits{tensor.Float32ToFloat16Bits(5), tensor.Float32ToFloat16Bits(-2.5)}, 2), []int64{2}, func(t *testing.T, got *tensor.Tensor) {
			t43RequireTypedValues(t, got, []int64{2}, []tensor.Float16Bits{tensor.Float32ToFloat16Bits(5), tensor.Float32ToFloat16Bits(-2.5)})
		}},
		{"t_bfloat16", mustTensor(t, []tensor.BFloat16Bits{tensor.Float32ToBFloat16Bits(1.5), tensor.Float32ToBFloat16Bits(3)}, 2), []int64{2}, func(t *testing.T, got *tensor.Tensor) {
			t43RequireTypedValues(t, got, []int64{2}, []tensor.BFloat16Bits{tensor.Float32ToBFloat16Bits(1.5), tensor.Float32ToBFloat16Bits(3)})
		}},
		{"t_float32", mustTensor(t, []float32{1.5, -2, 3}, 3), []int64{3}, func(t *testing.T, got *tensor.Tensor) {
			t43RequireTypedValues(t, got, []int64{3}, []float32{1.5, -2, 3})
		}},
		{"t_float64", mustTensor(t, []float64{1.1, -2.5}, 2), []int64{2}, func(t *testing.T, got *tensor.Tensor) {
			t43RequireTypedValues(t, got, []int64{2}, []float64{1.1, -2.5})
		}},
	}
	defer func() {
		for _, tc := range cases {
			tc.value.Close()
		}
	}()
	entries := make([]SafetensorsWriteEntry, len(cases))
	for i, tc := range cases {
		entries[i] = SafetensorsWriteEntry{Name: tc.name, Tensor: tc.value}
	}
	path := filepath.Join(t.TempDir(), "sweep.safetensors")
	if err := WriteSafetensorsFile(path, entries, nil, DefaultSafetensorsLimits()); err != nil {
		t.Fatalf("WriteSafetensorsFile: %v", err)
	}
	for _, tc := range cases {
		got := t43ReadViaRegistry(t, registry, ArtifactLocator{Path: path}, tc.name)
		tc.verify(t, got)
		got.Close()
	}
	// Complex tidak didukung writer SafeTensors maupun encoder ONNX:
	// kasus unsupported dipertahankan sebagai kegagalan eksplisit.
	complexValue := mustTensor(t, []complex64{1 + 2i}, 1)
	defer complexValue.Close()
	if _, err := MarshalSafetensors([]SafetensorsWriteEntry{{Name: "c", Tensor: complexValue}}, nil, DefaultSafetensorsLimits()); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("MarshalSafetensors(complex) error = %v, want ErrUnsupportedDType", err)
	}
	if _, err := encodeONNXTensor("c", complexValue); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("encodeONNXTensor(complex) error = %v, want ErrUnsupportedDType", err)
	}
}

// TestT43NativeRoundTripLossless membuktikan round-trip kontainer native
// (StateDict) lossless untuk dtype sampel, termasuk lewat adapter registry.
func TestT43NativeRoundTripLossless(t *testing.T) {
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		t.Fatal(err)
	}
	state := nn.NewStateDict()
	defer state.Close()
	put := func(name string, value *tensor.Tensor) {
		if err := state.Put(name, value); err != nil {
			t.Fatal(err)
		}
		value.Close()
	}
	put("w_f32", mustTensor(t, []float32{1.5, -2, 3}, 3))
	put("w_f64", mustTensor(t, []float64{1.25, -0.5}, 2))
	put("w_i32", mustTensor(t, []int32{42, -7}, 2))
	put("w_bool", mustTensor(t, []bool{true, false}, 2))
	path := filepath.Join(t.TempDir(), "state.native")
	if err := WriteNativeStateFile(path, state, map[string]string{"source": "t43"}, DefaultNativeLimits()); err != nil {
		t.Fatalf("WriteNativeStateFile: %v", err)
	}
	cases := []struct {
		name   string
		dtype  string
		shape  []int64
		values []float64
	}{
		{"w_f32", "float32", []int64{3}, []float64{1.5, -2, 3}},
		{"w_f64", "float64", []int64{2}, []float64{1.25, -0.5}},
		{"w_i32", "int32", []int64{2}, []float64{42, -7}},
		{"w_bool", "bool", []int64{2}, []float64{1, 0}},
	}
	for _, tc := range cases {
		got := t43ReadViaRegistry(t, registry, ArtifactLocator{Path: path}, tc.name)
		t43RequireTensorValues(t, got, tc.dtype, tc.shape, tc.values, 0, 0)
		got.Close()
	}
	file, err := ReadNativeFile(path, DefaultNativeLimits())
	if err != nil {
		t.Fatal(err)
	}
	restored, err := file.StateDict()
	if err != nil {
		t.Fatal(err)
	}
	defer restored.Close()
	value, err := restored.Get("w_f32")
	if err != nil {
		t.Fatal(err)
	}
	defer value.Close()
	t43RequireTensorValues(t, value, "float32", []int64{3}, []float64{1.5, -2, 3}, 0, 0)
}

// TestT43RawManifestRoundTripLossless membuktikan round-trip raw manifest
// lossless termasuk byte-order big-endian dan semantik alias tied-weight
// yang dipertahankan manifest kanonik.
func TestT43RawManifestRoundTripLossless(t *testing.T) {
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	aPayload := float32Raw(1, 2)
	bPayload := make([]byte, 16)
	binary.BigEndian.PutUint64(bPayload[:8], math.Float64bits(1.5))
	binary.BigEndian.PutUint64(bPayload[8:], math.Float64bits(-2))
	cPayload := make([]byte, 8)
	binary.LittleEndian.PutUint32(cPayload[:4], 42)
	negSeven := int32(-7)
	binary.LittleEndian.PutUint32(cPayload[4:], uint32(negSeven))
	tiedPayload := float32Raw(9, 8, 7, 6)
	payloads := map[string][]byte{"a.bin": aPayload, "b.bin": bPayload, "c.bin": cPayload, "embed.bin": tiedPayload}
	for name, payload := range payloads {
		if err := os.WriteFile(filepath.Join(dir, name), payload, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	manifest := RawTensorManifest{
		SchemaVersion: RawTensorManifestSchemaVersion,
		Format:        RawTensorManifestFormat,
		Files: []RawTensorManifestFile{
			{Name: "a.bin", SizeBytes: int64(len(aPayload)), SHA256: fixtureDigest(aPayload)},
			{Name: "b.bin", SizeBytes: int64(len(bPayload)), SHA256: fixtureDigest(bPayload)},
			{Name: "c.bin", SizeBytes: int64(len(cPayload)), SHA256: fixtureDigest(cPayload)},
			{Name: "embed.bin", SizeBytes: int64(len(tiedPayload)), SHA256: fixtureDigest(tiedPayload)},
		},
		Tensors: []RawTensorManifestTensor{
			{Name: "a.weight", File: "a.bin", DType: "float32", Shape: []int64{2}, Layout: "contiguous", ByteOrder: "little", ByteSize: 8, SHA256: fixtureDigest(aPayload)},
			{Name: "b.weight", File: "b.bin", DType: "float64", Shape: []int64{2}, Layout: "contiguous", ByteOrder: "big", ByteSize: 16, SHA256: fixtureDigest(bPayload)},
			{Name: "c.weight", File: "c.bin", DType: "int32", Shape: []int64{2}, Layout: "contiguous", ByteOrder: "little", ByteSize: 8, SHA256: fixtureDigest(cPayload)},
			{Name: "embed.weight", File: "embed.bin", DType: "float32", Shape: []int64{4}, Layout: "contiguous", ByteOrder: "little", ByteSize: 16, SHA256: fixtureDigest(tiedPayload), AliasID: "tie-embedding"},
			{Name: "lm_head.weight", File: "embed.bin", DType: "float32", Shape: []int64{4}, Layout: "contiguous", ByteOrder: "little", ByteSize: 16, SHA256: fixtureDigest(tiedPayload), AliasID: "tie-embedding"},
		},
	}
	data, err := MarshalRawTensorManifest(manifest, DefaultArtifactContractLimits())
	if err != nil {
		t.Fatalf("MarshalRawTensorManifest: %v", err)
	}
	manifestPath := filepath.Join(dir, "manifest.json")
	if err := os.WriteFile(manifestPath, data, 0o600); err != nil {
		t.Fatal(err)
	}
	locator := ArtifactLocator{Path: manifestPath, FormatOverride: ArtifactFormatRawManifest}
	insp, err := InspectArtifact(context.Background(), registry, locator, DefaultArtifactContractLimits())
	if err != nil {
		t.Fatalf("InspectArtifact(raw): %v", err)
	}
	if insp.TensorManifest == nil {
		t.Fatal("raw inspection tanpa TensorManifest")
	}
	aliasByName := make(map[string]string)
	for _, ct := range insp.TensorManifest.Tensors {
		aliasByName[ct.Name] = ct.AliasID
	}
	if aliasByName["embed.weight"] != "tie-embedding" || aliasByName["lm_head.weight"] != "tie-embedding" {
		t.Fatalf("alias tied raw = %q/%q, want tie-embedding keduanya", aliasByName["embed.weight"], aliasByName["lm_head.weight"])
	}
	cases := []struct {
		name   string
		dtype  string
		shape  []int64
		values []float64
	}{
		{"a.weight", "float32", []int64{2}, []float64{1, 2}},
		{"b.weight", "float64", []int64{2}, []float64{1.5, -2}},
		{"c.weight", "int32", []int64{2}, []float64{42, -7}},
		{"embed.weight", "float32", []int64{4}, []float64{9, 8, 7, 6}},
		{"lm_head.weight", "float32", []int64{4}, []float64{9, 8, 7, 6}},
	}
	for _, tc := range cases {
		got := t43ReadViaRegistry(t, registry, locator, tc.name)
		t43RequireTensorValues(t, got, tc.dtype, tc.shape, tc.values, 0, 0)
		got.Close()
	}
}

// t43InteropNonTestSources memuat isi setiap berkas .go non-test paket ini
// untuk pemeriksaan keberadaan writer produksi.
func t43InteropNonTestSources(t *testing.T) []string {
	t.Helper()
	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatal(err)
	}
	var sources []string
	for _, entry := range entries {
		if entry.IsDir() || filepath.Ext(entry.Name()) != ".go" || strings.HasSuffix(entry.Name(), "_test.go") {
			continue
		}
		data, err := os.ReadFile(entry.Name())
		if err != nil {
			t.Fatal(err)
		}
		sources = append(sources, string(data))
	}
	return sources
}

func containsAnySource(sources []string, needle string) bool {
	for _, source := range sources {
		if strings.Contains(source, needle) {
			return true
		}
	}
	return false
}
