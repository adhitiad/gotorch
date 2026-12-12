package interop

import (
	"encoding/binary"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestSafetensorsLimitsValidation(t *testing.T) {
	limits := DefaultSafetensorsLimits()
	if err := limits.Validate(); err != nil {
		t.Fatalf("default limits: %v", err)
	}
	limits.MaxHeaderBytes = limits.MaxFileBytes + 1
	if err := limits.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("inconsistent limits error = %v, want ErrInvalidArgument", err)
	}
	for name, mutate := range map[string]func(*SafetensorsLimits){
		"zero dimension": func(l *SafetensorsLimits) { l.MaxDimension = 0 },
		"zero metadata":  func(l *SafetensorsLimits) { l.MaxMetadataBytes = 0 },
	} {
		limits := DefaultSafetensorsLimits()
		mutate(&limits)
		if err := limits.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("%s error = %v, want ErrInvalidArgument", name, err)
		}
	}
}

func TestSafetensorsRoundTripAllSupportedDtypes(t *testing.T) {
	limits := DefaultSafetensorsLimits()
	entries := []SafetensorsWriteEntry{
		{Name: "flag", Tensor: mustTensor(t, []bool{true, false, true}, 3)},
		{Name: "i8", Tensor: mustTensor(t, []int8{-1, 2}, 2)},
		{Name: "u8", Tensor: mustTensor(t, []uint8{1, 255}, 2)},
		{Name: "i16", Tensor: mustTensor(t, []int16{-300, 300}, 2)},
		{Name: "u16", Tensor: mustTensor(t, []uint16{7, 65535}, 2)},
		{Name: "i32", Tensor: mustTensor(t, []int32{-70000, 70000}, 2)},
		{Name: "u32", Tensor: mustTensor(t, []uint32{11, 4294967295}, 2)},
		{Name: "i64", Tensor: mustTensor(t, []int64{-1 << 40, 1 << 40}, 2)},
		{Name: "u64", Tensor: mustTensor(t, []uint64{1, 1 << 63}, 2)},
		{Name: "f16", Tensor: mustTensor(t, []tensor.Float16Bits{0, 15360, 20224}, 3)},
		{Name: "bf16", Tensor: mustTensor(t, []tensor.BFloat16Bits{0, 16256, 16672}, 3)},
		{Name: "f32", Tensor: mustTensor(t, []float32{1.25, -2.5, 0}, 3)},
		{Name: "f64", Tensor: mustTensor(t, []float64{1.125, -3.75, 0}, 3)},
		{Name: "scalar", Tensor: mustTensor(t, []float32{42})},
		{Name: "empty", Tensor: mustTensor(t, []float32{}, 0, 2)},
	}
	for _, entry := range entries {
		defer entry.Tensor.Close()
	}

	metadata := map[string]string{"format": "gotorch-test", "version": "1"}
	data, err := MarshalSafetensors(entries, metadata, limits)
	if err != nil {
		t.Fatalf("MarshalSafetensors: %v", err)
	}
	again, err := MarshalSafetensors(entries, metadata, limits)
	if err != nil {
		t.Fatalf("repeat MarshalSafetensors: %v", err)
	}
	if string(data) != string(again) {
		t.Fatal("MarshalSafetensors is not deterministic")
	}

	file, err := ParseSafetensors(data, limits)
	if err != nil {
		t.Fatalf("ParseSafetensors: %v", err)
	}
	if got := file.CustomMetadata(); got["format"] != "gotorch-test" || got["version"] != "1" {
		t.Fatalf("custom metadata = %+v", got)
	}
	if len(file.Names()) != len(entries) {
		t.Fatalf("tensor count = %d, want %d", len(file.Names()), len(entries))
	}

	assertTensorValues[bool](t, file, "flag", []bool{true, false, true})
	assertTensorValues[int8](t, file, "i8", []int8{-1, 2})
	assertTensorValues[uint8](t, file, "u8", []uint8{1, 255})
	assertTensorValues[int16](t, file, "i16", []int16{-300, 300})
	assertTensorValues[uint16](t, file, "u16", []uint16{7, 65535})
	assertTensorValues[int32](t, file, "i32", []int32{-70000, 70000})
	assertTensorValues[uint32](t, file, "u32", []uint32{11, 4294967295})
	assertTensorValues[int64](t, file, "i64", []int64{-1 << 40, 1 << 40})
	assertTensorValues[uint64](t, file, "u64", []uint64{1, 1 << 63})
	assertTensorValues[tensor.Float16Bits](t, file, "f16", []tensor.Float16Bits{0, 15360, 20224})
	assertTensorValues[tensor.BFloat16Bits](t, file, "bf16", []tensor.BFloat16Bits{0, 16256, 16672})
	assertTensorValues[float32](t, file, "f32", []float32{1.25, -2.5, 0})
	assertTensorValues[float64](t, file, "f64", []float64{1.125, -3.75, 0})
	assertTensorValues[float32](t, file, "scalar", []float32{42})
	assertTensorValues[float32](t, file, "empty", []float32{})

	entry, ok := file.Metadata("f32")
	if !ok || entry.DType != dtype.Float32 {
		t.Fatalf("f32 metadata = %+v, found=%t", entry, ok)
	}
	raw, err := file.Bytes("f32")
	if err != nil {
		t.Fatalf("Bytes: %v", err)
	}
	original := raw[0]
	raw[0] = original ^ 0xff
	againRaw, err := file.Bytes("f32")
	if err != nil {
		t.Fatalf("repeat Bytes: %v", err)
	}
	if againRaw[0] != original {
		t.Fatal("Bytes returned aliased payload")
	}
}

func mustTensor[T tensor.Element](t *testing.T, values []T, dims ...int64) *tensor.Tensor {
	t.Helper()
	result, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	return result
}

func assertTensorValues[T tensor.Element](t *testing.T, file *SafetensorsFile, name string, want []T) {
	t.Helper()
	value, err := file.Tensor(name)
	if err != nil {
		t.Fatalf("Tensor(%q): %v", name, err)
	}
	defer value.Close()
	got, err := tensor.Read[T](value)
	if err != nil {
		t.Fatalf("tensor.Read(%q): %v", name, err)
	}
	if len(got) != len(want) {
		t.Fatalf("%s length = %d, want %d", name, len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("%s[%d] = %v, want %v", name, i, got[i], want[i])
		}
	}
}

func TestSafetensorsFileReadWrite(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "weights.safetensors")
	value := mustTensor(t, []float32{1, 2, 3}, 3)
	defer value.Close()

	entries := []SafetensorsWriteEntry{{Name: "weight", Tensor: value}}
	if err := WriteSafetensorsFile(path, entries, nil, DefaultSafetensorsLimits()); err != nil {
		t.Fatalf("WriteSafetensorsFile: %v", err)
	}
	file, err := ReadSafetensorsFile(path, DefaultSafetensorsLimits())
	if err != nil {
		t.Fatalf("ReadSafetensorsFile: %v", err)
	}
	assertTensorValues[float32](t, file, "weight", []float32{1, 2, 3})
}

func buildSafetensorsBytes(header string, payload []byte) []byte {
	data := make([]byte, safetensorsHeaderPrefixBytes)
	binary.LittleEndian.PutUint64(data, uint64(len(header)))
	data = append(data, []byte(header)...)
	return append(data, payload...)
}

func TestReadSafetensorsNamesWithoutPayload(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "weights.safetensors")
	first := mustTensor(t, []float32{1, 2, 3}, 3)
	defer first.Close()
	second := mustTensor(t, []float64{4, 5}, 1, 2)
	defer second.Close()
	entries := []SafetensorsWriteEntry{
		{Name: "zeta", Tensor: first},
		{Name: "alpha", Tensor: second},
	}
	if err := WriteSafetensorsFile(path, entries, nil, DefaultSafetensorsLimits()); err != nil {
		t.Fatalf("WriteSafetensorsFile: %v", err)
	}
	names, err := ReadSafetensorsNames(path, DefaultSafetensorsLimits())
	if err != nil {
		t.Fatalf("ReadSafetensorsNames: %v", err)
	}
	if len(names) != 2 || names[0] != "alpha" || names[1] != "zeta" {
		t.Fatalf("names = %v, want [alpha zeta] sorted", names)
	}

	// Header rusak/terpotong harus ditolak tanpa membaca payload.
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	data = append(data[:safetensorsHeaderPrefixBytes], data[safetensorsHeaderPrefixBytes:safetensorsHeaderPrefixBytes+2]...)
	broken := filepath.Join(dir, "broken.safetensors")
	if err := os.WriteFile(broken, data, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadSafetensorsNames(broken, DefaultSafetensorsLimits()); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("truncated header error = %v, want ErrInvalidSerialization", err)
	}
}

func TestSafetensorsRejectsMalformedHeaders(t *testing.T) {
	limits := DefaultSafetensorsLimits()
	cases := []struct {
		name    string
		data    []byte
		wantErr error
	}{
		{"truncated prefix", []byte{1, 2, 3}, errs.ErrInvalidSerialization},
		{"header too long", buildSafetensorsBytes(`{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`, make([]byte, 4)), errs.ErrInvalidSerialization},
		{"duplicate key", buildSafetensorsBytes(`{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`, make([]byte, 4)), errs.ErrInvalidSerialization},
		{"unknown field", buildSafetensorsBytes(`{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4],"extra":1}}`, make([]byte, 4)), errs.ErrInvalidSerialization},
		{"unsupported dtype", buildSafetensorsBytes(`{"a":{"dtype":"F8_E8M0","shape":[1],"data_offsets":[0,1]}}`, make([]byte, 1)), errs.ErrUnsupportedDType},
		{"byte mismatch", buildSafetensorsBytes(`{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}`, make([]byte, 4)), errs.ErrInvalidSerialization},
		{"negative offset", buildSafetensorsBytes(`{"a":{"dtype":"F32","shape":[1],"data_offsets":[-1,3]}}`, make([]byte, 4)), errs.ErrInvalidSerialization},
		{"trailing header", buildSafetensorsBytes(`{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}} {}`, make([]byte, 4)), errs.ErrInvalidSerialization},
		{"bad metadata", buildSafetensorsBytes(`{"__metadata__":{"k":7}}`, nil), errs.ErrInvalidSerialization},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			data := tc.data
			if tc.name == "header too long" {
				small := limits
				small.MaxHeaderBytes = 8
				_, err := ParseSafetensors(data, small)
				if !IsResourceLimit(err) {
					t.Fatalf("header limit error = %v, want ResourceLimitError", err)
				}
				return
			}
			if _, err := ParseSafetensors(data, limits); !errors.Is(err, tc.wantErr) {
				t.Fatalf("ParseSafetensors error = %v, want %v", err, tc.wantErr)
			}
		})
	}
}

func TestSafetensorsRejectsOffsetGapsAndOverlaps(t *testing.T) {
	header := `{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[4,8]},"c":{"dtype":"F32","shape":[1],"data_offsets":[9,13]}}`
	data := buildSafetensorsBytes(header, make([]byte, 13))
	if _, err := ParseSafetensors(data, DefaultSafetensorsLimits()); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("gap error = %v, want ErrInvalidSerialization", err)
	}

	overlap := `{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[2,6]}}`
	data = buildSafetensorsBytes(overlap, make([]byte, 6))
	if _, err := ParseSafetensors(data, DefaultSafetensorsLimits()); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("overlap error = %v, want ErrInvalidSerialization", err)
	}
}

func TestSafetensorsEnforcesLimits(t *testing.T) {
	limits := DefaultSafetensorsLimits()
	limits.MaxTensors = 1
	first := mustTensor(t, []float32{1}, 1)
	second := mustTensor(t, []float32{2}, 1)
	defer first.Close()
	defer second.Close()
	entries := []SafetensorsWriteEntry{{Name: "a", Tensor: first}, {Name: "b", Tensor: second}}
	if _, err := MarshalSafetensors(entries, nil, limits); !IsResourceLimit(err) {
		t.Fatalf("tensor count limit error = %v, want ResourceLimitError", err)
	}

	limits = DefaultSafetensorsLimits()
	limits.MaxElements = 1
	entry := []SafetensorsWriteEntry{{Name: "a", Tensor: mustTensor(t, []float32{1, 2}, 2)}}
	defer entry[0].Tensor.Close()
	if _, err := MarshalSafetensors(entry, nil, limits); !IsResourceLimit(err) {
		t.Fatalf("element limit error = %v, want ResourceLimitError", err)
	}

	limits = DefaultSafetensorsLimits()
	limits.MaxStringBytes = 4
	data := buildSafetensorsBytes(`{"__metadata__":{"key":"value"}}`, nil)
	if _, err := ParseSafetensors(data, limits); !IsResourceLimit(err) {
		t.Fatalf("string limit error = %v, want ResourceLimitError", err)
	}
}

func TestSafetensorsRejectsUnsupportedWriteInput(t *testing.T) {
	value := mustTensor(t, []complex64{1}, 1)
	defer value.Close()
	entries := []SafetensorsWriteEntry{{Name: "complex", Tensor: value}}
	if _, err := MarshalSafetensors(entries, nil, DefaultSafetensorsLimits()); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("complex dtype error = %v, want ErrUnsupportedDType", err)
	}
	entries = []SafetensorsWriteEntry{{Name: strings.Repeat("x", 4097), Tensor: mustTensor(t, []float32{1}, 1)}}
	defer entries[0].Tensor.Close()
	if _, err := MarshalSafetensors(entries, nil, DefaultSafetensorsLimits()); !IsResourceLimit(err) {
		t.Fatalf("name length error = %v, want ResourceLimitError", err)
	}
	if _, err := ParseSafetensors(buildSafetensorsBytes(`{}`, make([]byte, 1)), DefaultSafetensorsLimits()); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("unused payload error = %v, want ErrInvalidSerialization", err)
	}
}

func TestSafetensorsReadFileEnforcesFileLimit(t *testing.T) {
	path := filepath.Join(t.TempDir(), "large.safetensors")
	if err := os.WriteFile(path, buildSafetensorsBytes(`{}`, nil), 0o644); err != nil {
		t.Fatalf("write file: %v", err)
	}
	limits := DefaultSafetensorsLimits()
	limits.MaxFileBytes = 1
	limits.MaxHeaderBytes = 1
	if _, err := ReadSafetensorsFile(path, limits); !IsResourceLimit(err) {
		t.Fatalf("file limit error = %v, want ResourceLimitError", err)
	}
}
