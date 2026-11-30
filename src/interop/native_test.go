package interop

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/training"
)

func TestNativeLimitsValidation(t *testing.T) {
	limits := DefaultNativeLimits()
	if err := limits.Validate(); err != nil {
		t.Fatalf("default limits: %v", err)
	}
	limits.MaxHeaderBytes = limits.MaxFileBytes + 1
	if err := limits.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("inconsistent limits error = %v, want ErrInvalidArgument", err)
	}
}

func nativeState(t *testing.T) *nn.StateDict {
	t.Helper()
	state := nn.NewStateDict()
	value := mustTensor(t, []float32{1.5, -2, 3}, 3)
	if err := state.Put("weight", value); err != nil {
		t.Fatalf("state.Put: %v", err)
	}
	_ = value.Close()
	return state
}

func TestNativeStateRoundTrip(t *testing.T) {
	state := nativeState(t)
	defer state.Close()

	metadata := map[string]string{"architecture": "toy", "dtype": "float32"}
	first, err := MarshalNativeState(state, metadata, DefaultNativeLimits())
	if err != nil {
		t.Fatalf("MarshalNativeState: %v", err)
	}
	again, err := MarshalNativeState(state, metadata, DefaultNativeLimits())
	if err != nil {
		t.Fatalf("repeat MarshalNativeState: %v", err)
	}
	if string(first) != string(again) {
		t.Fatal("MarshalNativeState is not deterministic")
	}

	file, err := ParseNative(first, DefaultNativeLimits())
	if err != nil {
		t.Fatalf("ParseNative: %v", err)
	}
	if file.Version != nativeVersion || file.Kind != NativeKindState || file.PayloadVersion != NativeStatePayloadVersion {
		t.Fatalf("native header = %+v", file)
	}
	if got := file.CustomMetadata(); got["architecture"] != "toy" || got["dtype"] != "float32" {
		t.Fatalf("metadata = %+v", got)
	}
	if len(file.PayloadDigest()) != hex.EncodedLen(32) {
		t.Fatalf("payload digest = %q", file.PayloadDigest())
	}
	if err := file.Verify(); err != nil {
		t.Fatalf("Verify: %v", err)
	}

	payload := file.Payload()
	original := payload[0]
	payload[0] = original ^ 0xff
	if againPayload := file.Payload(); againPayload[0] != original {
		t.Fatal("Payload returned aliased state")
	}

	restored, err := file.StateDict()
	if err != nil {
		t.Fatalf("StateDict: %v", err)
	}
	defer restored.Close()
	value, err := restored.Get("weight")
	if err != nil {
		t.Fatalf("Get(weight): %v", err)
	}
	defer value.Close()
	values, err := tensor.Read[float32](value)
	if err != nil {
		t.Fatalf("tensor.Read: %v", err)
	}
	if len(values) != 3 || values[0] != 1.5 || values[1] != -2 || values[2] != 3 {
		t.Fatalf("restored values = %v", values)
	}
}

func TestNativeCheckpointRoundTrip(t *testing.T) {
	state := nativeState(t)
	defer state.Close()
	checkpoint := training.NewCheckpoint(2, 9, 0.01, 42, state)
	checkpoint.Optimizer = []byte{1, 2, 3}
	checkpoint.Metadata["tag"] = "roundtrip"

	data, err := MarshalNativeCheckpoint(checkpoint, map[string]string{"source": "test"}, DefaultNativeLimits())
	if err != nil {
		t.Fatalf("MarshalNativeCheckpoint: %v", err)
	}
	file, err := ParseNative(data, DefaultNativeLimits())
	if err != nil {
		t.Fatalf("ParseNative: %v", err)
	}
	if file.Kind != NativeKindCheckpoint || file.PayloadVersion != checkpoint.Version {
		t.Fatalf("checkpoint header = %+v", file)
	}
	restored, err := file.Checkpoint()
	if err != nil {
		t.Fatalf("Checkpoint: %v", err)
	}
	if restored.Epoch != 2 || restored.Step != 9 || restored.LearningRate != 0.01 || restored.RNGSeed != 42 {
		t.Fatalf("restored checkpoint = %+v", restored)
	}
	if string(restored.Optimizer) != string(checkpoint.Optimizer) || restored.Metadata["tag"] != "roundtrip" {
		t.Fatalf("restored checkpoint state = %+v", restored)
	}
	modelValue, err := restored.Model.Get("weight")
	if err != nil {
		t.Fatalf("checkpoint model weight: %v", err)
	}
	_ = modelValue.Close()
}

func buildNativeBytes(header string, payload []byte) []byte {
	digest := sha256.Sum256([]byte(header))
	data := make([]byte, nativePrefixBytes)
	copy(data, nativeMagic[:])
	binary.LittleEndian.PutUint32(data[nativeMagicBytes:nativeMagicBytes+4], nativeVersion)
	binary.LittleEndian.PutUint32(data[nativeMagicBytes+4:nativeMagicBytes+8], uint32(len(header)))
	copy(data[nativeMagicBytes+8:nativePrefixBytes], digest[:])
	data = append(data, []byte(header)...)
	return append(data, payload...)
}

func validNativeHeader(payload []byte, extra string) string {
	digest := sha256.Sum256(payload)
	return fmt.Sprintf(`{"kind":"nn.StateDict","payload_version":1,"payload_bytes":%d,"payload_sha256":"%s"%s}`, len(payload), hex.EncodeToString(digest[:]), extra)
}

func TestNativeRejectsCorruption(t *testing.T) {
	state := nativeState(t)
	defer state.Close()
	data, err := MarshalNativeState(state, nil, DefaultNativeLimits())
	if err != nil {
		t.Fatalf("MarshalNativeState: %v", err)
	}

	headerCorrupt := append([]byte(nil), data...)
	headerCorrupt[16] ^= 0xff
	if _, err := ParseNative(headerCorrupt, DefaultNativeLimits()); !errors.Is(err, ErrIntegrityMismatch) {
		t.Fatalf("header corruption error = %v, want ErrIntegrityMismatch", err)
	}

	payloadCorrupt := append([]byte(nil), data...)
	payloadCorrupt[len(payloadCorrupt)-1] ^= 0xff
	if _, err := ParseNative(payloadCorrupt, DefaultNativeLimits()); !errors.Is(err, ErrIntegrityMismatch) {
		t.Fatalf("payload corruption error = %v, want ErrIntegrityMismatch", err)
	}

	truncated := data[:nativePrefixBytes-1]
	if _, err := ParseNative(truncated, DefaultNativeLimits()); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("truncated error = %v, want ErrInvalidSerialization", err)
	}

	badMagic := append([]byte(nil), data...)
	badMagic[0] = 'X'
	if _, err := ParseNative(badMagic, DefaultNativeLimits()); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("bad magic error = %v, want ErrInvalidSerialization", err)
	}

	badVersion := append([]byte(nil), data...)
	binary.LittleEndian.PutUint32(badVersion[nativeMagicBytes:nativeMagicBytes+4], 2)
	if _, err := ParseNative(badVersion, DefaultNativeLimits()); !errors.Is(err, errs.ErrUnsupportedSerializationVersion) {
		t.Fatalf("bad version error = %v, want ErrUnsupportedSerializationVersion", err)
	}

	trailing := append(append([]byte(nil), data...), 1)
	if _, err := ParseNative(trailing, DefaultNativeLimits()); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("trailing payload error = %v, want ErrInvalidSerialization", err)
	}
}

func TestNativeRejectsMalformedHeaders(t *testing.T) {
	payload := []byte("payload")
	cases := []struct {
		name   string
		header string
		want   error
	}{
		{"not object", `[]`, errs.ErrInvalidSerialization},
		{"duplicate key", validNativeHeader(payload, `,"kind":"training.Checkpoint"`), errs.ErrInvalidSerialization},
		{"unknown field", validNativeHeader(payload, `,"extra":1`), errs.ErrInvalidSerialization},
		{"missing kind", func() string {
			checksum := sha256.Sum256(payload)
			return fmt.Sprintf(`{"payload_version":1,"payload_bytes":%d,"payload_sha256":"%s"}`, len(payload), hex.EncodeToString(checksum[:]))
		}(), errs.ErrInvalidSerialization},
		{"bad metadata", validNativeHeader(payload, `,"metadata":{"k":7}`), errs.ErrInvalidSerialization},
		{"duplicate metadata", validNativeHeader(payload, `,"metadata":{"k":"v","k":"v2"}`), errs.ErrInvalidSerialization},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := ParseNative(buildNativeBytes(tc.header, payload), DefaultNativeLimits()); !errors.Is(err, tc.want) {
				t.Fatalf("ParseNative error = %v, want %v", err, tc.want)
			}
		})
	}
}

func TestNativeEnforcesLimits(t *testing.T) {
	state := nativeState(t)
	defer state.Close()
	limits := DefaultNativeLimits()
	limits.MaxStringBytes = 4
	if _, err := MarshalNativeState(state, map[string]string{"long": "value"}, limits); !IsResourceLimit(err) {
		t.Fatalf("string limit error = %v, want ResourceLimitError", err)
	}

	limits = DefaultNativeLimits()
	limits.MaxMetadataEntries = 1
	metadata := map[string]string{"a": "1", "b": "2"}
	if _, err := MarshalNativeState(state, metadata, limits); !IsResourceLimit(err) {
		t.Fatalf("metadata limit error = %v, want ResourceLimitError", err)
	}

	limits = DefaultNativeLimits()
	limits.MaxPayloadBytes = 1
	if _, err := MarshalNativeState(state, nil, limits); !IsResourceLimit(err) {
		t.Fatalf("payload limit error = %v, want ResourceLimitError", err)
	}

	limits = DefaultNativeLimits()
	limits.MaxFileBytes = 16
	limits.MaxHeaderBytes = 16
	limits.MaxPayloadBytes = 16
	if _, err := MarshalNativeState(state, nil, limits); !IsResourceLimit(err) {
		t.Fatalf("file limit error = %v, want ResourceLimitError", err)
	}

	data, err := MarshalNativeState(state, nil, DefaultNativeLimits())
	if err != nil {
		t.Fatalf("MarshalNativeState: %v", err)
	}
	limits = DefaultNativeLimits()
	limits.MaxFileBytes = 1
	limits.MaxHeaderBytes = 1
	limits.MaxPayloadBytes = 1
	if _, err := ParseNative(data, limits); !IsResourceLimit(err) {
		t.Fatalf("parse file limit error = %v, want ResourceLimitError", err)
	}
}

func TestNativeKindAndAccessValidation(t *testing.T) {
	if err := NativeKind("unknown").Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("kind error = %v, want ErrInvalidArgument", err)
	}
	if _, err := MarshalNative(NativeKindState, 0, []byte("x"), nil, DefaultNativeLimits()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("zero payload version error = %v, want ErrInvalidArgument", err)
	}
	if _, err := MarshalNativeState(nil, nil, DefaultNativeLimits()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil state error = %v, want ErrInvalidArgument", err)
	}
	if _, err := MarshalNativeCheckpoint(nil, nil, DefaultNativeLimits()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil checkpoint error = %v, want ErrInvalidArgument", err)
	}

	state := nativeState(t)
	defer state.Close()
	data, err := MarshalNativeState(state, nil, DefaultNativeLimits())
	if err != nil {
		t.Fatalf("MarshalNativeState: %v", err)
	}
	file, err := ParseNative(data, DefaultNativeLimits())
	if err != nil {
		t.Fatalf("ParseNative: %v", err)
	}
	if _, err := file.Checkpoint(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("wrong kind error = %v, want ErrInvalidArgument", err)
	}
	file.PayloadVersion = NativeStatePayloadVersion + 1
	if _, err := file.StateDict(); !errors.Is(err, errs.ErrUnsupportedSerializationVersion) {
		t.Fatalf("payload version error = %v, want ErrUnsupportedSerializationVersion", err)
	}
}

func TestNativeFileReadWrite(t *testing.T) {
	state := nativeState(t)
	defer state.Close()
	path := filepath.Join(t.TempDir(), "model.gotmodel")
	if err := WriteNativeStateFile(path, state, map[string]string{"source": "test"}, DefaultNativeLimits()); err != nil {
		t.Fatalf("WriteNativeStateFile: %v", err)
	}
	file, err := ReadNativeFile(path, DefaultNativeLimits())
	if err != nil {
		t.Fatalf("ReadNativeFile: %v", err)
	}
	restored, err := file.StateDict()
	if err != nil {
		t.Fatalf("StateDict: %v", err)
	}
	defer restored.Close()
	if _, err := restored.Get("weight"); err != nil {
		t.Fatalf("restored file is missing weight: %v", err)
	}

	invalidPath := filepath.Join(t.TempDir(), "invalid.gotmodel")
	if err := os.WriteFile(invalidPath, []byte(strings.Repeat("x", 100)), 0o644); err != nil {
		t.Fatalf("write second invalid file: %v", err)
	}
	limits := DefaultNativeLimits()
	limits.MaxFileBytes = 8
	limits.MaxHeaderBytes = 8
	limits.MaxPayloadBytes = 8
	if _, err := ReadNativeFile(invalidPath, limits); !IsResourceLimit(err) {
		t.Fatalf("read file limit error = %v, want ResourceLimitError", err)
	}
}
