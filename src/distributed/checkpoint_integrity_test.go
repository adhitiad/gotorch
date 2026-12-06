package distributed

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func newIntegrityCheckpoint(version uint32) *DistributedCheckpoint {
	return &DistributedCheckpoint{
		Version:         version,
		RunID:           "run-1",
		Epoch:           3,
		WorldSize:       2,
		Rank:            1,
		Batch:           9,
		DType:           dtype.Float32,
		ModelParams:     []float32{1, 2, 3},
		OptimizerParams: []float32{4, 5},
		Metadata:        map[string]string{"k": "v"},
	}
}

func equalFloat32s(left, right []float32) bool {
	if len(left) != len(right) {
		return false
	}
	for index := range left {
		if left[index] != right[index] {
			return false
		}
	}
	return true
}

func TestDistributedCheckpointV2RoundTrip(t *testing.T) {
	for _, version := range []uint32{0, DefaultDistributedCheckpointVersion} {
		cp := newIntegrityCheckpoint(version)
		data, err := cp.MarshalBinary()
		if err != nil {
			t.Fatalf("MarshalBinary v=%d: %v", version, err)
		}
		decoded := &DistributedCheckpoint{}
		if err := decoded.UnmarshalBinary(data); err != nil {
			t.Fatalf("UnmarshalBinary v=%d: %v", version, err)
		}
		if decoded.Version != DefaultDistributedCheckpointVersion {
			t.Fatalf("Version decoded = %d, want %d", decoded.Version, DefaultDistributedCheckpointVersion)
		}
		if string(decoded.RunID) != "run-1" || decoded.Epoch != 3 || decoded.WorldSize != 2 || decoded.Rank != 1 || decoded.Batch != 9 {
			t.Fatalf("identitas decoded = %q/%d/%d/%d/%d", decoded.RunID, decoded.Epoch, decoded.WorldSize, decoded.Rank, decoded.Batch)
		}
		if !equalFloat32s(decoded.ModelParams, cp.ModelParams) || !equalFloat32s(decoded.OptimizerParams, cp.OptimizerParams) {
			t.Fatalf("params decoded = %v/%v", decoded.ModelParams, decoded.OptimizerParams)
		}
		if decoded.Metadata["k"] != "v" {
			t.Fatalf("metadata decoded = %v", decoded.Metadata)
		}
	}
}

func TestDistributedCheckpointV1LegacyAndTrailing(t *testing.T) {
	cp := newIntegrityCheckpoint(legacyDistributedCheckpointVersion)
	data, err := cp.MarshalBinary()
	if err != nil {
		t.Fatalf("MarshalBinary v1: %v", err)
	}
	decoded := &DistributedCheckpoint{}
	if err := decoded.UnmarshalBinary(data); err != nil {
		t.Fatalf("UnmarshalBinary v1: %v", err)
	}
	if decoded.Version != legacyDistributedCheckpointVersion {
		t.Fatalf("Version decoded = %d, want legacy %d", decoded.Version, legacyDistributedCheckpointVersion)
	}

	trailing := append(append([]byte(nil), data...), 0xAB)
	if err := decoded.UnmarshalBinary(trailing); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("byte sisa pada v1: %v, want ErrInvalidSerialization", err)
	}
}

func TestDistributedCheckpointChecksumRejectsCorruption(t *testing.T) {
	cp := newIntegrityCheckpoint(DefaultDistributedCheckpointVersion)
	valid, err := cp.MarshalBinary()
	if err != nil {
		t.Fatalf("MarshalBinary: %v", err)
	}

	corruptMiddle := append([]byte(nil), valid...)
	corruptMiddle[len(corruptMiddle)/2] ^= 0xFF

	corruptTrailer := append([]byte(nil), valid...)
	corruptTrailer[len(corruptTrailer)-1] ^= 0xFF

	sentinel := &DistributedCheckpoint{Epoch: 77, RunID: "keep"}
	for name, data := range map[string][]byte{"tengah": corruptMiddle, "trailer": corruptTrailer} {
		if err := sentinel.UnmarshalBinary(data); !errors.Is(err, errs.ErrInvalidSerialization) {
			t.Fatalf("%s korup: %v, want ErrInvalidSerialization", name, err)
		}
		if sentinel.Epoch != 77 || string(sentinel.RunID) != "keep" {
			t.Fatalf("%s korup mengubah receiver: Epoch=%d RunID=%q", name, sentinel.Epoch, sentinel.RunID)
		}
	}

	if err := sentinel.UnmarshalBinary(valid[:len(valid)-5]); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("terpotong: %v, want ErrInvalidSerialization", err)
	}
}

func TestDistributedSamplerStateRoundTrip(t *testing.T) {
	original, err := NewDistributedSampler(2, 1, 10, ShardInterleaved, 42, true, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}
	original.SetEpoch(5)

	data, err := original.MarshalState()
	if err != nil {
		t.Fatalf("MarshalState: %v", err)
	}

	restored, err := NewDistributedSampler(2, 0, 4, ShardContiguous, 999, false, true)
	if err != nil {
		t.Fatalf("NewDistributedSampler restored: %v", err)
	}
	if err := restored.UnmarshalState(data); err != nil {
		t.Fatalf("UnmarshalState: %v", err)
	}
	if restored.Seed != original.Seed {
		t.Fatalf("Seed restored = %d, want %d", restored.Seed, original.Seed)
	}
	wantIndices := original.Indices()
	gotIndices := restored.Indices()
	if len(gotIndices) != len(wantIndices) {
		t.Fatalf("Indices restored = %v, want %v", gotIndices, wantIndices)
	}
	for index := range wantIndices {
		if gotIndices[index] != wantIndices[index] {
			t.Fatalf("Indices restored = %v, want %v", gotIndices, wantIndices)
		}
	}

	corrupt := append([]byte(nil), data...)
	corrupt[0] = 'X'
	if err := restored.UnmarshalState(corrupt); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("magic korup: %v, want ErrInvalidSerialization", err)
	}
	if err := restored.UnmarshalState(data[:10]); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("terpotong: %v, want ErrInvalidSerialization", err)
	}
}

func TestDistributedCheckpointSamplerMetadata(t *testing.T) {
	cp := newIntegrityCheckpoint(DefaultDistributedCheckpointVersion)
	state, err := cp.SamplerState()
	if err != nil {
		t.Fatalf("SamplerState kosong: %v", err)
	}
	if state != nil {
		t.Fatalf("SamplerState kosong = %v, want nil", state)
	}

	payload := []byte{9, 8, 7, 6}
	if err := cp.SetSamplerState(payload); err != nil {
		t.Fatalf("SetSamplerState: %v", err)
	}
	got, err := cp.SamplerState()
	if err != nil {
		t.Fatalf("SamplerState: %v", err)
	}
	if len(got) != len(payload) {
		t.Fatalf("SamplerState = %v, want %v", got, payload)
	}
	for index := range payload {
		if got[index] != payload[index] {
			t.Fatalf("SamplerState = %v, want %v", got, payload)
		}
	}

	if err := cp.SetSamplerState(make([]byte, maxSamplerStateMetadataBytes+1)); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("state raksasa: %v, want ErrInvalidArgument", err)
	}

	cp.Metadata[SamplerStateMetadataKey] = "zz"
	if _, err := cp.SamplerState(); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("hex korup: %v, want ErrInvalidSerialization", err)
	}
}
