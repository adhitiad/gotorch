package training

import (
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

// TestCheckpointV4AdapterStateRoundTrip mempin format v4 (TASK_35):
// AdapterState terbawa persis, manifest melaporkannya, dan layout
// v3 eksplisit tetap terbaca sebagai checkpoint tanpa adapter.
func TestCheckpointV4AdapterStateRoundTrip(t *testing.T) {
	module := newTestCheckpointModule(t)
	model, err := modelState(module)
	if err != nil {
		t.Fatalf("StateDictOf: %v", err)
	}
	cp := NewCheckpoint(2, 16, 0.01, 7, model)
	cp.Optimizer = []byte{9, 9}
	cp.WithAdapterState([]byte{1, 2, 3, 4, 5})
	cp.WithMetadata("notes", "v4")

	data, err := cp.MarshalBinary()
	if err != nil {
		t.Fatalf("MarshalBinary: %v", err)
	}
	decoded := &Checkpoint{}
	if err := decoded.UnmarshalBinary(data); err != nil {
		t.Fatalf("UnmarshalBinary: %v", err)
	}
	if decoded.Version != 4 {
		t.Fatalf("Version = %d, want 4", decoded.Version)
	}
	if len(decoded.AdapterState) != 5 || decoded.AdapterState[4] != 5 {
		t.Fatalf("AdapterState = %v", decoded.AdapterState)
	}
	manifest := decoded.Manifest()
	if !manifest.HasAdapterState || !manifest.IntegrityProtected {
		t.Fatalf("Manifest = %+v, want HasAdapterState+IntegrityProtected", manifest)
	}

	// Tamper pada payload v4 terdeteksi trailer checksum.
	corrupt := append([]byte(nil), data...)
	corrupt[len(corrupt)-40] ^= 0xFF
	if err := decoded.UnmarshalBinary(corrupt); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("korupsi payload v4: %v, want ErrInvalidSerialization", err)
	}
}

// TestCheckpointRejectsNegativeEpochStep mempin temuan fuzz
// FuzzTrainingCheckpointUnmarshalBinary: file dengan checksum valid
// tetapi epoch/step negatif harus ditolak parser, bukan diteruskan
// ke resume sebagai progres negatif.
func TestCheckpointRejectsNegativeEpochStep(t *testing.T) {
	module := newTestCheckpointModule(t)
	model, err := modelState(module)
	if err != nil {
		t.Fatalf("StateDictOf: %v", err)
	}
	cp := NewCheckpoint(1, 8, 0.01, 42, model)
	data, err := cp.MarshalBinary()
	if err != nil {
		t.Fatalf("MarshalBinary: %v", err)
	}
	craft := func(epoch, step int64) []byte {
		mutated := append([]byte(nil), data...)
		// layout: magic(8) + version(4) + epoch(8) + step(8)
		binary.LittleEndian.PutUint64(mutated[12:20], uint64(epoch))
		binary.LittleEndian.PutUint64(mutated[20:28], uint64(step))
		sum := sha256.Sum256(mutated[:len(mutated)-sha256.Size])
		copy(mutated[len(mutated)-sha256.Size:], sum[:])
		return mutated
	}
	for name, mutated := range map[string][]byte{
		"epoch negatif": craft(-1, 8),
		"step negatif":  craft(1, -1),
	} {
		decoded := &Checkpoint{}
		if err := decoded.UnmarshalBinary(mutated); !errors.Is(err, errs.ErrInvalidSerialization) {
			t.Fatalf("%s: %v, want ErrInvalidSerialization", name, err)
		}
	}
	// Nilai nol tetap sah.
	okData := craft(0, 0)
	decoded := &Checkpoint{}
	if err := decoded.UnmarshalBinary(okData); err != nil {
		t.Fatalf("epoch/step nol harus diterima: %v", err)
	}
}

func TestCheckpointV3ExplicitLayoutStillReads(t *testing.T) {
	module := newTestCheckpointModule(t)
	model, err := modelState(module)
	if err != nil {
		t.Fatalf("StateDictOf: %v", err)
	}
	cp := NewCheckpoint(1, 8, 0.01, 42, model)
	cp.Version = 3
	cp.WithSchedulerState([]byte{7})
	cp.WithAdapterState([]byte{1, 2, 3}) // harus diabaikan pada layout v3

	data, err := cp.MarshalBinary()
	if err != nil {
		t.Fatalf("MarshalBinary v3: %v", err)
	}
	decoded := &Checkpoint{}
	if err := decoded.UnmarshalBinary(data); err != nil {
		t.Fatalf("UnmarshalBinary v3: %v", err)
	}
	if decoded.Version != 3 {
		t.Fatalf("Version = %d, want 3", decoded.Version)
	}
	if len(decoded.AdapterState) != 0 {
		t.Fatalf("AdapterState v3 = %v, want kosong (layout v3 tidak menulisnya)", decoded.AdapterState)
	}
	if len(decoded.SchedulerState) != 1 || decoded.SchedulerState[0] != 7 {
		t.Fatalf("SchedulerState = %v", decoded.SchedulerState)
	}
	if !decoded.Manifest().IntegrityProtected {
		t.Fatal("manifest v3 harus tetap IntegrityProtected (trailer ada sejak v3)")
	}
}
