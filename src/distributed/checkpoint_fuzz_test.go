package distributed

import (
	"encoding/binary"
	"errors"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

const fuzzDistributedCheckpointMaxBytes = 4096

func fuzzDistributedCheckpointSeed() []byte {
	checkpoint := &DistributedCheckpoint{
		Version:         DefaultDistributedCheckpointVersion,
		RunID:           "run-fuzz",
		Epoch:           1,
		WorldSize:       1,
		Rank:            0,
		Batch:           1,
		Timestamp:       time.Unix(1, 0),
		ModelParams:     []float32{1, 2, 3, 4},
		OptimizerParams: []float32{0.5, 0.25},
		Metadata:        map[string]string{"notes": "fuzz"},
	}
	data, err := checkpoint.MarshalBinary()
	if err != nil {
		panic(err)
	}
	return data
}

func FuzzDistributedCheckpointUnmarshalBinary(f *testing.F) {
	f.Add(fuzzDistributedCheckpointSeed())
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if int64(len(data)) > fuzzDistributedCheckpointMaxBytes {
			return
		}
		var decoded DistributedCheckpoint
		if err := decoded.UnmarshalBinary(data); err != nil {
			return
		}
		// Versi legacy 1 memang diterima UnmarshalBinary sebagai jalur
		// migrasi (lihat TestDistributedCheckpointV1LegacyAndTrailing);
		// invariant yang benar: decode yang sukses hanya menghasilkan
		// versi legacy atau versi saat ini, tidak pernah versi lain.
		if decoded.Version != legacyDistributedCheckpointVersion && decoded.Version != DefaultDistributedCheckpointVersion {
			t.Fatalf("distributed checkpoint version %d tidak didukung", decoded.Version)
		}
		if decoded.WorldSize == 0 || decoded.Rank >= decoded.WorldSize {
			t.Fatalf("distributed checkpoint world size/rank tidak konsisten: world=%d rank=%d", decoded.WorldSize, decoded.Rank)
		}
	})
}

// TestDistributedCheckpointUnmarshalRejectsUnsupportedVersion memastikan
// UnmarshalBinary menolak format versi yang tidak didukung (kebijakan
// penolakan versi lintas versi).
func TestDistributedCheckpointUnmarshalRejectsUnsupportedVersion(t *testing.T) {
	// Minimal biner: version(4) = 999 (tidak didukung). UnmarshalBinary
	// harus menolak sebelum membaca run ID.
	data := make([]byte, 4)
	binary.LittleEndian.PutUint32(data, 999)

	var decoded DistributedCheckpoint
	if err := decoded.UnmarshalBinary(data); err == nil {
		t.Fatal("expected error for unsupported distributed checkpoint version")
	} else if !errors.Is(err, errs.ErrUnsupportedSerializationVersion) {
		t.Fatalf("expected ErrUnsupportedSerializationVersion, got %v", err)
	}
}
