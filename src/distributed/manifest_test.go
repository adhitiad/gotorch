package distributed

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

func newTestManifest(t *testing.T) *CheckpointManifest {
	t.Helper()
	checkpoint := &DistributedCheckpoint{
		Version:         DefaultDistributedCheckpointVersion,
		RunID:           "run-1",
		Epoch:           4,
		WorldSize:       3,
		Rank:            1,
		Batch:           12,
		Timestamp:       time.Unix(1_700_000_000, 0),
		ModelParams:     []float32{3, 4, 5},
		OptimizerParams: []float32{30, 31},
	}
	manifest, err := NewCheckpointManifest(
		checkpoint,
		CheckpointSharding{Strategy: ShardLayoutContiguous, TotalParameters: 8, TotalOptimizerElements: 6},
		7,
		DefaultShardRecoveryLimits(8),
	)
	if err != nil {
		t.Fatalf("NewCheckpointManifest: %v", err)
	}
	return manifest
}

func TestCheckpointManifestConstruction(t *testing.T) {
	manifest := newTestManifest(t)
	if manifest.Version != CheckpointManifestVersion {
		t.Fatalf("version = %d, want %d", manifest.Version, CheckpointManifestVersion)
	}
	if manifest.WorldSize != 3 || manifest.Rank != 1 || manifest.Epoch != 4 || manifest.Batch != 12 {
		t.Fatalf("unexpected identity fields: %+v", manifest)
	}
	if manifest.ShardingStrategy != "contiguous" {
		t.Fatalf("strategy = %q, want contiguous", manifest.ShardingStrategy)
	}
	if !manifest.Resumable {
		t.Fatal("new manifest should be resumable")
	}
	if len(manifest.Shards) != 3 {
		t.Fatalf("shard count = %d, want 3", len(manifest.Shards))
	}
	wantLengths := []int64{3, 3, 2}
	for rank, want := range wantLengths {
		if manifest.Shards[rank].Rank != uint32(rank) || manifest.Shards[rank].ParameterElements != want {
			t.Fatalf("shard %d = %+v, want length %d", rank, manifest.Shards[rank], want)
		}
	}
	if err := manifest.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
}

func TestCheckpointManifestRejectsBoundAndInvalidInput(t *testing.T) {
	checkpoint := &DistributedCheckpoint{
		RunID:     "run-1",
		WorldSize: 3,
		Rank:      1,
	}
	_, err := NewCheckpointManifest(
		checkpoint,
		CheckpointSharding{Strategy: ShardLayoutContiguous, TotalParameters: 8, TotalOptimizerElements: 6},
		7,
		DefaultShardRecoveryLimits(7),
	)
	if !IsResourceLimit(err) {
		t.Fatalf("over-bound manifest should fail, got %v", err)
	}
	if _, err := NewCheckpointManifest(nil, CheckpointSharding{}, 0, DefaultShardRecoveryLimits(8)); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil checkpoint should fail, got %v", err)
	}

	cases := []struct {
		name    string
		mutate  func(*CheckpointManifest)
		wantErr error
	}{
		{"version", func(m *CheckpointManifest) { m.Version++ }, errs.ErrUnsupportedSerializationVersion},
		{"run id", func(m *CheckpointManifest) { m.RunID = "" }, errs.ErrInvalidArgument},
		{"rank", func(m *CheckpointManifest) { m.Rank = 3 }, errs.ErrInvalidArgument},
		{"strategy", func(m *CheckpointManifest) { m.ShardingStrategy = "unknown" }, errs.ErrInvalidArgument},
		{"shard count", func(m *CheckpointManifest) { m.Shards = m.Shards[:2] }, errs.ErrInvalidArgument},
		{"shard rank", func(m *CheckpointManifest) { m.Shards[1].Rank = 2 }, errs.ErrInvalidArgument},
		{"shard length", func(m *CheckpointManifest) { m.Shards[1].Length++ }, errs.ErrInvalidArgument},
		{"optimizer length", func(m *CheckpointManifest) { m.Shards[0].OptimizerElements++ }, errs.ErrInvalidArgument},
		{"recovery claim", func(m *CheckpointManifest) { m.RecoveryLimits.Replication = true }, errs.ErrUnsupportedOperation},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			manifest := newTestManifest(t)
			tc.mutate(manifest)
			if err := manifest.Validate(); !errors.Is(err, tc.wantErr) {
				t.Fatalf("Validate error = %v, want %v", err, tc.wantErr)
			}
		})
	}
}

func TestCheckpointManifestValidateForResume(t *testing.T) {
	validIdentity := Identity{RunID: "run-1", WorkerID: "w1", Rank: 1, WorldSize: 3, Epoch: 7}
	validResume := ResumeContext{Identity: validIdentity, ExpectedStrategy: ShardLayoutContiguous}

	cases := []struct {
		name    string
		mutateM func(*CheckpointManifest)
		mutateR func(*ResumeContext)
		wantErr error
	}{
		{"valid", nil, nil, nil},
		{"non resumable", func(m *CheckpointManifest) { m.Resumable = false }, nil, errs.ErrInvalidState},
		{"run id", nil, func(r *ResumeContext) { r.Identity.RunID = "run-2" }, errs.ErrInvalidDistributedID},
		{"world size", nil, func(r *ResumeContext) { r.Identity.WorldSize = 4 }, errs.ErrInvalidDistributedID},
		{"rank", nil, func(r *ResumeContext) { r.Identity.Rank = 3 }, errs.ErrInvalidDistributedID},
		{"membership epoch", nil, func(r *ResumeContext) { r.Identity.Epoch = 8 }, errs.ErrInvalidDistributedID},
		{"strategy", nil, func(r *ResumeContext) { r.ExpectedStrategy = ShardLayoutInterleaved }, errs.ErrInvalidState},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			manifest := newTestManifest(t)
			resume := validResume
			if tc.mutateM != nil {
				tc.mutateM(manifest)
			}
			if tc.mutateR != nil {
				tc.mutateR(&resume)
			}
			err := manifest.ValidateForResume(resume)
			if tc.wantErr == nil {
				if err != nil {
					t.Fatalf("ValidateForResume: %v", err)
				}
				return
			}
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("ValidateForResume error = %v, want %v", err, tc.wantErr)
			}
		})
	}
}

func TestCheckpointManifestSaveLoad(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "manifest.json")
	manifest := newTestManifest(t)
	if err := manifest.Save(path); err != nil {
		t.Fatalf("Save: %v", err)
	}
	loaded, err := LoadManifest(path)
	if err != nil {
		t.Fatalf("LoadManifest: %v", err)
	}
	if loaded.RunID != manifest.RunID || loaded.WorldSize != manifest.WorldSize || len(loaded.Shards) != len(manifest.Shards) {
		t.Fatalf("loaded manifest mismatch: %+v", loaded)
	}

	oversized := filepath.Join(dir, "oversized.json")
	if err := os.WriteFile(oversized, []byte(strings.Repeat(" ", int(manifestMaxBytes)+1)), 0o644); err != nil {
		t.Fatalf("write oversized manifest: %v", err)
	}
	if _, err := LoadManifest(oversized); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("oversized manifest should fail, got %v", err)
	}

	malformed := filepath.Join(dir, "malformed.json")
	if err := os.WriteFile(malformed, []byte("{"), 0o644); err != nil {
		t.Fatalf("write malformed manifest: %v", err)
	}
	if _, err := LoadManifest(malformed); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("malformed manifest should fail, got %v", err)
	}
}

func TestParseManifestRejectsUnsupportedVersion(t *testing.T) {
	manifest := newTestManifest(t)
	data, err := json.Marshal(manifest)
	if err != nil {
		t.Fatalf("marshal manifest: %v", err)
	}
	var raw map[string]any
	if err := json.Unmarshal(data, &raw); err != nil {
		t.Fatalf("unmarshal manifest: %v", err)
	}
	for _, version := range []uint32{0, CheckpointManifestVersion + 1, 999} {
		raw["version"] = version
		mutated, err := json.Marshal(raw)
		if err != nil {
			t.Fatalf("marshal version %d: %v", version, err)
		}
		if _, err := ParseManifest(mutated); !errors.Is(err, errs.ErrUnsupportedSerializationVersion) {
			t.Fatalf("ParseManifest version %d error = %v, want ErrUnsupportedSerializationVersion", version, err)
		}
	}
}

func TestDistributedCheckpointBinaryRoundTrip(t *testing.T) {
	for _, runID := range []RunID{"r", "run-1", "run-1234", "run-with-long-identifier"} {
		original := &DistributedCheckpoint{
			Version:         DefaultDistributedCheckpointVersion,
			RunID:           runID,
			Epoch:           3,
			WorldSize:       2,
			Rank:            1,
			Batch:           9,
			Timestamp:       time.Unix(1_700_000_000, 0),
			ModelParams:     []float32{1.25, -2.5, 3},
			OptimizerParams: []float32{0.5, -0.25},
			Metadata:        map[string]string{"strategy": "contiguous"},
		}
		data, err := original.MarshalBinary()
		if err != nil {
			t.Fatalf("MarshalBinary(%q): %v", runID, err)
		}
		again, err := original.MarshalBinary()
		if err != nil {
			t.Fatalf("repeat MarshalBinary(%q): %v", runID, err)
		}
		if string(data) != string(again) {
			t.Fatalf("MarshalBinary(%q) is not deterministic", runID)
		}
		decoded := &DistributedCheckpoint{}
		if err := decoded.UnmarshalBinary(data); err != nil {
			t.Fatalf("UnmarshalBinary(%q): %v", runID, err)
		}
		if decoded.RunID != runID || decoded.WorldSize != original.WorldSize || decoded.Rank != original.Rank ||
			decoded.Batch != original.Batch || decoded.Epoch != original.Epoch {
			t.Fatalf("decoded identity mismatch for %q: %+v", runID, decoded)
		}
		assertFloat32Slice(t, decoded.ModelParams, original.ModelParams)
		assertFloat32Slice(t, decoded.OptimizerParams, original.OptimizerParams)
		if decoded.Metadata["strategy"] != "contiguous" {
			t.Fatalf("decoded metadata = %+v", decoded.Metadata)
		}
	}
}

func TestDistributedCheckpointRejectsTruncatedData(t *testing.T) {
	original := &DistributedCheckpoint{
		Version:         DefaultDistributedCheckpointVersion,
		RunID:           "run-1",
		WorldSize:       2,
		Rank:            1,
		ModelParams:     []float32{1, 2},
		OptimizerParams: []float32{3},
		Metadata:        map[string]string{"k": "v"},
	}
	data, err := original.MarshalBinary()
	if err != nil {
		t.Fatalf("MarshalBinary: %v", err)
	}
	for length := 0; length < len(data); length++ {
		decoded := &DistributedCheckpoint{}
		if err := decoded.UnmarshalBinary(data[:length]); !errors.Is(err, errs.ErrInvalidSerialization) {
			t.Fatalf("truncation to %d bytes should fail, got %v", length, err)
		}
	}
}

func TestCheckpointManagerSaveWithManifestAndResume(t *testing.T) {
	dir := t.TempDir()
	manager := NewCheckpointManager(dir, 1, 3)
	req := CheckpointWriteRequest{
		Batch:           12,
		ModelParams:     []float32{3, 4, 5},
		OptimizerParams: []float32{30, 31},
		RunID:           "run-1",
		Epoch:           4,
		MembershipEpoch: 7,
		Sharding: CheckpointSharding{
			Strategy:               ShardLayoutContiguous,
			TotalParameters:        8,
			TotalOptimizerElements: 6,
		},
		RecoveryLimits: DefaultShardRecoveryLimits(8),
	}
	if err := manager.SaveWithManifest(req); err != nil {
		t.Fatalf("SaveWithManifest: %v", err)
	}

	resume := ResumeContext{
		Identity:         Identity{RunID: "run-1", WorkerID: "w1", Rank: 1, WorldSize: 3, Epoch: 7},
		ExpectedStrategy: ShardLayoutContiguous,
	}
	checkpoint, manifest, err := manager.LoadForResume(12, resume)
	if err != nil {
		t.Fatalf("LoadForResume: %v", err)
	}
	if checkpoint.Rank != 1 || checkpoint.Batch != 12 || manifest.TotalParameters != 8 {
		t.Fatalf("unexpected restored state: checkpoint=%+v manifest=%+v", checkpoint, manifest)
	}

	checkpointPath := filepath.Join(dir, "checkpoint_rank1_batch12.bin")
	if _, err := os.Stat(checkpointPath); err != nil {
		t.Fatalf("checkpoint file missing: %v", err)
	}
	if _, err := os.Stat(ManifestPath(checkpointPath)); err != nil {
		t.Fatalf("manifest file missing: %v", err)
	}

	resume.Identity.Rank = 0
	if _, _, err := manager.LoadForResume(12, resume); !errors.Is(err, errs.ErrInvalidDistributedID) {
		t.Fatalf("wrong resume rank should fail, got %v", err)
	}
}

func TestCheckpointManagerRejectsStateShardMismatch(t *testing.T) {
	manager := NewCheckpointManager(t.TempDir(), 1, 3)
	req := CheckpointWriteRequest{
		ModelParams:     []float32{3, 4},
		OptimizerParams: []float32{30, 31},
		RunID:           "run-1",
		RecoveryLimits:  DefaultShardRecoveryLimits(8),
		Sharding: CheckpointSharding{
			Strategy:               ShardLayoutContiguous,
			TotalParameters:        8,
			TotalOptimizerElements: 6,
		},
	}
	if err := manager.SaveWithManifest(req); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("mismatched local shard should fail, got %v", err)
	}
}
