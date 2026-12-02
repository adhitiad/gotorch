package distributed

import (
	"encoding/json"
	"testing"
	"time"
)

func fuzzManifestSeed() []byte {
	cp := &DistributedCheckpoint{
		Version:         DefaultDistributedCheckpointVersion,
		RunID:           "run-fuzz",
		Epoch:           1,
		WorldSize:       1,
		Rank:            0,
		Batch:           1,
		Timestamp:       time.Unix(1, 0),
		ModelParams:     []float32{1},
		OptimizerParams: []float32{1},
		Metadata:        map[string]string{},
	}
	manifest, err := NewCheckpointManifest(cp, CheckpointSharding{Strategy: ShardLayoutContiguous, TotalParameters: 1, TotalOptimizerElements: 1}, 1, ShardRecoveryLimits{MaxGatheredElements: 1024})
	if err != nil {
		panic(err)
	}
	data, err := json.Marshal(manifest)
	if err != nil {
		panic(err)
	}
	return data
}

func FuzzParseManifest(f *testing.F) {
	f.Add(fuzzManifestSeed())
	f.Add([]byte("{}"))
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if int64(len(data)) > manifestMaxBytes {
			return
		}
		manifest, err := ParseManifest(data)
		if err != nil {
			return
		}
		if err := manifest.Validate(); err != nil {
			t.Fatalf("ParseManifest menghasilkan manifest tidak valid: %v", err)
		}
	})
}
