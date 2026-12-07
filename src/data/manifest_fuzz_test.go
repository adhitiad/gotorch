package data

import (
	"bytes"
	"encoding/json"
	"testing"
)

func FuzzReadManifest(f *testing.F) {
	seed, err := json.Marshal(sampleManifest())
	if err != nil {
		f.Fatalf("marshal seed manifest: %v", err)
	}
	f.Add(seed)
	f.Add([]byte("{}"))
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 1<<20 {
			return
		}
		_, _ = ReadManifest(bytes.NewReader(data), DefaultMaxManifestBytes)
	})
}

func FuzzSamplerStates(f *testing.F) {
	randomSampler, err := NewRandomSampler(4, 42)
	if err != nil {
		f.Fatalf("NewRandomSampler: %v", err)
	}
	randomState, err := randomSampler.MarshalState()
	if err != nil {
		f.Fatalf("random MarshalState: %v", err)
	}
	f.Add(randomState)

	sequentialSampler, err := NewSequentialSampler(4)
	if err != nil {
		f.Fatalf("NewSequentialSampler: %v", err)
	}
	sequentialState, err := sequentialSampler.MarshalState()
	if err != nil {
		f.Fatalf("sequential MarshalState: %v", err)
	}
	f.Add(sequentialState)

	weightedSampler, err := NewWeightedPermutationSampler([]float64{1, 2, 3}, 7)
	if err != nil {
		f.Fatalf("NewWeightedPermutationSampler: %v", err)
	}
	weightedState, err := weightedSampler.MarshalState()
	if err != nil {
		f.Fatalf("weighted MarshalState: %v", err)
	}
	f.Add(weightedState)

	lengthGroupedSampler, err := NewLengthGroupedSampler(sequentialSampler, []int64{1, 2, 3, 4})
	if err != nil {
		f.Fatalf("NewLengthGroupedSampler: %v", err)
	}
	lengthGroupedState, err := lengthGroupedSampler.MarshalState()
	if err != nil {
		f.Fatalf("length-grouped MarshalState: %v", err)
	}
	f.Add(lengthGroupedState)
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 4096 {
			return
		}
		randomReceiver, err := NewRandomSampler(4, 1)
		if err != nil {
			t.Fatalf("NewRandomSampler: %v", err)
		}
		if err := randomReceiver.UnmarshalState(data); err == nil {
			if _, err := randomReceiver.MarshalState(); err != nil {
				t.Fatalf("random re-marshal: %v", err)
			}
		}
		sequentialReceiver, err := NewSequentialSampler(4)
		if err != nil {
			t.Fatalf("NewSequentialSampler: %v", err)
		}
		if err := sequentialReceiver.UnmarshalState(data); err == nil {
			if _, err := sequentialReceiver.MarshalState(); err != nil {
				t.Fatalf("sequential re-marshal: %v", err)
			}
		}
		weightedReceiver, err := NewWeightedPermutationSampler([]float64{1, 2, 3}, 1)
		if err != nil {
			t.Fatalf("NewWeightedPermutationSampler: %v", err)
		}
		if err := weightedReceiver.UnmarshalState(data); err == nil {
			if _, err := weightedReceiver.MarshalState(); err != nil {
				t.Fatalf("weighted re-marshal: %v", err)
			}
		}
		base, err := NewSequentialSampler(4)
		if err != nil {
			t.Fatalf("NewSequentialSampler base: %v", err)
		}
		lengthReceiver, err := NewLengthGroupedSampler(base, []int64{1, 2, 3, 4})
		if err != nil {
			t.Fatalf("NewLengthGroupedSampler: %v", err)
		}
		if err := lengthReceiver.UnmarshalState(data); err == nil {
			if _, err := lengthReceiver.MarshalState(); err != nil {
				t.Fatalf("length-grouped re-marshal: %v", err)
			}
		}
	})
}
