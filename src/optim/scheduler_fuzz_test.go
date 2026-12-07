package optim

import (
	"testing"
)

func FuzzDecodeSchedulerState(f *testing.F) {
	seed, err := EncodeSchedulerState(SchedulerState{Step: 3, BaseLearningRate: 0.1, CurrentLearningRate: 0.05})
	if err != nil {
		f.Fatalf("EncodeSchedulerState: %v", err)
	}
	f.Add(seed)
	f.Add(make([]byte, 32))
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 4096 {
			return
		}
		state, err := DecodeSchedulerState(data)
		if err != nil {
			return
		}
		if _, err := EncodeSchedulerState(state); err != nil {
			t.Fatalf("re-encode decoded scheduler state: %v", err)
		}
	})
}
