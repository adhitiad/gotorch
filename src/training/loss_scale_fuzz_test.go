package training

import (
	"testing"
)

func FuzzLossScalerUnmarshalState(f *testing.F) {
	scaler, err := NewLossScaler(1024, 10)
	if err != nil {
		f.Fatalf("NewLossScaler: %v", err)
	}
	seed, err := scaler.MarshalState()
	if err != nil {
		f.Fatalf("MarshalState: %v", err)
	}
	f.Add(seed)
	f.Add(make([]byte, 32))
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 4096 {
			return
		}
		receiver, err := NewLossScaler(1024, 10)
		if err != nil {
			t.Fatalf("NewLossScaler: %v", err)
		}
		if err := receiver.UnmarshalState(data); err != nil {
			return
		}
		if _, err := receiver.MarshalState(); err != nil {
			t.Fatalf("re-marshal loss scaler state: %v", err)
		}
	})
}
