package optim

import (
	"bytes"
	"testing"
)

// FuzzDecodeState memastikan input hostile tidak panic dan hasil decode yang
// valid selalu bisa di-encode/decode ulang secara stabil.
func FuzzDecodeState(f *testing.F) {
	seed, err := encodeState(optimizerState{
		"weight": {scalars: []float64{1, -2}, vectors: [][]float64{{3, 4}, {}}},
	})
	if err != nil {
		f.Fatalf("encodeState seed: %v", err)
	}
	f.Add(seed)
	f.Add([]byte{})
	f.Add(stateHeader(0))
	f.Add(stateHeader(1))
	f.Fuzz(func(t *testing.T, data []byte) {
		state, err := decodeState(data)
		if err != nil {
			return
		}
		encoded, err := encodeState(state)
		if err != nil {
			t.Fatalf("encodeState(decoded): %v", err)
		}
		decoded, err := decodeState(encoded)
		if err != nil {
			t.Fatalf("decodeState(re-encoded): %v", err)
		}
		reencoded, err := encodeState(decoded)
		if err != nil {
			t.Fatalf("encodeState(re-decoded): %v", err)
		}
		if !bytes.Equal(encoded, reencoded) {
			t.Fatal("encode/decode round trip is not stable")
		}
	})
}
