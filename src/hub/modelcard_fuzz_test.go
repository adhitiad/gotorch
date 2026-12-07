package hub

import (
	"testing"
)

func FuzzParseModelCard(f *testing.F) {
	f.Add([]byte(`{"license":"Apache-2.0","name":"demo","description":"contoh","architecture":"llama","tags":["text","decoder"]}`))
	f.Add([]byte("{}"))
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 1<<20 {
			return
		}
		card, err := ParseModelCard(data, DefaultModelCardLimits())
		if err != nil {
			return
		}
		clone := card.Clone()
		if len(clone.Tags) != len(card.Tags) {
			t.Fatalf("clone tags menyimpang: %d != %d", len(clone.Tags), len(card.Tags))
		}
	})
}
