package nn

import (
	"encoding/binary"
	"testing"
)

func FuzzStateDictUnmarshalBinary(f *testing.F) {
	empty := NewStateDict()
	seed, err := empty.MarshalBinary()
	if err != nil {
		f.Fatalf("MarshalBinary empty: %v", err)
	}
	_ = empty.Close()
	f.Add(seed)
	f.Add([]byte(nil))
	// Regression seed: count deklaratif maksimum tanpa entri apa pun tidak
	// boleh memicu alokasi map sebesar count sebelum validasi entri.
	hugeCount := append([]byte("GOTSTATE"), 0xff, 0xff, 0xff, 0xff)
	f.Add(hugeCount)
	var countBuf [4]byte
	binary.LittleEndian.PutUint32(countBuf[:], 0xffffffff)
	f.Add(append([]byte("GOTSTATE"), countBuf[:]...))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 1<<20 {
			return
		}
		var dict StateDict
		if err := dict.UnmarshalBinary(data); err != nil {
			return
		}
		defer dict.Close()
		if _, err := dict.MarshalBinary(); err != nil {
			t.Fatalf("MarshalBinary setelah Unmarshal: %v", err)
		}
	})
}
