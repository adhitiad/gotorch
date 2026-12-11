package data

import (
	"encoding/binary"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

// TestLengthGroupedSamplerRejectsWrappedLength mempin bug-hunt C7:
// panjang yang di-encode sebagai uvarint 2^63 tidak boleh wrap
// menjadi negatif saat dikonversi ke int64.
func TestLengthGroupedSamplerRejectsWrappedLength(t *testing.T) {
	base, err := NewSequentialSampler(2)
	if err != nil {
		t.Fatal(err)
	}
	baseBytes, err := base.MarshalState()
	if err != nil {
		t.Fatal(err)
	}
	var buf [binary.MaxVarintLen64]byte
	var out []byte
	out = append(out, lengthGroupedMagic[:]...)
	var word [4]byte
	binary.LittleEndian.PutUint32(word[:], lengthGroupedVersion)
	out = append(out, word[:]...)
	n := binary.PutUvarint(buf[:], uint64(len(baseBytes)))
	out = append(out, buf[:n]...)
	out = append(out, baseBytes...)
	n = binary.PutUvarint(buf[:], 2)
	out = append(out, buf[:n]...)
	n = binary.PutUvarint(buf[:], uint64(1)<<63)
	out = append(out, buf[:n]...)
	n = binary.PutUvarint(buf[:], 3)
	out = append(out, buf[:n]...)

	grouped, err := NewLengthGroupedSampler(base, []int64{1, 3})
	if err != nil {
		t.Fatal(err)
	}
	if err := grouped.UnmarshalState(out); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("UnmarshalState panjang wrap: %v, want ErrInvalidSerialization", err)
	}
	if grouped.lengths[0] != 1 {
		t.Fatalf("lengths berubah oleh state yang ditolak: %v", grouped.lengths)
	}
}
