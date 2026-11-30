package tensor

import (
	"bytes"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

func fuzzBinaryTensorSeed() []byte {
	source, err := From([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		panic(err)
	}
	defer source.Close()
	encoded, err := source.MarshalBinary()
	if err != nil {
		panic(err)
	}
	return encoded
}

func FuzzTensorUnmarshalBinary(f *testing.F) {
	f.Add(fuzzBinaryTensorSeed())
	f.Add([]byte("GTNS"))
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 4096 {
			return
		}
		var decoded Tensor
		if err := decoded.UnmarshalBinary(data); err != nil {
			if decoded.Valid() {
				t.Fatal("UnmarshalBinary gagal tetapi receiver berubah menjadi valid")
			}
			return
		}
		defer decoded.Close()
		metadata, err := decoded.Metadata()
		if err != nil {
			t.Fatalf("Metadata setelah dekode: %v", err)
		}
		if metadata.DType() == dtype.Invalid {
			t.Fatal("UnmarshalBinary menghasilkan dtype invalid")
		}
		reencoded, err := decoded.MarshalBinary()
		if err != nil {
			t.Fatalf("MarshalBinary setelah dekode: %v", err)
		}
		if !bytes.Equal(reencoded, data) {
			t.Fatal("dekode ulang tidak kanonik")
		}
		var again Tensor
		if err := again.UnmarshalBinary(reencoded); err != nil {
			t.Fatalf("UnmarshalBinary hasil encode ulang: %v", err)
		}
		_ = again.Close()
	})
}
