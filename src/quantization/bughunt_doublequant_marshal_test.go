package quantization

import (
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// Regresi D5-6: MarshalBinary harus menolak params yang tidak
// valid (simetris dengan QuantParams dan UnmarshalBinary-nya
// sendiri) alih-alih menulis artefak yang tidak dapat dibaca.
func TestDoubleQuantMarshalRejectsInvalidParams(t *testing.T) {
	cases := map[string]*DoubleQuantParams{
		"version zero": {
			BlockSize: 4, NumBlocks: 1, ScaleAbsmax: 1,
			ScaleQuantized: []uint8{128}, WeightInt8: []int8{1, 2, 3, 4},
		},
		"length mismatch": {
			Version: DoubleQuantVersion, BlockSize: 4, NumBlocks: 1, ScaleAbsmax: 1,
			ScaleQuantized: []uint8{128, 64}, WeightInt8: []int8{1, 2, 3, 4},
		},
		"scale absmax zero": {
			Version: DoubleQuantVersion, BlockSize: 4, NumBlocks: 1, ScaleAbsmax: 0,
			ScaleQuantized: []uint8{128}, WeightInt8: []int8{1, 2, 3, 4},
		},
	}
	for name, p := range cases {
		t.Run(name, func(t *testing.T) {
			if _, err := p.MarshalBinary(); err == nil {
				t.Fatalf("MarshalBinary(%s) succeeded, want rejection", name)
			}
		})
	}
}

// Regresi D5-6: tensor kosong menghasilkan params yang valid dan
// round-trip binary (sebelumnya NumBlocks=0 ditolak Validate dan
// header UnmarshalBinary).
func TestDoubleQuantEmptyTensorRoundTrip(t *testing.T) {
	empty, err := tensor.From([]float32{}, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer empty.Close()
	params, err := DoubleQuantize(empty, 4)
	if err != nil {
		t.Fatalf("DoubleQuantize(empty): %v", err)
	}
	if err := params.Validate(0); err != nil {
		t.Fatalf("Validate(0) on empty params: %v", err)
	}
	back, err := DoubleDequantize(params, 0)
	if err != nil {
		t.Fatalf("DoubleDequantize(params, 0): %v", err)
	}
	back.Close()
	data, err := params.MarshalBinary()
	if err != nil {
		t.Fatalf("MarshalBinary(empty params): %v", err)
	}
	var decoded DoubleQuantParams
	if err := decoded.UnmarshalBinary(data); err != nil {
		t.Fatalf("UnmarshalBinary(empty params): %v", err)
	}
	if decoded.NumBlocks != 0 || len(decoded.WeightInt8) != 0 {
		t.Fatalf("decoded empty params = %+v, want zero blocks/weights", decoded)
	}
}
