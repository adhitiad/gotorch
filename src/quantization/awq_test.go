package quantization

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func awqTestTensor[T tensor.Element](t *testing.T, values []T, dims ...int64) *tensor.Tensor {
	t.Helper()
	value, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	return value
}

// TestDequantizeAWQWeightInterleavedGolden memakai fixture manual in=8,
// out=16, groupSize=4, bits=4 dengan interleave AWQ [0,2,4,6,1,3,5,7].
func TestDequantizeAWQWeightInterleavedGolden(t *testing.T) {
	// Kode logis [in][out]: semua 8 kecuali (0,1)=9 dan (5,9)=6.
	codes := make([][]uint32, 8)
	for i := range codes {
		codes[i] = make([]uint32, 16)
		for j := range codes[i] {
			codes[i][j] = 8
		}
	}
	codes[0][1] = 9
	codes[5][9] = 6
	// Zero logis [group][out]: semua 8 kecuali grup 0 kolom 2 = 7.
	zeros := make([][]uint32, 2)
	for g := range zeros {
		zeros[g] = make([]uint32, 16)
		for j := range zeros[g] {
			zeros[g][j] = 8
		}
	}
	zeros[0][2] = 7

	packRow := func(logical []uint32) []int32 {
		words := make([]int32, 2)
		for block := 0; block < 2; block++ {
			var word uint32
			for lane, offset := range awqPackOrder4 {
				word |= (logical[block*8+offset] & 0xF) << (4 * uint(lane))
			}
			words[block] = int32(word)
		}
		return words
	}
	var qweightValues []int32
	for i := 0; i < 8; i++ {
		qweightValues = append(qweightValues, packRow(codes[i])...)
	}
	var qzeroValues []int32
	for g := 0; g < 2; g++ {
		qzeroValues = append(qzeroValues, packRow(zeros[g])...)
	}
	qweight := awqTestTensor(t, qweightValues, 8, 2)
	defer qweight.Close()
	qzeros := awqTestTensor(t, qzeroValues, 2, 2)
	defer qzeros.Close()
	scaleValues := make([]tensor.Float16Bits, 32)
	for i := range scaleValues {
		if i < 16 {
			scaleValues[i] = 0x3800 // 0.5
		} else {
			scaleValues[i] = 0x3400 // 0.25
		}
	}
	scales := awqTestTensor(t, scaleValues, 2, 16)
	defer scales.Close()

	result, err := DequantizeAWQWeight(qweight, qzeros, scales, AWQConfig{Bits: 4, GroupSize: 4})
	if err != nil {
		t.Fatalf("DequantizeAWQWeight: %v", err)
	}
	defer result.Close()
	values, err := tensor.Read[float32](result)
	if err != nil {
		t.Fatalf("tensor.Read result: %v", err)
	}
	// [out][in]: out1,in0 = (9-8)*0.5; out2,in0 = (8-7)*0.5;
	// out9,in5 = (6-8)*0.25 (grup 1); sisanya 0.
	checks := map[int]float32{1*8 + 0: 0.5, 2*8 + 0: 0.5, 9*8 + 5: -0.5}
	for index, want := range checks {
		if values[index] != want {
			t.Fatalf("awq interleaved value[%d] = %v, want %v", index, values[index], want)
		}
	}
	if values[0] != 0 {
		t.Fatalf("awq interleaved value[0] = %v, want 0", values[0])
	}
}

func TestDequantizeAWQWeightEightBitNaturalOrder(t *testing.T) {
	// in=4, out=4, groupSize=4, bits=8: lane = kolom secara alami.
	b128 := int32(128)
	qweight := awqTestTensor(t, []int32{
		int32(130) | b128<<8 | b128<<16 | b128<<24, // baris 0: kode [130,128,128,128]
		b128 | b128<<8 | b128<<16 | b128<<24,
		b128 | b128<<8 | b128<<16 | b128<<24,
		b128 | b128<<8 | b128<<16 | b128<<24,
	}, 4, 1)
	defer qweight.Close()
	qzeros := awqTestTensor(t, []int32{b128 | b128<<8 | b128<<16 | b128<<24}, 1, 1)
	defer qzeros.Close()
	scales := awqTestTensor(t, []float32{0.5, 0.5, 0.5, 0.5}, 1, 4)
	defer scales.Close()

	result, err := DequantizeAWQWeight(qweight, qzeros, scales, AWQConfig{Bits: 8, GroupSize: 4})
	if err != nil {
		t.Fatalf("DequantizeAWQWeight 8-bit: %v", err)
	}
	defer result.Close()
	values, err := tensor.Read[float32](result)
	if err != nil {
		t.Fatalf("tensor.Read result: %v", err)
	}
	// [out][in]: out0,in0 = (130-128)*0.5 = 1.
	if values[0] != 1 {
		t.Fatalf("awq 8-bit value[0] = %v, want 1", values[0])
	}
}

func TestDequantizeAWQWeightRejectsBadInputs(t *testing.T) {
	qweight := awqTestTensor(t, []int32{0}, 1, 1)
	defer qweight.Close()
	if _, err := DequantizeAWQWeight(qweight, qweight, qweight, AWQConfig{Bits: 3, GroupSize: 4}); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("bits=3 error = %v, want ErrUnsupportedOperation", err)
	}
	if _, err := DequantizeAWQWeight(nil, qweight, qweight, AWQConfig{Bits: 4, GroupSize: 4}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil qweight error = %v, want ErrInvalidArgument", err)
	}
}
