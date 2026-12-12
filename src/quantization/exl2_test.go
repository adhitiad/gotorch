package quantization

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func exl2TestTensor[T tensor.Element](t *testing.T, values []T, dims ...int64) *tensor.Tensor {
	t.Helper()
	value, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	return value
}

// packEXL2Segment mempaket nilai-nilai satu grup [rows][cols] menjadi
// int32 per kolom sebagai bitstream little-endian sesuai pack_columns.
func packEXL2Segment(values [][]uint16, bits uint) []int32 {
	rows := len(values)
	cols := len(values[0])
	packedRows := (rows*int(bits) + 31) / 32
	out := make([]int32, packedRows*cols)
	for c := 0; c < cols; c++ {
		for r := 0; r < rows; r++ {
			bitPos := r * int(bits)
			word := bitPos / 32
			shift := uint(bitPos % 32)
			v := uint32(values[r][c])
			out[word*cols+c] |= int32(v << shift)
			if shift+bits > 32 && word+1 < packedRows {
				out[(word+1)*cols+c] |= int32(v >> (32 - shift))
			}
		}
	}
	return out
}

func exl2QScalePacked(scales [][]int32) []int32 {
	groups := len(scales)
	cols := len(scales[0])
	words := make([]int32, groups*(cols/8))
	for g := 0; g < groups; g++ {
		for word := 0; word < cols/8; word++ {
			var packed uint32
			for k := 0; k < 8; k++ {
				stored := uint32(scales[g][word*8+k] - 1)
				packed |= (stored & 0xF) << (4 * uint(k))
			}
			words[g*(cols/8)+word] = int32(packed)
		}
	}
	return words
}

func TestDequantizeEXL2WeightPermutationGolden(t *testing.T) {
	// in=32, out=32, dua grup 16 baris @4bit. q_invperm adalah siklus-3
	// [1,2,0,3,...]: baris terkuantisasi 0 dimiliki baris logis 2.
	const inFeatures = 32
	const outFeatures = 32
	values := make([][]uint16, inFeatures)
	for i := range values {
		values[i] = make([]uint16, outFeatures)
		for j := range values[i] {
			values[i][j] = 8
		}
	}
	values[0][0] = 10
	packed := append(
		packEXL2Segment(values[:16], 4),
		packEXL2Segment(values[16:], 4)...,
	)
	qweight := exl2TestTensor(t, packed, 4, 32)
	defer qweight.Close()

	scalesLogical := make([][]int32, 2)
	for g := range scalesLogical {
		scalesLogical[g] = make([]int32, outFeatures)
		for j := range scalesLogical[g] {
			scalesLogical[g][j] = 8
		}
	}
	scalesLogical[0][0] = 16
	qscale := exl2TestTensor(t, exl2QScalePacked(scalesLogical), 2, 4)
	defer qscale.Close()
	// qscaleMax: grup0=0.5 (scale=(16^2)*(0.5/256)=0.5), grup1=1.0.
	qscaleMax := exl2TestTensor(t, []tensor.Float16Bits{0x3800, 0x3C00}, 2)
	defer qscaleMax.Close()
	qgroups := exl2TestTensor(t, []int16{4, 0, 4, 2}, 4)
	defer qgroups.Close()
	invperm := make([]int32, inFeatures)
	for i := range invperm {
		invperm[i] = int32(i)
	}
	invperm[0], invperm[1], invperm[2] = 1, 2, 0
	qinvperm := exl2TestTensor(t, invperm, inFeatures)
	defer qinvperm.Close()

	result, err := DequantizeEXL2Weight(qweight, qscale, qscaleMax, qgroups, qinvperm,
		EXL2Config{GroupSizes: []int64{16, 16}, OutFeatures: outFeatures})
	if err != nil {
		t.Fatalf("DequantizeEXL2Weight: %v", err)
	}
	defer result.Close()
	got, err := tensor.Read[float32](result)
	if err != nil {
		t.Fatalf("tensor.Read result: %v", err)
	}
	// Baris terkuantisasi 0 -> baris logis 2: (10-8)*0.5 = 1 di [out0][in2].
	if got[2] != 1 {
		t.Fatalf("exl2 permuted value at [0][2] = %v, want 1 (all %v)", got[2], got[:4])
	}
	if got[1] != 0 {
		t.Fatalf("exl2 value at [0][1] = %v, want 0 (permutation direction)", got[1])
	}
}

func TestDequantizeEXL2WeightThreeBitGolden(t *testing.T) {
	const inFeatures = 32
	const outFeatures = 32
	values := make([][]uint16, inFeatures)
	for i := range values {
		values[i] = make([]uint16, outFeatures)
		for j := range values[i] {
			values[i][j] = 4 // zero point 3-bit = 4
		}
	}
	values[0][0] = 7
	qweight := exl2TestTensor(t, packEXL2Segment(values, 3), 3, 32)
	defer qweight.Close()
	scalesLogical := make([][]int32, 1)
	scalesLogical[0] = make([]int32, outFeatures)
	for j := range scalesLogical[0] {
		scalesLogical[0][j] = 8
	}
	scalesLogical[0][0] = 16
	qscale := exl2TestTensor(t, exl2QScalePacked(scalesLogical), 1, 4)
	defer qscale.Close()
	qscaleMax := exl2TestTensor(t, []tensor.Float16Bits{0x4000}, 1) // 2.0
	defer qscaleMax.Close()
	qgroups := exl2TestTensor(t, []int16{3, 0}, 2)
	defer qgroups.Close()
	invperm := make([]int32, inFeatures)
	for i := range invperm {
		invperm[i] = int32(i)
	}
	qinvperm := exl2TestTensor(t, invperm, inFeatures)
	defer qinvperm.Close()

	result, err := DequantizeEXL2Weight(qweight, qscale, qscaleMax, qgroups, qinvperm,
		EXL2Config{GroupSizes: []int64{32}, OutFeatures: outFeatures})
	if err != nil {
		t.Fatalf("DequantizeEXL2Weight 3-bit: %v", err)
	}
	defer result.Close()
	got, err := tensor.Read[float32](result)
	if err != nil {
		t.Fatalf("tensor.Read result: %v", err)
	}
	// scale = 16^2 * 2.0/256 = 2; (7-4)*2 = 6.
	if got[0] != 6 {
		t.Fatalf("exl2 3-bit value[0] = %v, want 6", got[0])
	}
}

// TestDequantizeEXL2WeightPartialGroupGolden menguji grup parsial terakhir:
// 20 baris @5bit = 100 bit dalam 4 kata (28 bit padding di kata terakhir).
func TestDequantizeEXL2WeightPartialGroupGolden(t *testing.T) {
	const inFeatures = 20
	const outFeatures = 32
	values := make([][]uint16, inFeatures)
	for i := range values {
		values[i] = make([]uint16, outFeatures)
		for j := range values[i] {
			values[i][j] = 16 // zero point 5-bit = 16
		}
	}
	values[inFeatures-1][0] = 31
	qweight := exl2TestTensor(t, packEXL2Segment(values, 5), 4, 32)
	defer qweight.Close()
	scalesLogical := make([][]int32, 1)
	scalesLogical[0] = make([]int32, outFeatures)
	for j := range scalesLogical[0] {
		scalesLogical[0][j] = 16
	}
	qscale := exl2TestTensor(t, exl2QScalePacked(scalesLogical), 1, 4)
	defer qscale.Close()
	qscaleMax := exl2TestTensor(t, []tensor.Float16Bits{0x4000}, 1) // 2.0
	defer qscaleMax.Close()
	qgroups := exl2TestTensor(t, []int16{5, 0}, 2)
	defer qgroups.Close()
	invperm := make([]int32, inFeatures)
	for i := range invperm {
		invperm[i] = int32(i)
	}
	qinvperm := exl2TestTensor(t, invperm, inFeatures)
	defer qinvperm.Close()

	result, err := DequantizeEXL2Weight(qweight, qscale, qscaleMax, qgroups, qinvperm,
		EXL2Config{GroupSizes: []int64{inFeatures}, OutFeatures: outFeatures})
	if err != nil {
		t.Fatalf("DequantizeEXL2Weight partial group: %v", err)
	}
	defer result.Close()
	got, err := tensor.Read[float32](result)
	if err != nil {
		t.Fatalf("tensor.Read result: %v", err)
	}
	// scale = 16^2 * 2.0/256 = 2; baris terakhir kolom 0: (31-16)*2 = 30.
	if got[inFeatures-1] != 30 {
		t.Fatalf("exl2 partial value[last row col0] = %v, want 30", got[inFeatures-1])
	}
	if got[0] != 0 {
		t.Fatalf("exl2 partial value[0] = %v, want 0", got[0])
	}
}

func TestDequantizeEXL2WeightRejectsBadInputs(t *testing.T) {
	qweight := exl2TestTensor(t, make([]int32, 32), 1, 32)
	defer qweight.Close()
	if _, err := DequantizeEXL2Weight(qweight, qweight, qweight, qweight, qweight,
		EXL2Config{GroupSizes: []int64{32}, OutFeatures: 32}); !errors.Is(err, errs.ErrInvalidArgument) && !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("bad EXL2 tensors error = %v", err)
	}
	if _, err := DequantizeEXL2Weight(nil, qweight, qweight, qweight, qweight,
		EXL2Config{GroupSizes: []int64{32}, OutFeatures: 32}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil qweight error = %v, want ErrInvalidArgument", err)
	}
}
