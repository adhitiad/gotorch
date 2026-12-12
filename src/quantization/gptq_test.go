package quantization

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func gptqTestTensor[T tensor.Element](t *testing.T, values []T, dims ...int64) *tensor.Tensor {
	t.Helper()
	value, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	return value
}

func gptqPackedColumn(values ...uint32) int32 {
	var packed uint32
	for i, value := range values {
		packed |= (value & 0xF) << (4 * uint(i))
	}
	return int32(packed)
}

// Fixture kecil yang dihitung manual: in=8, out=2, groupSize=4 (2 grup).
// Kolom 0 bernilai q=[9,8,8,8,8,8,8,8], kolom 1 bernilai q=[8,8,8,8,8,8,8,6].
// Scales per grup: g0=[0.5, 2.0], g1=[1.0, 0.25]; zero tersimpan 7 (real 8).
func gptqFixtureTensors(t *testing.T) (qweight, qzeros, scales *tensor.Tensor) {
	t.Helper()
	qweight = gptqTestTensor(t, []int32{
		gptqPackedColumn(9, 8, 8, 8, 8, 8, 8, 8),
		gptqPackedColumn(8, 8, 8, 8, 8, 8, 8, 6),
	}, 1, 2)
	// qzeros [ceil(2/8)=1, 2]: nibble0 = grup0 = 7, nibble1 = grup1 = 7.
	qzeros = gptqTestTensor(t, []int32{7 | 7<<4, 7 | 7<<4}, 1, 2)
	scales = gptqTestTensor(t, []tensor.Float16Bits{0x3800, 0x4000, 0x3C00, 0x3400}, 2, 2)
	return qweight, qzeros, scales
}

func assertFloat32SliceClose(t *testing.T, label string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s length = %d, want %d", label, len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("%s[%d] = %v, want %v (got %v)", label, i, got[i], want[i], got)
		}
	}
}

func TestDequantizeGPTQWeightGolden(t *testing.T) {
	qweight, qzeros, scales := gptqFixtureTensors(t)
	defer qweight.Close()
	defer qzeros.Close()
	defer scales.Close()

	result, err := DequantizeGPTQWeight(qweight, qzeros, scales, nil, GPTQConfig{Bits: 4, GroupSize: 4})
	if err != nil {
		t.Fatalf("DequantizeGPTQWeight: %v", err)
	}
	defer result.Close()
	metadata, err := result.Metadata()
	if err != nil {
		t.Fatalf("result metadata: %v", err)
	}
	dims := metadata.Shape().Dims()
	if len(dims) != 2 || dims[0] != 2 || dims[1] != 8 {
		t.Fatalf("result dims = %v, want [2 8] ([out in])", dims)
	}
	values, err := tensor.Read[float32](result)
	if err != nil {
		t.Fatalf("tensor.Read result: %v", err)
	}
	// Baris out=0: (9-8)*0.5 = 0.5 di input 0, sisanya 0.
	// Baris out=1: (6-8)*0.25 = -0.5 di input 7 (grup 1), sisanya 0.
	assertFloat32SliceClose(t, "gptq golden", values, []float32{
		0.5, 0, 0, 0, 0, 0, 0, 0,
		0, 0, 0, 0, 0, 0, 0, -0.5,
	})
}

func TestDequantizeGPTQWeightDescActUsesGidx(t *testing.T) {
	qweight, qzeros, scales := gptqFixtureTensors(t)
	defer qweight.Close()
	defer qzeros.Close()
	defer scales.Close()
	gidx := gptqTestTensor(t, []int32{1, 0, 0, 0, 0, 0, 0, 0}, 8)
	defer gidx.Close()

	result, err := DequantizeGPTQWeight(qweight, qzeros, scales, gidx, GPTQConfig{Bits: 4, GroupSize: 4, DescAct: true})
	if err != nil {
		t.Fatalf("DequantizeGPTQWeight desc_act: %v", err)
	}
	defer result.Close()
	values, err := tensor.Read[float32](result)
	if err != nil {
		t.Fatalf("tensor.Read result: %v", err)
	}
	// Input 0 sekarang memakai grup 1: (9-8)*1.0 = 1.
	if values[0] != 1 {
		t.Fatalf("desc_act value[0] = %v, want 1", values[0])
	}
}

func TestDequantizeGPTQWeightSymmetricWithoutQzeros(t *testing.T) {
	qweight := gptqTestTensor(t, []int32{gptqPackedColumn(10, 8, 8, 8, 8, 8, 8, 8), gptqPackedColumn(8, 8, 8, 8, 8, 8, 8, 8)}, 1, 2)
	defer qweight.Close()
	scales := gptqTestTensor(t, []float32{0.5, 0.25}, 1, 2)
	defer scales.Close()

	result, err := DequantizeGPTQWeight(qweight, nil, scales, nil, GPTQConfig{Bits: 4, GroupSize: 8, DescAct: false})
	if err != nil {
		t.Fatalf("DequantizeGPTQWeight sym: %v", err)
	}
	defer result.Close()
	values, err := tensor.Read[float32](result)
	if err != nil {
		t.Fatalf("tensor.Read result: %v", err)
	}
	// Zero point simetris 8: (10-8)*0.5 = 1 di [out0, in0].
	if values[0] != 1 {
		t.Fatalf("symmetric value[0] = %v, want 1", values[0])
	}
}

func TestDequantizeGPTQWeightTwoBitGolden(t *testing.T) {
	// in=16 (packFactor 16), out=1, groupSize=16 (1 grup), simetris zero=2.
	packed := uint32(0)
	values := []uint32{3, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2}
	for i, value := range values {
		packed |= (value & 0x3) << (2 * uint(i))
	}
	qweight := gptqTestTensor(t, []int32{int32(packed)}, 1, 1)
	defer qweight.Close()
	scales := gptqTestTensor(t, []tensor.Float16Bits{0x3C00}, 1, 1) // 1.0
	defer scales.Close()

	result, err := DequantizeGPTQWeight(qweight, nil, scales, nil, GPTQConfig{Bits: 2, GroupSize: 16})
	if err != nil {
		t.Fatalf("DequantizeGPTQWeight 2-bit: %v", err)
	}
	defer result.Close()
	got, err := tensor.Read[float32](result)
	if err != nil {
		t.Fatalf("tensor.Read result: %v", err)
	}
	// (3-2)*1 = 1 di input 0; (0-2)*1 = -2 di input 1; sisanya 0.
	if got[0] != 1 || got[1] != -2 || got[2] != 0 {
		t.Fatalf("2-bit decoded[0:3] = %v", got[:3])
	}
}

func TestDequantizeGPTQWeightEightBitGolden(t *testing.T) {
	// in=4 (packFactor 4), out=1, groupSize=128 dengan in<groupSize ditolak
	// oleh divisibilitas; gunakan groupSize=4 (1 grup), simetris zero=128.
	packed := uint32(0)
	for i, value := range []uint32{132, 128, 124, 128} {
		packed |= (value & 0xFF) << (8 * uint(i))
	}
	qweight := gptqTestTensor(t, []int32{int32(packed)}, 1, 1)
	defer qweight.Close()
	scales := gptqTestTensor(t, []float32{0.5}, 1, 1)
	defer scales.Close()

	result, err := DequantizeGPTQWeight(qweight, nil, scales, nil, GPTQConfig{Bits: 8, GroupSize: 4})
	if err != nil {
		t.Fatalf("DequantizeGPTQWeight 8-bit: %v", err)
	}
	defer result.Close()
	got, err := tensor.Read[float32](result)
	if err != nil {
		t.Fatalf("tensor.Read result: %v", err)
	}
	// (132-128)*0.5=2; (128-128)*0.5=0; (124-128)*0.5=-2; 0.
	assertFloat32SliceClose(t, "gptq 8-bit", got, []float32{2, 0, -2, 0})
}

func TestDequantizeGPTQWeightRejectsBadInputs(t *testing.T) {
	qweight, qzeros, scales := gptqFixtureTensors(t)
	defer qweight.Close()
	defer qzeros.Close()
	defer scales.Close()

	cases := []struct {
		name string
		call func() error
		want error
	}{
		{"bits3", func() error {
			_, err := DequantizeGPTQWeight(qweight, qzeros, scales, nil, GPTQConfig{Bits: 3, GroupSize: 4})
			return err
		}, errs.ErrUnsupportedOperation},
		{"desc_act without gidx", func() error {
			_, err := DequantizeGPTQWeight(qweight, qzeros, scales, nil, GPTQConfig{Bits: 4, GroupSize: 4, DescAct: true})
			return err
		}, errs.ErrInvalidArgument},
		{"group size zero", func() error {
			_, err := DequantizeGPTQWeight(qweight, qzeros, scales, nil, GPTQConfig{Bits: 4, GroupSize: 0})
			return err
		}, errs.ErrInvalidArgument},
		{"nil scales", func() error {
			_, err := DequantizeGPTQWeight(qweight, qzeros, nil, nil, GPTQConfig{Bits: 4, GroupSize: 4})
			return err
		}, errs.ErrInvalidArgument},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if err := tc.call(); !errors.Is(err, tc.want) {
				t.Fatalf("error = %v, want %v", err, tc.want)
			}
		})
	}

	badGidx := gptqTestTensor(t, []int32{5, 0, 0, 0, 0, 0, 0, 0}, 8)
	defer badGidx.Close()
	if _, err := DequantizeGPTQWeight(qweight, qzeros, scales, badGidx, GPTQConfig{Bits: 4, GroupSize: 4, DescAct: true}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("out-of-range gidx error = %v, want ErrInvalidArgument", err)
	}
}

// TestDequantizeGPTQWeightQzerosPackedAlongOutputGolden menguji varian
// producer kedua dari sensus fixture terpin T41.2: qzeros [groups, out/pf]
// terpaket sepanjang output. in=8, out=8, bits=4, group=4; qweight semua
// kode 8; qzeros grup0 lane per kolom 0..7 (zero = lane+1), grup1 semua 7
// (zero = 8); scales semua 1.
func TestDequantizeGPTQWeightQzerosPackedAlongOutputGolden(t *testing.T) {
	word8 := gptqPackedColumn(8, 8, 8, 8, 8, 8, 8, 8)
	qweight := gptqTestTensor(t, []int32{word8, word8, word8, word8, word8, word8, word8, word8}, 1, 8)
	defer qweight.Close()
	qzeros := gptqTestTensor(t, []int32{gptqPackedColumn(0, 1, 2, 3, 4, 5, 6, 7), gptqPackedColumn(7, 7, 7, 7, 7, 7, 7, 7)}, 2, 1)
	defer qzeros.Close()
	scales := gptqTestTensor(t, []float32{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, 2, 8)
	defer scales.Close()

	result, err := DequantizeGPTQWeight(qweight, qzeros, scales, nil, GPTQConfig{Bits: 4, GroupSize: 4, QzerosPackedAlongOutput: true})
	if err != nil {
		t.Fatalf("DequantizeGPTQWeight output-packed qzeros: %v", err)
	}
	defer result.Close()
	values, err := tensor.Read[float32](result)
	if err != nil {
		t.Fatalf("tensor.Read result: %v", err)
	}
	for col := int64(0); col < 8; col++ {
		for row := int64(0); row < 8; row++ {
			want := float32(0)
			if row < 4 {
				want = float32(7 - col)
			}
			if got := values[col*8+row]; got != want {
				t.Fatalf("dense[col=%d row=%d] = %v, want %v (all %v)", col, row, got, want, values)
			}
		}
	}

	// Layout yang sama tanpa flag varian harus ditolak bentuknya.
	if _, err := DequantizeGPTQWeight(qweight, qzeros, scales, nil, GPTQConfig{Bits: 4, GroupSize: 4}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("output-packed qzeros without flag error = %v, want ErrInvalidArgument", err)
	}
}
