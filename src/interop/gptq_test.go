package interop

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/quantization"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestDequantizeGPTQLinearWeightBinding(t *testing.T) {
	packedColumn := func(values ...uint32) int32 {
		var packed uint32
		for i, value := range values {
			packed |= (value & 0xF) << (4 * uint(i))
		}
		return int32(packed)
	}
	qweight, err := tensor.From([]int32{
		packedColumn(9, 8, 8, 8, 8, 8, 8, 8),
		packedColumn(8, 8, 8, 8, 8, 8, 8, 6),
	}, 1, 2)
	if err != nil {
		t.Fatalf("tensor.From qweight: %v", err)
	}
	defer qweight.Close()
	qzeros, err := tensor.From([]int32{7 | 7<<4, 7 | 7<<4}, 1, 2)
	if err != nil {
		t.Fatalf("tensor.From qzeros: %v", err)
	}
	defer qzeros.Close()
	scales, err := tensor.From([]tensor.Float16Bits{0x3800, 0x4000, 0x3C00, 0x3400}, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From scales: %v", err)
	}
	defer scales.Close()

	prefix := "model.layers.0.self_attn.q_proj"
	tensors := map[string]*tensor.Tensor{
		prefix + ".qweight": qweight,
		prefix + ".qzeros":  qzeros,
		prefix + ".scales":  scales,
	}
	dense, err := DequantizeGPTQLinearWeight(tensors, prefix, quantization.GPTQConfig{Bits: 4, GroupSize: 4})
	if err != nil {
		t.Fatalf("DequantizeGPTQLinearWeight: %v", err)
	}
	defer dense.Close()
	values, err := tensor.Read[float32](dense)
	if err != nil {
		t.Fatalf("tensor.Read dense: %v", err)
	}
	want := []float32{0.5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -0.5}
	for i := range want {
		if values[i] != want[i] {
			t.Fatalf("dense[%d] = %v, want %v (all %v)", i, values[i], want[i], values)
		}
	}

	withoutScales := map[string]*tensor.Tensor{prefix + ".qweight": qweight}
	if _, err := DequantizeGPTQLinearWeight(withoutScales, prefix, quantization.GPTQConfig{Bits: 4, GroupSize: 4}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("missing scales error = %v, want ErrInvalidArgument", err)
	}
}
