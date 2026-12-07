package interop

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/quantization"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestDequantizeAWQLinearWeightBinding(t *testing.T) {
	b128 := int32(128)
	qweight, err := tensor.From([]int32{
		int32(130) | b128<<8 | b128<<16 | b128<<24,
		b128 | b128<<8 | b128<<16 | b128<<24,
		b128 | b128<<8 | b128<<16 | b128<<24,
		b128 | b128<<8 | b128<<16 | b128<<24,
	}, 4, 1)
	if err != nil {
		t.Fatalf("tensor.From qweight: %v", err)
	}
	defer qweight.Close()
	qzeros, err := tensor.From([]int32{b128 | b128<<8 | b128<<16 | b128<<24}, 1, 1)
	if err != nil {
		t.Fatalf("tensor.From qzeros: %v", err)
	}
	defer qzeros.Close()
	scales, err := tensor.From([]float32{0.5, 0.5, 0.5, 0.5}, 1, 4)
	if err != nil {
		t.Fatalf("tensor.From scales: %v", err)
	}
	defer scales.Close()

	prefix := "model.layers.0.mlp.down_proj"
	tensors := map[string]*tensor.Tensor{
		prefix + ".qweight": qweight,
		prefix + ".qzeros":  qzeros,
		prefix + ".scales":  scales,
	}
	dense, err := DequantizeAWQLinearWeight(tensors, prefix, quantization.AWQConfig{Bits: 8, GroupSize: 4})
	if err != nil {
		t.Fatalf("DequantizeAWQLinearWeight: %v", err)
	}
	defer dense.Close()
	values, err := tensor.Read[float32](dense)
	if err != nil {
		t.Fatalf("tensor.Read dense: %v", err)
	}
	if values[0] != 1 {
		t.Fatalf("awq binding dense[0] = %v, want 1", values[0])
	}
	if _, err := DequantizeAWQLinearWeight(tensors, prefix, quantization.AWQConfig{Bits: 3, GroupSize: 4}); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("awq bits=3 error = %v, want ErrUnsupportedOperation", err)
	}
}

func TestDequantizeEXL2LinearWeightBinding(t *testing.T) {
	// Satu grup 4-bit, in=32, out=32, permutasi identitas.
	// qweight [4,32]: kata per kolom berisi 8 baris; hanya baris 0 kolom 0 = 10.
	qweightValues := make([]int32, 4*32)
	b8 := int32(8)
	word8888 := b8 | b8<<4 | b8<<8 | b8<<12 | b8<<16 | b8<<20 | b8<<24 | b8<<28
	for i := range qweightValues {
		qweightValues[i] = word8888
	}
	qweightValues[0] = word8888 - 8 + 10*1 // lane 0 = 10, lane 1..7 = 8
	qweight, err := tensor.From(qweightValues, 4, 32)
	if err != nil {
		t.Fatalf("tensor.From q_weight: %v", err)
	}
	defer qweight.Close()
	// q_scale [1,4]: kata 0: nibble0 = 15 (qscale 16), sisanya 7 (qscale 8).
	qscale, err := tensor.From([]int32{int32(0x7777777F), int32(0x77777777), int32(0x77777777), int32(0x77777777)}, 1, 4)
	if err != nil {
		t.Fatalf("tensor.From q_scale: %v", err)
	}
	defer qscale.Close()
	qscaleMax, err := tensor.From([]tensor.Float16Bits{0x3800}, 1) // 0.5
	if err != nil {
		t.Fatalf("tensor.From q_scale_max: %v", err)
	}
	defer qscaleMax.Close()
	qgroups, err := tensor.From([]int16{4, 0}, 2)
	if err != nil {
		t.Fatalf("tensor.From q_groups: %v", err)
	}
	defer qgroups.Close()
	invperm := make([]int32, 32)
	for i := range invperm {
		invperm[i] = int32(i)
	}
	qinvperm, err := tensor.From(invperm, 32)
	if err != nil {
		t.Fatalf("tensor.From q_invperm: %v", err)
	}
	defer qinvperm.Close()

	prefix := "model.layers.0.self_attn.q_proj"
	tensors := map[string]*tensor.Tensor{
		prefix + ".q_weight":    qweight,
		prefix + ".q_scale":     qscale,
		prefix + ".q_scale_max": qscaleMax,
		prefix + ".q_groups":    qgroups,
		prefix + ".q_invperm":   qinvperm,
	}
	dense, err := DequantizeEXL2LinearWeight(tensors, prefix, quantization.EXL2Config{GroupSizes: []int64{32}, OutFeatures: 32})
	if err != nil {
		t.Fatalf("DequantizeEXL2LinearWeight: %v", err)
	}
	defer dense.Close()
	values, err := tensor.Read[float32](dense)
	if err != nil {
		t.Fatalf("tensor.Read dense: %v", err)
	}
	// scale kolom 0 = 16^2 * 0.5/256 = 0.5; (10-8)*0.5 = 1 di [out0][in0].
	if values[0] != 1 {
		t.Fatalf("exl2 binding dense[0] = %v, want 1", values[0])
	}
	delete(tensors, prefix+".q_scale")
	if _, err := DequantizeEXL2LinearWeight(tensors, prefix, quantization.EXL2Config{GroupSizes: []int64{32}, OutFeatures: 32}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("missing q_scale error = %v, want ErrInvalidArgument", err)
	}
}
