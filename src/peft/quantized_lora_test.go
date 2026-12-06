package peft

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// TestLoRAOnQuantizedLinearForward adalah bukti penautan T6.5/T6.7:
// LoRA dapat membungkus proyektor terkuantisasi weight-only dan forward
// berjalan (pelatihan model penuh tetap ranah TASK_7).
func TestLoRAOnQuantizedLinearForward(t *testing.T) {
	source, err := nn.NewLinear("fc", nn.LinearConfig{In: 8, Out: 6, DType: dtype.Float32, RNG: nn.NewRNG(3)})
	if err != nil {
		t.Fatal(err)
	}
	defer source.Close()
	quantized, err := transformer.QuantizeLinear(source, transformer.QuantizedLinearConfig{Format: transformer.QuantizedFormatInt8})
	if err != nil {
		t.Fatal(err)
	}
	defer quantized.Close()
	lora, err := NewLoRALinear("fc_lora", quantized, LoRAConfig{Rank: 2, Alpha: 4, DType: dtype.Float32, RNG: nn.NewRNG(9)})
	if err != nil {
		t.Fatalf("LoRA wrap quantized: %v", err)
	}
	defer lora.Close()

	tape, err := nn.NewTape()
	if err != nil {
		t.Fatal(err)
	}
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
	inputTensor, err := tensor.From([]float32{0.5, -1, 2, 0.25, 1, -0.5, 0.75, 3, -2, 1.5, 0, 0.5, -0.25, 1, 2, -1}, int64(2), int64(8))
	if err != nil {
		t.Fatal(err)
	}
	defer inputTensor.Close()
	input, err := tape.NewVariable(inputTensor, false)
	if err != nil {
		t.Fatal(err)
	}
	output, err := lora.Forward(ctx, input)
	if err != nil {
		t.Fatalf("LoRA forward on quantized base: %v", err)
	}
	value, err := output.Value()
	if err != nil {
		t.Fatal(err)
	}
	defer value.Close()
	meta, err := value.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	dims := meta.Shape().Dims()
	if len(dims) != 2 || dims[0] != 2 || dims[1] != 6 {
		t.Fatalf("output dims = %v, want [2 6]", dims)
	}
}
