package peft

import (
	"math/rand"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// BenchmarkLoRAOverheadF32 mengukur overhead forward LoRA terhadap
// linear base yang sama (batch 32, in/out 16, rank 4, Float32,
// satu tape persisten). Angka dipakai sebagai record kualifikasi
// T35.5 pada host yang menjalankannya, bukan jaminan throughput.
func BenchmarkLoRAOverheadF32(b *testing.B) {
	tape := autograd.NewTape()
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		b.Fatal(err)
	}
	if err := nn.RegisterOperations(tape); err != nil {
		b.Fatal(err)
	}
	base, err := nn.NewLinear("base", nn.LinearConfig{
		In: 16, Out: 16, DType: dtype.Float32, Bias: true, RNG: nn.NewRNG(42),
	})
	if err != nil {
		b.Fatal(err)
	}
	defer base.Close()
	wrapper, err := NewLoRALinear("lora", base, LoRAConfig{
		Rank: 4, Alpha: 8, DType: dtype.Float32, RNG: rand.New(rand.NewSource(7)),
	})
	if err != nil {
		b.Fatal(err)
	}
	defer wrapper.Close()
	values := make([]float32, 32*16)
	for i := range values {
		values[i] = float32((i%7)-3) * 0.1
	}
	inputTensor, err := tensor.From(values, 32, 16)
	if err != nil {
		b.Fatal(err)
	}
	defer inputTensor.Close()
	input, err := tape.NewVariable(inputTensor, false)
	if err != nil {
		b.Fatal(err)
	}
	var sink *autograd.Variable
	b.Run("base", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			out, err := base.Forward(ctx, input)
			if err != nil {
				b.Fatal(err)
			}
			sink = out
		}
	})
	b.Run("lora_rank4", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			out, err := wrapper.Forward(ctx, input)
			if err != nil {
				b.Fatal(err)
			}
			sink = out
		}
	})
	if sink == nil {
		b.Fatal("benchmark tidak menghasilkan output")
	}
}
