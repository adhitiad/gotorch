package nn

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestRoPEMatchesHuggingFaceRotateHalfReference mem-pin vektor referensi yang
// dihitung manual dari rumus Hugging Face:
//
//	inv_freq[i] = theta^(-2i/d),  freqs = pos * inv_freq
//	rotate_half(x) = [-x[d/2:], x[:d/2]]
//	out = x * cos(freqs) + rotate_half(x) * sin(freqs)
//
// Untuk d=4, theta=10000, posisi 1, dan x=[5,6,7,8]: freqs=[1,0.01],
// cos=[cos1,cos0.01], sin=[sin1,sin0.01], rotate_half(x)=[-7,-8,5,6].
// Implementasi harus memakai pasangan split-half, bukan pasangan bersebelahan.
func TestRoPEMatchesHuggingFaceRotateHalfReference(t *testing.T) {
	input := newTestTensor(t, dtype.Float64, []int64{1, 1, 2, 4}, []float64{
		1, 2, 3, 4,
		5, 6, 7, 8,
	})
	cosine := newTestTensor(t, dtype.Float64, []int64{2, 2}, []float64{
		1, 1,
		math.Cos(1), math.Cos(0.01),
	})
	sine := newTestTensor(t, dtype.Float64, []int64{2, 2}, []float64{
		0, 0,
		math.Sin(1), math.Sin(0.01),
	})
	inputs := []*tensor.Tensor{input, cosine, sine}

	tape, ctx := newTestContext(t)
	defer tape.Close()
	output, err := RoPE(ctx,
		variableOf(t, tape, input, true),
		variableOf(t, tape, cosine, false),
		variableOf(t, tape, sine, false),
	)
	if err != nil {
		t.Fatalf("rope: %v", err)
	}
	want := []float64{
		1, 2, 3, 4,
		-3.188785364314577, 5.91970133582666, 7.98947106511646, 8.059599003338322,
	}
	assertClose(t, "rope rotate_half reference", tensorValues(t, mustValue(t, output)), want, 1e-12)

	checkArgumentGradient(t, 0, inputs, func(ctx *Context, variables []*autograd.Variable) (*autograd.Variable, error) {
		return RoPE(ctx, variables[0], variables[1], variables[2])
	})
}

// TestGELUVariantsMatchReferenceValues membedakan GELU exact (erf, default
// PyTorch/ONNX) dari pendekatan tanh (gelu_new) dengan nilai referensi manual.
func TestGELUVariantsMatchReferenceValues(t *testing.T) {
	input := newTestTensor(t, dtype.Float64, []int64{1, 3}, []float64{1, -1, 2})
	tape, ctx := newTestContext(t)
	defer tape.Close()

	for _, tc := range []struct {
		name string
		ctor func(string) (*Activation, error)
		want []float64
	}{
		{
			name: "exact",
			ctor: NewGELU,
			want: []float64{0.8413447460685429, -0.15865525393145707, 1.9544997361036416},
		},
		{
			name: "tanh",
			ctor: NewGELUTanh,
			want: []float64{0.8411919906082768, -0.15880800939172326, 1.954597694087775},
		},
	} {
		activation, err := tc.ctor(tc.name)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		leaf := variableOf(t, tape, input, false)
		output, err := activation.Forward(ctx, leaf)
		if err != nil {
			activation.Close()
			t.Fatalf("%s forward: %v", tc.name, err)
		}
		assertClose(t, tc.name, tensorValues(t, mustValue(t, output)), tc.want, 1e-12)
		if err := activation.Close(); err != nil {
			t.Fatalf("%s close: %v", tc.name, err)
		}
	}
}
