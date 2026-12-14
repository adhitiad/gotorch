package nn

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// setLinearValuesT48 mengisi bobot/bias Linear dengan pola deterministik
// yang dapat direproduksi kedua jalur (normal dan borrowed).
func setLinearValuesT48(t *testing.T, layer *Linear) {
	t.Helper()
	if err := layer.Weight.Update(func(current []float64) ([]float64, error) {
		out := make([]float64, len(current))
		for i := range out {
			out[i] = float64(int64(i*37)%11)/4.0 - 1.25
		}
		return out, nil
	}); err != nil {
		t.Fatal(err)
	}
	if layer.Bias != nil {
		if err := layer.Bias.Update(func(current []float64) ([]float64, error) {
			out := make([]float64, len(current))
			for i := range out {
				out[i] = float64(i%5)/3.0 - 0.5
			}
			return out, nil
		}); err != nil {
			t.Fatal(err)
		}
	}
}

func linearForwardValuesT48(t *testing.T, layer *Linear, dt dtype.DType, borrowed bool, inputDims []int64, inputValues []float64) ([]float64, int) {
	t.Helper()
	tape, err := NewTape()
	if err != nil {
		t.Fatal(err)
	}
	defer tape.Close()
	var ctx *Context
	if borrowed {
		ctx, err = NewContextWithBorrowedLeaves(tape)
	} else {
		ctx, err = NewContext(tape)
	}
	if err != nil {
		t.Fatal(err)
	}
	if borrowed {
		defer ctx.ReleaseComputeRegistry()
	}
	var inputTensor *tensor.Tensor
	switch dt {
	case dtype.Float32:
		values := make([]float32, len(inputValues))
		for i, v := range inputValues {
			values[i] = float32(v)
		}
		inputTensor, err = tensor.From(values, inputDims...)
	case dtype.Float64:
		inputTensor, err = tensor.From(inputValues, inputDims...)
	}
	if err != nil {
		t.Fatal(err)
	}
	defer inputTensor.Close()
	input, err := tape.NewVariable(inputTensor, false)
	if err != nil {
		t.Fatal(err)
	}
	nodesBefore := tape.NodeCount()
	out, err := layer.Forward(ctx, input)
	if err != nil {
		t.Fatal(err)
	}
	nodesAdded := tape.NodeCount() - nodesBefore
	outValue, err := out.Value()
	if err != nil {
		t.Fatal(err)
	}
	defer outValue.Close()
	switch dt {
	case dtype.Float32:
		got32, err := tensor.Read[float32](outValue)
		if err != nil {
			t.Fatal(err)
		}
		got := make([]float64, len(got32))
		for i, v := range got32 {
			got[i] = float64(v)
		}
		return got, nodesAdded
	case dtype.Float64:
		got, err := tensor.Read[float64](outValue)
		if err != nil {
			t.Fatal(err)
		}
		return got, nodesAdded
	default:
		t.Fatalf("dtype %s tidak didukung", dt)
		return nil, 0
	}
}

// TestLinearFastPathParityT48 membuktikan jalur cepat borrowed T48.4
// menghasilkan nilai yang sama dengan jalur tape biasa — bit-identical
// termasuk bias, karena epilog bias terfusi di kernel menambahkannya
// dalam float64 sebelum pembulatan akhir seperti jalur lama — dan
// benar-benar aktif (node tape yang ditambahkan lebih sedikit karena
// tidak ada node op Linear maupun leaf salinan parameter).
func TestLinearFastPathParityT48(t *testing.T) {
	cases := []struct {
		name   string
		dtype  dtype.DType
		bias   bool
		exact  bool
		maxRel float64
	}{
		{"f32_bias", dtype.Float32, true, true, 0},
		{"f32_no_bias", dtype.Float32, false, true, 0},
		{"f64_bias", dtype.Float64, true, true, 0},
		{"f64_no_bias", dtype.Float64, false, true, 0},
	}
	inputValues := []float64{
		0.5, -1.25, 2.0, 0.75, -0.3,
		1.5, 0.25, -0.75, 3.0, 1.1,
		-2.0, 0.4, 0.9, -1.6, 0.2,
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			layer, err := NewLinear("lin", LinearConfig{
				In: 5, Out: 7, DType: tc.dtype, Bias: tc.bias, RNG: NewRNG(11),
			})
			if err != nil {
				t.Fatal(err)
			}
			defer layer.Close()
			setLinearValuesT48(t, layer)

			want, wantNodes := linearForwardValuesT48(t, layer, tc.dtype, false, []int64{3, 5}, inputValues)
			got, gotNodes := linearForwardValuesT48(t, layer, tc.dtype, true, []int64{3, 5}, inputValues)

			if len(got) != len(want) {
				t.Fatalf("panjang output got %d, want %d", len(got), len(want))
			}
			for i := range want {
				if tc.exact {
					if math.Float64bits(got[i]) != math.Float64bits(want[i]) {
						t.Fatalf("index %d: got %v, want bit-identical %v", i, got[i], want[i])
					}
					continue
				}
				diff := math.Abs(got[i] - want[i])
				limit := tc.maxRel * (1 + math.Abs(want[i]))
				if diff > limit {
					t.Fatalf("index %d: got %v, want %v (diff %v > %v)", i, got[i], want[i], diff, limit)
				}
			}
			// Bukti jalur cepat aktif: jalur biasa menambahkan leaf
			// bobot (+bias) dan satu node op; jalur cepat hanya
			// menambahkan satu leaf output.
			wantMinNodes := 2
			if tc.bias {
				wantMinNodes = 3
			}
			if wantNodes < wantMinNodes {
				t.Fatalf("jalur biasa menambahkan %d node, want >= %d", wantNodes, wantMinNodes)
			}
			if gotNodes != 1 {
				t.Fatalf("jalur cepat borrowed menambahkan %d node, want 1 (leaf output)", gotNodes)
			}
		})
	}
}

// TestLinearFastPathShapeErrorT48 memastikan bentuk input yang salah
// pada context borrowed tetap menghasilkan error jalur lama (gerbang
// menolak, pemanggil jatuh ke jalur biasa).
func TestLinearFastPathShapeErrorT48(t *testing.T) {
	layer, err := NewLinear("lin", LinearConfig{In: 5, Out: 7, DType: dtype.Float32, Bias: true, RNG: NewRNG(3)})
	if err != nil {
		t.Fatal(err)
	}
	defer layer.Close()

	tape, err := NewTape()
	if err != nil {
		t.Fatal(err)
	}
	defer tape.Close()
	ctx, err := NewContextWithBorrowedLeaves(tape)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.ReleaseComputeRegistry()
	inputTensor, err := tensor.From([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer inputTensor.Close()
	input, err := tape.NewVariable(inputTensor, false)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := layer.Forward(ctx, input); err == nil {
		t.Fatal("forward bentuk salah pada context borrowed berhasil, want error")
	}
}

// TestLinearNormalContextBackwardT48 memastikan jalur pelatihan pada
// context biasa tidak berubah: backward melalui Linear tetap
// menghasilkan gradien bobot.
func TestLinearNormalContextBackwardT48(t *testing.T) {
	layer, err := NewLinear("lin", LinearConfig{In: 4, Out: 3, DType: dtype.Float64, Bias: true, RNG: NewRNG(5)})
	if err != nil {
		t.Fatal(err)
	}
	defer layer.Close()
	setLinearValuesT48(t, layer)

	tape, err := NewTape()
	if err != nil {
		t.Fatal(err)
	}
	defer tape.Close()
	ctx, err := NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
	inputTensor, err := tensor.From([]float64{1, -0.5, 2, 0.25}, 1, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer inputTensor.Close()
	input, err := tape.NewVariable(inputTensor, true)
	if err != nil {
		t.Fatal(err)
	}
	out, err := layer.Forward(ctx, input)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(context.Background(), out); err != nil {
		t.Fatal(err)
	}
	grad, err := ctx.Gradient(layer.Weight)
	if err != nil {
		t.Fatalf("gradien bobot setelah backward context biasa: %v", err)
	}
	defer grad.Close()
	values, err := tensor.Read[float64](grad)
	if err != nil {
		t.Fatal(err)
	}
	nonzero := false
	for _, v := range values {
		if v != 0 {
			nonzero = true
		}
	}
	if !nonzero {
		t.Fatal("gradien bobot seluruhnya nol setelah backward context biasa")
	}
}

// TestContextComputeRegistryLifecycleT48 mem-pin kontrak registry
// malas context: pembuatan sekali, pelepasan idempoten, pembuatan
// ulang setelah lepas.
func TestContextComputeRegistryLifecycleT48(t *testing.T) {
	tape := autograd.NewTape()
	defer tape.Close()
	ctx, err := NewContextWithBorrowedLeaves(tape)
	if err != nil {
		t.Fatal(err)
	}
	if err := ctx.ReleaseComputeRegistry(); err != nil {
		t.Fatalf("release sebelum buat: %v", err)
	}
	first, err := ctx.ComputeRegistry()
	if err != nil {
		t.Fatal(err)
	}
	second, err := ctx.ComputeRegistry()
	if err != nil {
		t.Fatal(err)
	}
	if first != second {
		t.Fatal("ComputeRegistry membuat registry baru per panggilan, want dipakai ulang")
	}
	if err := ctx.ReleaseComputeRegistry(); err != nil {
		t.Fatal(err)
	}
	if err := ctx.ReleaseComputeRegistry(); err != nil {
		t.Fatalf("release kedua: %v", err)
	}
	third, err := ctx.ComputeRegistry()
	if err != nil {
		t.Fatal(err)
	}
	if third == first {
		t.Fatal("registry sesudah release masih registry lama yang sudah ditutup")
	}
	if err := ctx.ReleaseComputeRegistry(); err != nil {
		t.Fatal(err)
	}
}
