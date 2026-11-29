package quantization

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestQLoRALayerNew(t *testing.T) {
	// Base weight int8 [2, 3].
	base, err := tensor.NewTensor(dtype.Int8, int64(2), int64(3))
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(base, []int8{1, 2, 3, 4, 5, 6}); err != nil {
		base.Close()
		t.Fatalf("Write: %v", err)
	}
	defer base.Close()

	params := QuantParams{
		Scheme:     SchemePerTensor,
		Scales:     []float64{0.5},
		ZeroPoints: []int64{0},
	}

	// LoRA A [rank=2, in_features=3], B [out_features=2, rank=2].
	a, err := tensor.NewTensor(dtype.Float32, int64(2), int64(3))
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(a, []float32{0.1, 0.2, 0.3, 0.4, 0.5, 0.6}); err != nil {
		a.Close()
		t.Fatalf("Write: %v", err)
	}
	defer a.Close()

	b, err := tensor.NewTensor(dtype.Float32, int64(2), int64(2))
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(b, []float32{0.7, 0.8, 0.9, 1.0}); err != nil {
		b.Close()
		t.Fatalf("Write: %v", err)
	}
	defer b.Close()

	layer, err := NewQLoRALayer(base, params, a, b, int64(2), 1.0)
	if err != nil {
		t.Fatalf("NewQLoRALayer: %v", err)
	}
	if layer.LoRARank != 2 {
		t.Fatalf("LoRARank = %d, want 2", layer.LoRARank)
	}
	if layer.LoRAAlpha != 1.0 {
		t.Fatalf("LoRAAlpha = %g, want 1.0", layer.LoRAAlpha)
	}
	if len(layer.BaseDims) != 2 || layer.BaseDims[0] != 2 || layer.BaseDims[1] != 3 {
		t.Fatalf("BaseDims = %v, want [2 3]", layer.BaseDims)
	}
}

func TestQLoRALayerNewErrors(t *testing.T) {
	base, _ := tensor.NewTensor(dtype.Int8, int64(2), int64(3))
	defer base.Close()
	params := QuantParams{
		Scheme:     SchemePerTensor,
		Scales:     []float64{0.5},
		ZeroPoints: []int64{0},
	}
	a, _ := tensor.NewTensor(dtype.Float32, int64(2), int64(3))
	defer a.Close()
	b, _ := tensor.NewTensor(dtype.Float32, int64(2), int64(2))
	defer b.Close()

	// Nil base weight.
	if _, err := NewQLoRALayer(nil, params, a, b, 2, 1.0); err == nil {
		t.Fatal("expected error for nil base weight")
	}
	// Invalid params (skema tidak diketahui).
	if _, err := NewQLoRALayer(base, QuantParams{Scheme: Scheme(99)}, a, b, 2, 1.0); err == nil {
		t.Fatal("expected error for invalid params")
	}
	// Nil LoRA A.
	if _, err := NewQLoRALayer(base, params, nil, b, 2, 1.0); err == nil {
		t.Fatal("expected error for nil LoRA A")
	}
	// Zero rank.
	if _, err := NewQLoRALayer(base, params, a, b, 0, 1.0); err == nil {
		t.Fatal("expected error for zero rank")
	}
	// Zero alpha.
	if _, err := NewQLoRALayer(base, params, a, b, 2, 0); err == nil {
		t.Fatal("expected error for zero alpha")
	}
}

func TestQLoRALayerForward(t *testing.T) {
	// Base weight [2, 3] int8, skala 0.5 => nilai asli = q * 0.5.
	base, err := tensor.NewTensor(dtype.Int8, int64(2), int64(3))
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(base, []int8{1, 2, 3, 4, 5, 6}); err != nil {
		base.Close()
		t.Fatalf("Write: %v", err)
	}
	defer base.Close()

	params := QuantParams{
		Scheme:     SchemePerTensor,
		Scales:     []float64{0.5},
		ZeroPoints: []int64{0},
	}

	// LoRA A [2, 3], B [2, 2], rank=2, alpha=1.0 => scale=0.5.
	a, err := tensor.NewTensor(dtype.Float32, int64(2), int64(3))
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(a, []float32{0.1, 0.2, 0.3, 0.4, 0.5, 0.6}); err != nil {
		a.Close()
		t.Fatalf("Write: %v", err)
	}
	defer a.Close()

	b, err := tensor.NewTensor(dtype.Float32, int64(2), int64(2))
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(b, []float32{0.7, 0.8, 0.9, 1.0}); err != nil {
		b.Close()
		t.Fatalf("Write: %v", err)
	}
	defer b.Close()

	layer, err := NewQLoRALayer(base, params, a, b, int64(2), 1.0)
	if err != nil {
		t.Fatalf("NewQLoRALayer: %v", err)
	}

	// Input [1, 3].
	x, err := tensor.NewTensor(dtype.Float32, int64(1), int64(3))
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(x, []float32{1.0, 2.0, 3.0}); err != nil {
		x.Close()
		t.Fatalf("Write: %v", err)
	}
	defer x.Close()

	out, err := layer.Forward(x)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}
	defer out.Close()

	outValues, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if len(outValues) != 2 {
		t.Fatalf("out length = %d, want 2", len(outValues))
	}

	// Verifikasi secara manual.
	// Base dequantized: [0.5, 1.0, 1.5, 2.0, 2.5, 3.0] (q*0.5)
	// Base[0] = [0.5, 1.0, 1.5], Base[1] = [2.0, 2.5, 3.0]
	// x = [1, 2, 3]
	// base out[0] = 0.5*1 + 1.0*2 + 1.5*3 = 0.5 + 2 + 4.5 = 7.0
	// base out[1] = 2.0*1 + 2.5*2 + 3.0*3 = 2 + 5 + 9 = 16.0
	// LoRA A @ x: A[0] = [0.1, 0.2, 0.3] -> 0.1+0.4+0.9 = 1.4; A[1] = [0.4, 0.5, 0.6] -> 0.4+1.0+1.8 = 3.2
	// B @ (A@x): B[0] = [0.7, 0.8] -> 0.7*1.4 + 0.8*3.2 = 0.98 + 2.56 = 3.54; B[1] = [0.9, 1.0] -> 0.9*1.4 + 1.0*3.2 = 1.26 + 3.2 = 4.46
	// scale = 1.0/2 = 0.5
	// lora out[0] = 0.5 * 3.54 = 1.77; lora out[1] = 0.5 * 4.46 = 2.23
	// total out[0] = 7.0 + 1.77 = 8.77; total out[1] = 16.0 + 2.23 = 18.23
	expected := []float32{8.77, 18.23}
	for i, v := range expected {
		if math_abs32(outValues[i]-v) > 0.01 {
			t.Fatalf("out[%d] = %g, want ~%g", i, outValues[i], v)
		}
	}
}

func TestQLoRALayerForwardErrors(t *testing.T) {
	base, _ := tensor.NewTensor(dtype.Int8, int64(2), int64(3))
	defer base.Close()
	params := QuantParams{
		Scheme:     SchemePerTensor,
		Scales:     []float64{0.5},
		ZeroPoints: []int64{0},
	}
	a, _ := tensor.NewTensor(dtype.Float32, int64(2), int64(3))
	defer a.Close()
	b, _ := tensor.NewTensor(dtype.Float32, int64(2), int64(2))
	defer b.Close()
	layer, err := NewQLoRALayer(base, params, a, b, int64(2), 1.0)
	if err != nil {
		t.Fatalf("NewQLoRALayer: %v", err)
	}

	// Nil input.
	if _, err := layer.Forward(nil); err == nil {
		t.Fatal("expected error for nil input")
	}
	// Wrong input dtype.
	intX, _ := tensor.NewTensor(dtype.Int8, int64(1), int64(3))
	defer intX.Close()
	if _, err := layer.Forward(intX); err == nil {
		t.Fatal("expected error for int8 input")
	}
	// Wrong input in_features.
	wrongX, _ := tensor.NewTensor(dtype.Float32, int64(1), int64(4))
	defer wrongX.Close()
	if err := tensor.Write(wrongX, []float32{1, 2, 3, 4}); err != nil {
		t.Fatalf("Write: %v", err)
	}
	if _, err := layer.Forward(wrongX); err == nil {
		t.Fatal("expected error for wrong in_features")
	}
}

func TestQLoRALayerGetSetLoRAParams(t *testing.T) {
	base, _ := tensor.NewTensor(dtype.Int8, int64(2), int64(3))
	defer base.Close()
	params := QuantParams{
		Scheme:     SchemePerTensor,
		Scales:     []float64{0.5},
		ZeroPoints: []int64{0},
	}
	a, _ := tensor.NewTensor(dtype.Float32, int64(2), int64(3))
	defer a.Close()
	if err := tensor.Write(a, []float32{0.1, 0.2, 0.3, 0.4, 0.5, 0.6}); err != nil {
		t.Fatalf("Write: %v", err)
	}
	b, _ := tensor.NewTensor(dtype.Float32, int64(2), int64(2))
	defer b.Close()
	if err := tensor.Write(b, []float32{0.7, 0.8, 0.9, 1.0}); err != nil {
		t.Fatalf("Write: %v", err)
	}
	layer, err := NewQLoRALayer(base, params, a, b, int64(2), 1.0)
	if err != nil {
		t.Fatalf("NewQLoRALayer: %v", err)
	}

	aVals, bVals := layer.GetLoRAParameters()
	if len(aVals) != 6 {
		t.Fatalf("aVals length = %d, want 6", len(aVals))
	}
	if len(bVals) != 4 {
		t.Fatalf("bVals length = %d, want 4", len(bVals))
	}

	// Update parameters.
	newA := make([]float32, 6)
	newB := make([]float32, 4)
	for i := range newA {
		newA[i] = float32(i + 1)
	}
	for i := range newB {
		newB[i] = float32(i + 10)
	}
	if err := layer.SetLoRAParameters(newA, newB); err != nil {
		t.Fatalf("SetLoRAParameters: %v", err)
	}

	aVals2, bVals2 := layer.GetLoRAParameters()
	for i, v := range newA {
		if aVals2[i] != v {
			t.Fatalf("aVals2[%d] = %g, want %g", i, aVals2[i], v)
		}
	}
	for i, v := range newB {
		if bVals2[i] != v {
			t.Fatalf("bVals2[%d] = %g, want %g", i, bVals2[i], v)
		}
	}
}

func TestQLoRALayerSetLoRAParamsErrors(t *testing.T) {
	base, _ := tensor.NewTensor(dtype.Int8, int64(2), int64(3))
	defer base.Close()
	params := QuantParams{
		Scheme:     SchemePerTensor,
		Scales:     []float64{0.5},
		ZeroPoints: []int64{0},
	}
	a, _ := tensor.NewTensor(dtype.Float32, int64(2), int64(3))
	defer a.Close()
	b, _ := tensor.NewTensor(dtype.Float32, int64(2), int64(2))
	defer b.Close()
	layer, err := NewQLoRALayer(base, params, a, b, int64(2), 1.0)
	if err != nil {
		t.Fatalf("NewQLoRALayer: %v", err)
	}

	// Wrong length A.
	if err := layer.SetLoRAParameters([]float32{1, 2}, []float32{1, 2, 3, 4}); err == nil {
		t.Fatal("expected error for wrong A length")
	}
	// Wrong length B.
	if err := layer.SetLoRAParameters([]float32{1, 2, 3, 4, 5, 6}, []float32{1, 2}); err == nil {
		t.Fatal("expected error for wrong B length")
	}
}
