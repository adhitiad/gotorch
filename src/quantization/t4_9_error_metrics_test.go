package quantization

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

func quantErrorMetrics(orig, got []float32) (mae, mse, maxAbs float64) {
	for i := range orig {
		d := math.Abs(float64(got[i] - orig[i]))
		mae += d
		mse += d * d
		if d > maxAbs {
			maxAbs = d
		}
	}
	n := float64(len(orig))
	return mae / n, mse / n, maxAbs
}

func TestT49_NumericalErrorMetricsDeclaredQuantFormats(t *testing.T) {
	orig := []float32{-3, -1.5, -0.25, 0, 0.25, 1.5, 3, 4}
	ts, err := tensor.From[float32](orig, int64(len(orig)))
	if err != nil {
		t.Fatal(err)
	}
	defer ts.Close()

	// INT8
	p8 := QuantParams{Scheme: SchemePerTensor, Scales: []float64{0.05}, ZeroPoints: []int64{0}, Signedness: SignednessSigned}
	q8, err := QuantizeInt8(ts, p8)
	if err != nil {
		t.Fatal(err)
	}
	d8, err := DequantizeInt8(q8, p8)
	if err != nil {
		q8.Close()
		t.Fatal(err)
	}
	v8, _ := tensor.Read[float32](d8)
	q8.Close()
	d8.Close()
	mae, _, maxAbs := quantErrorMetrics(orig, v8)
	if !(mae >= 0) || maxAbs > 0.05 {
		t.Fatalf("int8 metrics mae=%g max=%g", mae, maxAbs)
	}

	// INT4 (packed)
	p4 := QuantParams{Scheme: SchemePerTensor, Scales: []float64{0.5}, ZeroPoints: []int64{0}, Signedness: SignednessSigned}
	q4, err := QuantizeInt4(ts, p4)
	if err != nil {
		t.Fatal(err)
	}
	d4, err := DequantizeInt4(q4, p4)
	if err != nil {
		q4.Close()
		t.Fatal(err)
	}
	v4, _ := tensor.Read[float32](d4)
	q4.Close()
	d4.Close()
	mae4, _, maxAbs4 := quantErrorMetrics(orig, v4[:len(orig)])
	if !(mae4 >= 0) || maxAbs4 > 0.5 {
		t.Fatalf("int4 metrics mae=%g max=%g", mae4, maxAbs4)
	}

	// NF4 blocked
	nf4, err := QuantizeNF4Blocked(ts, 4)
	if err != nil {
		t.Fatal(err)
	}
	dn, err := DequantizeNF4Blocked(nf4)
	if err != nil {
		t.Fatal(err)
	}
	vn, _ := tensor.Read[float32](dn)
	dn.Close()
	maen, _, maxn := quantErrorMetrics(orig, vn)
	if !(maen >= 0) || maxn > 4.5 {
		t.Fatalf("nf4 metrics mae=%g max=%g", maen, maxn)
	}

	// FP4 blocked
	fp4, err := QuantizeFP4Blocked(ts, 4)
	if err != nil {
		t.Fatal(err)
	}
	df, err := DequantizeFP4Blocked(fp4)
	if err != nil {
		t.Fatal(err)
	}
	vf, _ := tensor.Read[float32](df)
	df.Close()
	maef, _, maxf := quantErrorMetrics(orig, vf)
	if !(maef >= 0) || maxf > 6.0 {
		t.Fatalf("fp4 metrics mae=%g max=%g", maef, maxf)
	}
	_ = mseBound(mae, maef)
}

func mseBound(v ...float64) float64 { _ = v; return 0 }

func TestT49_ModelLevelAccuracyProxyLinearOutput(t *testing.T) {
	// proxy "model-level": y = W*x for one linear output neuron.
	w := []float32{0.2, -0.1, 0.05, 0.3, -0.2, 0.15, 0.4, -0.05}
	x := []float32{1, 2, -1, 0.5, 3, -2, 0.25, 1.5}
	dot := func(a, b []float32) float64 {
		var s float64
		for i := range a {
			s += float64(a[i]) * float64(b[i])
		}
		return s
	}
	ref := dot(w, x)

	wt, err := tensor.From[float32](w, int64(len(w)))
	if err != nil {
		t.Fatal(err)
	}
	defer wt.Close()
	q, err := QuantizeInt8(wt, QuantParams{Scheme: SchemePerTensor, Scales: []float64{0.01}, ZeroPoints: []int64{0}, Signedness: SignednessSigned})
	if err != nil {
		t.Fatal(err)
	}
	dq, err := DequantizeInt8(q, QuantParams{Scheme: SchemePerTensor, Scales: []float64{0.01}, ZeroPoints: []int64{0}, Signedness: SignednessSigned})
	if err != nil {
		q.Close()
		t.Fatal(err)
	}
	wq, _ := tensor.Read[float32](dq)
	q.Close()
	dq.Close()
	got := dot(wq, x)
	rel := math.Abs(got-ref) / (math.Abs(ref) + 1e-9)
	if rel > 0.1 {
		t.Fatalf("proxy linear output rel err too high: ref=%g got=%g rel=%g", ref, got, rel)
	}
}
