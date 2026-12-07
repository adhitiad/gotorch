package interop

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Toleransi parity yang terpin untuk harness T14.7. Operator integer
// dibandingkan terhadap formula referensi independen yang ditulis ulang
// dari persamaan spesifikasi ONNX di dalam tes ini (bukan memanggil
// implementasi executor), sehingga perbandingan bersifat independen.
const (
	parityIntAbsTol = 1 // satu satuan kuantisasi
)

// refMatMulInteger menghitung referensi float64 independen untuk
// MatMulInteger dan mengembalikannya sebagai int64 per elemen.
func refMatMulInteger(a []int8, b []int8, m, k, n int, aZP, bZP int64) []int64 {
	out := make([]int64, m*n)
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			var acc int64
			for p := 0; p < k; p++ {
				acc += (int64(a[i*k+p]) - aZP) * (int64(b[p*n+j]) - bZP)
			}
			out[i*n+j] = acc
		}
	}
	return out
}

// refQLinearAdd menghitung referensi QLinearAdd dari dekuantisasi float.
func refQLinearAdd(a []int64, b []int64, aZP, bZP int64, aScale, bScale, cScale float64, cZP int64) []float64 {
	out := make([]float64, len(a))
	for i := range a {
		sum := float64(a[i]-aZP)*aScale + float64(b[i]-bZP)*bScale
		out[i] = math.Round(sum/cScale) + float64(cZP)
	}
	return out
}

func parityReport(t *testing.T, name string, got, want []float64, absTol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: length got %d want %d", name, len(got), len(want))
	}
	maxAbs := 0.0
	maxRel := 0.0
	for i := range got {
		diff := math.Abs(got[i] - want[i])
		if diff > maxAbs {
			maxAbs = diff
		}
		denom := math.Max(1, math.Abs(want[i]))
		if rel := diff / denom; rel > maxRel {
			maxRel = rel
		}
	}
	t.Logf("METRIC %s max_abs_error=%g max_rel_error=%g tolerance=%g", name, maxAbs, maxRel, absTol)
	if maxAbs > absTol {
		t.Fatalf("%s: max abs error %g exceeds tolerance %g (got %v want %v)", name, maxAbs, absTol, got, want)
	}
}

// TestQOpParityVsFloatReference membandingkan executor QOperator terhadap
// formula referensi float independen dengan toleransi terpin. Ini adalah
// harness isolasi T14.7: referensi dihitung di dalam tes dan executor
// adalah satu-satunya jalur runtime yang diukur.
func TestQOpParityVsFloatReference(t *testing.T) {
	t.Run("MatMulInteger int8", func(t *testing.T) {
		aVals := []int8{2, 3, 4, 5, 6, 7}
		bVals := []int8{1, 0, 0, 1, 1, 1}
		wantInt := refMatMulInteger(aVals, bVals, 2, 3, 2, 1, 0)
		want := make([]float64, len(wantInt))
		for i, v := range wantInt {
			want[i] = float64(v)
		}

		aZP := mustTensorU8(t, []uint8{1}, 1)
		defer aZP.Close()
		model := qopModel(
			[]ONNXNode{{
				Name: "mmi", OpType: "MatMulInteger", Inputs: []string{"A", "B", "a_zp"}, Outputs: []string{"Y"},
				Attributes: map[string]ONNXAttribute{}, GoTorchOp: onnxKernelMatMulInteger, Status: StatusExperimental,
			}},
			[]ONNXValueInfo{
				{Name: "A", DType: dtype.Int8, Shape: []int64{2, 3}, ShapeKnown: true},
				{Name: "B", DType: dtype.Int8, Shape: []int64{3, 2}, ShapeKnown: true},
			},
			[]ONNXValueInfo{{Name: "Y", DType: dtype.Int32, Shape: []int64{2, 2}, ShapeKnown: true}},
			map[string]*tensor.Tensor{"a_zp": aZP},
		)
		executor, err := NewONNXExecutor(model, testCPUBackend{})
		if err != nil {
			t.Fatalf("NewONNXExecutor: %v", err)
		}
		defer executor.Close()
		A := mustTensorI8(t, aVals, 2, 3)
		defer A.Close()
		B := mustTensorI8(t, bVals, 3, 2)
		defer B.Close()
		outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"A": A, "B": B})
		if err != nil {
			t.Fatalf("Run: %v", err)
		}
		gotInt, err := tensor.Read[int32](outputs["Y"])
		if err != nil {
			t.Fatalf("Read Y: %v", err)
		}
		got := make([]float64, len(gotInt))
		for i, v := range gotInt {
			got[i] = float64(v)
		}
		// MatMulInteger adalah integer eksak: toleransi 0 terhadap referensi.
		parityReport(t, "MatMulInteger", got, want, 0)
	})

	t.Run("QLinearAdd int8 and uint8", func(t *testing.T) {
		run := func(t *testing.T, aDtype dtype.DType) {
			t.Helper()
			aVals := []int64{-20, 127, -128}
			bVals := []int64{10, -30, 40}
			want := refQLinearAdd(aVals, bVals, 3, -5, 0.05, 0.25, 0.1, 2)
			// Terapkan saturasi referensi ke rentang output.
			for i := range want {
				want[i] = float64(qopSaturate(int64(math.Round(want[i])), aDtype))
			}

			aScale := mustTensorF32(t, []float32{0.05}, 1)
			defer aScale.Close()
			bScale := mustTensorF32(t, []float32{0.25}, 1)
			defer bScale.Close()
			cScale := mustTensorF32(t, []float32{0.1}, 1)
			defer cScale.Close()
			var aZP, bZP, cZP *tensor.Tensor
			var aVals8 []int8
			var bVals8 []int8
			var aValsU []uint8
			var bValsU []uint8
			inits := map[string]*tensor.Tensor{"a_scale": aScale, "b_scale": bScale, "c_scale": cScale}
			if aDtype == dtype.Int8 {
				aZP = mustTensorI8(t, []int8{3}, 1)
				bZP = mustTensorI8(t, []int8{-5}, 1)
				cZP = mustTensorI8(t, []int8{2}, 1)
				for _, v := range aVals {
					aVals8 = append(aVals8, int8(v))
				}
				for _, v := range bVals {
					bVals8 = append(bVals8, int8(v))
				}
			} else {
				// Untuk uint8, geser nilai uji ke rentang [0,255] dengan zp yang sesuai.
				aZP = mustTensorU8(t, []uint8{128}, 1)
				bZP = mustTensorU8(t, []uint8{120}, 1)
				cZP = mustTensorU8(t, []uint8{128}, 1)
				// Hitung ulang referensi untuk nilai uint8 ini.
				ua := make([]int64, len(aVals))
				ub := make([]int64, len(bVals))
				for i := range aVals {
					ua[i] = int64(uint8(aVals[i] + 128))
					ub[i] = int64(uint8(bVals[i] + 128))
				}
				want = refQLinearAdd(ua, ub, 128, 120, 0.05, 0.25, 0.1, 128)
				for i := range want {
					want[i] = float64(qopSaturate(int64(math.Round(want[i])), dtype.Uint8))
				}
				aVals = ua
				bVals = ub
				for _, v := range aVals {
					aValsU = append(aValsU, uint8(v))
				}
				for _, v := range bVals {
					bValsU = append(bValsU, uint8(v))
				}
			}
			defer aZP.Close()
			defer bZP.Close()
			defer cZP.Close()
			inits["a_zp"] = aZP
			inits["b_zp"] = bZP
			inits["c_zp"] = cZP

			model := qopModel(
				[]ONNXNode{{
					Name: "qadd", OpType: "QLinearAdd",
					Inputs:     []string{"A", "B", "a_scale", "b_scale", "a_zp", "b_zp", "c_scale", "c_zp"},
					Outputs:    []string{"Y"},
					Attributes: map[string]ONNXAttribute{},
					GoTorchOp:  onnxKernelQLinearAdd,
					Status:     StatusExperimental,
				}},
				[]ONNXValueInfo{
					{Name: "A", DType: aDtype, Shape: []int64{3}, ShapeKnown: true},
					{Name: "B", DType: aDtype, Shape: []int64{3}, ShapeKnown: true},
				},
				[]ONNXValueInfo{{Name: "Y", DType: aDtype, Shape: []int64{3}, ShapeKnown: true}},
				inits,
			)
			executor, err := NewONNXExecutor(model, testCPUBackend{})
			if err != nil {
				t.Fatalf("NewONNXExecutor: %v", err)
			}
			defer executor.Close()

			var got []float64
			if aDtype == dtype.Int8 {
				A := mustTensorI8(t, aVals8, 3)
				defer A.Close()
				B := mustTensorI8(t, bVals8, 3)
				defer B.Close()
				outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"A": A, "B": B})
				if err != nil {
					t.Fatalf("Run: %v", err)
				}
				raw, err := tensor.Read[int8](outputs["Y"])
				if err != nil {
					t.Fatalf("Read Y: %v", err)
				}
				for _, v := range raw {
					got = append(got, float64(v))
				}
			} else {
				A := mustTensorU8(t, aValsU, 3)
				defer A.Close()
				B := mustTensorU8(t, bValsU, 3)
				defer B.Close()
				outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"A": A, "B": B})
				if err != nil {
					t.Fatalf("Run: %v", err)
				}
				raw, err := tensor.Read[uint8](outputs["Y"])
				if err != nil {
					t.Fatalf("Read Y: %v", err)
				}
				for _, v := range raw {
					got = append(got, float64(v))
				}
			}
			parityReport(t, "QLinearAdd/"+aDtype.String(), got, want, parityIntAbsTol)
		}
		run(t, dtype.Int8)
		run(t, dtype.Uint8)
	})

	t.Run("DynamicQuantizeLinear", func(t *testing.T) {
		model := qopModel(
			[]ONNXNode{{
				Name: "dq", OpType: "DynamicQuantizeLinear", Inputs: []string{"x"}, Outputs: []string{"y", "y_scale", "y_zp"},
				Attributes: map[string]ONNXAttribute{}, GoTorchOp: onnxKernelDynamicQuantizeLinear, Status: StatusExperimental,
			}},
			[]ONNXValueInfo{{Name: "x", DType: dtype.Float32, Shape: []int64{4}, ShapeKnown: true}},
			[]ONNXValueInfo{
				{Name: "y", DType: dtype.Uint8, Shape: []int64{4}, ShapeKnown: true},
				{Name: "y_scale", DType: dtype.Float32, Shape: []int64{}, ShapeKnown: true},
				{Name: "y_zp", DType: dtype.Uint8, Shape: []int64{}, ShapeKnown: true},
			},
			map[string]*tensor.Tensor{},
		)
		executor, err := NewONNXExecutor(model, testCPUBackend{})
		if err != nil {
			t.Fatalf("NewONNXExecutor: %v", err)
		}
		defer executor.Close()
		xVals := []float32{-1.27, 0, 0.5, 1.28}
		x := mustTensorF32(t, xVals, 4)
		defer x.Close()
		outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x})
		if err != nil {
			t.Fatalf("Run: %v", err)
		}
		// Referensi independen.
		minV, maxV := xVals[0], xVals[0]
		for _, v := range xVals[1:] {
			if v < minV {
				minV = v
			}
			if v > maxV {
				maxV = v
			}
		}
		wantScale := float32((maxV - minV) / 255)
		wantZP := int64(math.Round(float64(-minV) / float64(wantScale)))
		wantZP = qopSaturate(wantZP, dtype.Uint8)
		want := make([]float64, len(xVals))
		for i, v := range xVals {
			want[i] = float64(qopSaturate(int64(math.Round(float64(v)/float64(wantScale)))+wantZP, dtype.Uint8))
		}
		raw, err := tensor.Read[uint8](outputs["y"])
		if err != nil {
			t.Fatalf("Read y: %v", err)
		}
		got := make([]float64, len(raw))
		for i, v := range raw {
			got[i] = float64(v)
		}
		parityReport(t, "DynamicQuantizeLinear", got, want, parityIntAbsTol)
		scaleVals, err := tensor.Read[float32](outputs["y_scale"])
		if err != nil {
			t.Fatalf("Read scale: %v", err)
		}
		if len(scaleVals) != 1 || math.Abs(float64(scaleVals[0]-wantScale)) > 1e-7 {
			t.Fatalf("scale = %v, want [%v]", scaleVals, wantScale)
		}
		zpVals, err := tensor.Read[uint8](outputs["y_zp"])
		if err != nil {
			t.Fatalf("Read zp: %v", err)
		}
		if len(zpVals) != 1 || int64(zpVals[0]) != wantZP {
			t.Fatalf("zp = %v, want [%d]", zpVals, wantZP)
		}
	})
}
