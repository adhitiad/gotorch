//go:build windows && gotorch_vulkan

package vulkan

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

// File ini memisahkan body worker verifikasi compute (yang dipanggil di dalam
// subprocess hardware) dari gate/entry-point di hardware_windows_test.go agar
// setiap file tetap ringkas. Worker dijalankan sebagai child process sehingga
// crash driver tidak mematikan binari tes.

func hardwareElementwiseBinary(t *testing.T) {
	rt := newHardwareRuntime(t)
	ctx := context.Background()
	dev := testDevice()
	const n = 4096
	a := make([]float32, n)
	b := make([]float32, n)
	for i := range a {
		a[i] = float32(i%97)*0.5 - 3
		b[i] = float32((i*31)%89)*0.25 + 1
	}
	ops := map[string]func(x, y float32) float32{
		"add": func(x, y float32) float32 { return x + y },
		"sub": func(x, y float32) float32 { return x - y },
		"mul": func(x, y float32) float32 { return x * y },
		"div": func(x, y float32) float32 { return x / y },
	}
	for _, op := range []string{"add", "sub", "mul", "div"} {
		bufA := allocBuffer(t, rt, ctx, int64(n)*4)
		bufB := allocBuffer(t, rt, ctx, int64(n)*4)
		bufOut := allocBuffer(t, rt, ctx, int64(n)*4)
		if err := rt.CopyH2D(ctx, bufA, f32ToBytes(a)); err != nil {
			t.Fatalf("%s CopyH2D a: %v", op, err)
		}
		if err := rt.CopyH2D(ctx, bufB, f32ToBytes(b)); err != nil {
			t.Fatalf("%s CopyH2D b: %v", op, err)
		}
		stream, err := rt.NewStream(ctx, dev)
		if err != nil {
			t.Fatalf("%s NewStream: %v", op, err)
		}
		if err := rt.LaunchElementwise(ctx, stream, op, dtype.Float32, bufA, bufB, bufOut, n); err != nil {
			t.Fatalf("%s LaunchElementwise: %v", op, err)
		}
		if err := stream.Synchronize(ctx); err != nil {
			t.Fatalf("%s Synchronize: %v", op, err)
		}
		_ = stream.Close()
		got := make([]byte, n*4)
		if err := rt.CopyD2H(ctx, got, bufOut); err != nil {
			t.Fatalf("%s CopyD2H: %v", op, err)
		}
		want := make([]float32, n)
		for i := range want {
			want[i] = ops[op](a[i], b[i])
		}
		closeEnough(t, bytesToF32(got), want, 1e-5, op)
	}
}

func hardwareElementwiseUnary(t *testing.T) {
	rt := newHardwareRuntime(t)
	ctx := context.Background()
	dev := testDevice()
	const n = 2048
	x := make([]float32, n)
	for i := range x {
		x[i] = float32(i%53)*0.1 - 2.0
	}
	cases := []struct {
		op   string
		fn   func(float32) float32
		tol  float32
		skip func(float32) bool
	}{
		{"relu", func(v float32) float32 {
			if v < 0 {
				return 0
			}
			return v
		}, 1e-6, nil},
		{"exp", func(v float32) float32 { return float32(math.Exp(float64(v))) }, 1e-4, func(v float32) bool { return v > 80 }},
		{"log", func(v float32) float32 { return float32(math.Log(float64(v))) }, 1e-4, func(v float32) bool { return v <= 0 }},
		{"sqrt", func(v float32) float32 { return float32(math.Sqrt(float64(v))) }, 1e-5, func(v float32) bool { return v < 0 }},
		{"sigmoid", func(v float32) float32 { return float32(1.0 / (1.0 + math.Exp(float64(-v)))) }, 1e-5, nil},
		{"tanh", func(v float32) float32 { return float32(math.Tanh(float64(v))) }, 1e-5, nil},
	}
	for _, tc := range cases {
		bufIn := allocBuffer(t, rt, ctx, int64(n)*4)
		bufOut := allocBuffer(t, rt, ctx, int64(n)*4)
		if err := rt.CopyH2D(ctx, bufIn, f32ToBytes(x)); err != nil {
			t.Fatalf("%s CopyH2D: %v", tc.op, err)
		}
		stream, err := rt.NewStream(ctx, dev)
		if err != nil {
			t.Fatalf("%s NewStream: %v", tc.op, err)
		}
		if err := rt.LaunchElementwise(ctx, stream, tc.op, dtype.Float32, bufIn, nil, bufOut, n); err != nil {
			t.Fatalf("%s LaunchElementwise: %v", tc.op, err)
		}
		_ = stream.Close()
		got := make([]byte, n*4)
		if err := rt.CopyD2H(ctx, got, bufOut); err != nil {
			t.Fatalf("%s CopyD2H: %v", tc.op, err)
		}
		gotV := bytesToF32(got)
		for i := range gotV {
			if tc.skip != nil && tc.skip(x[i]) {
				continue
			}
			want := tc.fn(x[i])
			diff := float32(math.Abs(float64(gotV[i] - want)))
			scale := float32(math.Max(math.Abs(float64(want)), 1.0))
			if diff/scale > tc.tol {
				t.Fatalf("%s[%d] = %v, want %v (in=%v)", tc.op, i, gotV[i], want, x[i])
			}
		}
	}
}

func hardwareReduce(t *testing.T) {
	rt := newHardwareRuntime(t)
	ctx := context.Background()
	dev := testDevice()
	const n = 512
	x := make([]float32, n)
	sum := 0.0
	for i := range x {
		x[i] = float32(i%17) * 0.5
		sum += float64(x[i])
	}
	for _, op := range []string{"sum", "mean"} {
		bufIn := allocBuffer(t, rt, ctx, int64(n)*4)
		bufOut := allocBuffer(t, rt, ctx, 4)
		if err := rt.CopyH2D(ctx, bufIn, f32ToBytes(x)); err != nil {
			t.Fatalf("%s CopyH2D: %v", op, err)
		}
		stream, err := rt.NewStream(ctx, dev)
		if err != nil {
			t.Fatalf("%s NewStream: %v", op, err)
		}
		if err := rt.LaunchReduce(ctx, stream, op, dtype.Float32, bufIn, bufOut, n); err != nil {
			t.Fatalf("%s LaunchReduce: %v", op, err)
		}
		_ = stream.Close()
		got := make([]byte, 4)
		if err := rt.CopyD2H(ctx, got, bufOut); err != nil {
			t.Fatalf("%s CopyD2H: %v", op, err)
		}
		gotV := bytesToF32(got)[0]
		want := float32(sum)
		if op == "mean" {
			want = float32(sum / float64(n))
		}
		diff := float32(math.Abs(float64(gotV - want)))
		scale := float32(math.Max(math.Abs(float64(want)), 1.0))
		if diff/scale > 1e-3 {
			t.Fatalf("%s = %v, want %v", op, gotV, want)
		}
	}
}

func hardwareMatMul(t *testing.T) {
	rt := newHardwareRuntime(t)
	ctx := context.Background()
	dev := testDevice()
	const m, k, nn = 8, 12, 6
	a := make([]float32, m*k)
	b := make([]float32, k*nn)
	for i := range a {
		a[i] = float32(i%11)*0.5 - 1
	}
	for i := range b {
		b[i] = float32((i*7)%13)*0.25 - 1
	}
	bufA := allocBuffer(t, rt, ctx, int64(m*k)*4)
	bufB := allocBuffer(t, rt, ctx, int64(k*nn)*4)
	bufOut := allocBuffer(t, rt, ctx, int64(m*nn)*4)
	if err := rt.CopyH2D(ctx, bufA, f32ToBytes(a)); err != nil {
		t.Fatalf("CopyH2D a: %v", err)
	}
	if err := rt.CopyH2D(ctx, bufB, f32ToBytes(b)); err != nil {
		t.Fatalf("CopyH2D b: %v", err)
	}
	stream, err := rt.NewStream(ctx, dev)
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	if err := rt.LaunchMatMul(ctx, stream, dtype.Float32, bufA, bufB, bufOut, m, nn, k); err != nil {
		t.Fatalf("LaunchMatMul: %v", err)
	}
	_ = stream.Close()
	got := make([]byte, m*nn*4)
	if err := rt.CopyD2H(ctx, got, bufOut); err != nil {
		t.Fatalf("CopyD2H: %v", err)
	}
	gotV := bytesToF32(got)
	for i := 0; i < m; i++ {
		for j := 0; j < nn; j++ {
			var acc float64
			for p := 0; p < k; p++ {
				acc += float64(a[i*k+p]) * float64(b[p*nn+j])
			}
			want := float32(acc)
			diff := float32(math.Abs(float64(gotV[i*nn+j] - want)))
			scale := float32(math.Max(math.Abs(float64(want)), 1.0))
			if diff/scale > 1e-3 {
				t.Fatalf("matmul[%d][%d] = %v, want %v", i, j, gotV[i*nn+j], want)
			}
		}
	}
}
