//go:build gotorch_gpu

package gpu_test

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/gpu"
	"github.com/adhitiad/gotorch/src/shape"
)

func TestGPUKernelRejectsUnsupportedDType(t *testing.T) {
	transferer, err := gpu.NewTransferer(context.Background(), testConfigKernels())
	if err != nil {
		t.Fatal(err)
	}

	kernels := gpu.NewKernelSet()
	inA := floatTensor(t, []float64{1, 2}, 2)
	defer inA.Close()
	inB := floatTensor(t, []float64{3, 4}, 2)
	defer inB.Close()
	out := floatTensor(t, []float64{0, 0}, 2)
	defer out.Close()

	// Transfer to device
	bufA, _, err := transferer.ToDevice(context.Background(), inA)
	if err != nil {
		t.Fatal(err)
	}
	defer bufA.Close()
	bufB, _, err := transferer.ToDevice(context.Background(), inB)
	if err != nil {
		t.Fatal(err)
	}
	defer bufB.Close()
	bufOut, _, err := transferer.ToDevice(context.Background(), out)
	if err != nil {
		t.Fatal(err)
	}
	defer bufOut.Close()

	// Int32 should be rejected
	shape2, err := shape.New(2)
	if err != nil {
		t.Fatal(err)
	}
	err = kernels.Elementwise(context.Background(), compute.OpAdd, dtype.Int32, bufA, shape2, bufB, shape2, bufOut, shape2)
	if !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("expected ErrUnsupportedDType, got %v", err)
	}
}

func TestGPUKernelRejectsInvalidShapes(t *testing.T) {
	transferer, err := gpu.NewTransferer(context.Background(), testConfigKernels())
	if err != nil {
		t.Fatal(err)
	}

	kernels := gpu.NewKernelSet()
	inA := floatTensor(t, []float64{1, 2, 3}, 3)
	defer inA.Close()
	inB := floatTensor(t, []float64{4, 5}, 2) // wrong shape
	defer inB.Close()
	out := floatTensor(t, []float64{0, 0, 0}, 3)
	defer out.Close()

	bufA, _, err := transferer.ToDevice(context.Background(), inA)
	if err != nil {
		t.Fatal(err)
	}
	defer bufA.Close()
	bufB, _, err := transferer.ToDevice(context.Background(), inB)
	if err != nil {
		t.Fatal(err)
	}
	defer bufB.Close()
	bufOut, _, err := transferer.ToDevice(context.Background(), out)
	if err != nil {
		t.Fatal(err)
	}
	defer bufOut.Close()

	// Shape mismatch should be rejected
	shape3, err := shape.New(3)
	if err != nil {
		t.Fatal(err)
	}
	shape2b, err := shape.New(2)
	if err != nil {
		t.Fatal(err)
	}
	err = kernels.Elementwise(context.Background(), compute.OpAdd, dtype.Float64, bufA, shape3, bufB, shape2b, bufOut, shape3)
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument, got %v", err)
	}

	// Reduction output must be scalar
	outNonScalar := floatTensor(t, []float64{0, 0}, 2)
	defer outNonScalar.Close()
	bufOutNS, _, err := transferer.ToDevice(context.Background(), outNonScalar)
	if err != nil {
		t.Fatal(err)
	}
	defer bufOutNS.Close()
	shape3b, err := shape.New(3)
	if err != nil {
		t.Fatal(err)
	}
	shape2c, err := shape.New(2)
	if err != nil {
		t.Fatal(err)
	}
	err = kernels.Reduce(context.Background(), compute.OpSum, dtype.Float64, bufA, shape3b, bufOutNS, shape2c)
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument for non-scalar reduction output, got %v", err)
	}

	// MatMul rank check
	shape3c, err := shape.New(3)
	if err != nil {
		t.Fatal(err)
	}
	shape2d, err := shape.New(2)
	if err != nil {
		t.Fatal(err)
	}
	err = kernels.MatMul(context.Background(), dtype.Float64, bufA, shape3c, bufB, shape2d, bufOutNS, shape2d)
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument for rank mismatch, got %v", err)
	}
}

func TestGPUKernelHandlesContextCancellation(t *testing.T) {
	transferer, err := gpu.NewTransferer(context.Background(), testConfigKernels())
	if err != nil {
		t.Fatal(err)
	}

	kernels := gpu.NewKernelSet()
	inA := floatTensor(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	defer inA.Close()
	inB := floatTensor(t, []float64{10, 20, 30, 40, 50, 60}, 2, 3)
	defer inB.Close()
	out := floatTensor(t, make([]float64, 6), 2, 3)
	defer out.Close()

	bufA, _, err := transferer.ToDevice(context.Background(), inA)
	if err != nil {
		t.Fatal(err)
	}
	defer bufA.Close()
	bufB, _, err := transferer.ToDevice(context.Background(), inB)
	if err != nil {
		t.Fatal(err)
	}
	defer bufB.Close()
	bufOut, _, err := transferer.ToDevice(context.Background(), out)
	if err != nil {
		t.Fatal(err)
	}
	defer bufOut.Close()

	ctx, cancel := context.WithCancel(context.Background())
	cancel() // cancel immediately
	shape23, err := shape.New(2, 3)
	if err != nil {
		t.Fatal(err)
	}
	err = kernels.Elementwise(ctx, compute.OpAdd, dtype.Float64, bufA, shape23, bufB, shape23, bufOut, shape23)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
}
