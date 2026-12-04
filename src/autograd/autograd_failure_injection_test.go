package autograd

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestBackwardFailureInjectionCustomOp(t *testing.T) {
	ctx := context.Background()

	t.Run("wrong_gradient_count", func(t *testing.T) {
		tape := NewTape()
		defer tape.Close()
		if err := tape.RegisterOperation(Operation{
			Name: "bad_count",
			Backward: func(_ context.Context, _ *tensor.Tensor, _ []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
				return []*tensor.Tensor{}, nil
			},
		}); err != nil {
			t.Fatal(err)
		}
		in, _ := tensor.From([]float32{1, 2}, 2)
		defer in.Close()
		x, err := tape.NewVariable(in, true)
		if err != nil {
			t.Fatal(err)
		}
		out, _ := tensor.From([]float32{3}, 1)
		defer out.Close()
		y, err := tape.Apply("bad_count", []*Variable{x}, out)
		if err != nil {
			t.Fatal(err)
		}
		if err := tape.Backward(ctx, y); err == nil {
			t.Fatal("expected error for wrong gradient count")
		}
		if _, err := x.Grad(); !errors.Is(err, errs.ErrNoGradient) {
			t.Fatalf("gradient committed after wrong count: %v", err)
		}
	})

	t.Run("wrong_gradient_dtype", func(t *testing.T) {
		tape := NewTape()
		defer tape.Close()
		if err := tape.RegisterOperation(Operation{
			Name: "bad_dtype",
			Backward: func(_ context.Context, _ *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
				meta, err := inputs[0].Metadata()
				if err != nil {
					return nil, err
				}
				shape := meta.Shape().Dims()
				g, err := tensor.NewTensor(dtype.Float64, shape...)
				return []*tensor.Tensor{g}, err
			},
		}); err != nil {
			t.Fatal(err)
		}
		in, _ := tensor.From([]float32{1, 2}, 2)
		defer in.Close()
		x, err := tape.NewVariable(in, true)
		if err != nil {
			t.Fatal(err)
		}
		out, _ := tensor.From([]float32{1, 2}, 2)
		defer out.Close()
		y, err := tape.Apply("bad_dtype", []*Variable{x}, out)
		if err != nil {
			t.Fatal(err)
		}
		if err := tape.Backward(ctx, y); err == nil {
			t.Fatal("expected error for wrong gradient dtype")
		}
		if _, err := x.Grad(); !errors.Is(err, errs.ErrNoGradient) {
			t.Fatalf("gradient committed after wrong dtype: %v", err)
		}
	})

	t.Run("error_does_not_commit_partial_gradients", func(t *testing.T) {
		tape := NewTape()
		defer tape.Close()
		if err := tape.RegisterOperation(Operation{
			Name: "fail_second",
			Backward: func(_ context.Context, upstream *tensor.Tensor, _ []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
				g, err := upstream.Copy()
				if err != nil {
					return nil, err
				}
				return []*tensor.Tensor{g, nil}, errors.New("injected")
			},
		}); err != nil {
			t.Fatal(err)
		}
		in, _ := tensor.From([]float32{1, 2}, 2)
		defer in.Close()
		a, err := tape.NewVariable(in, true)
		if err != nil {
			t.Fatal(err)
		}
		b, err := tape.NewVariable(in, true)
		if err != nil {
			t.Fatal(err)
		}
		out, _ := tensor.From([]float32{1, 2}, 2)
		defer out.Close()
		y, err := tape.Apply("fail_second", []*Variable{a, b}, out)
		if err != nil {
			t.Fatal(err)
		}
		if err := tape.Backward(ctx, y); err == nil {
			t.Fatal("expected injected backward error")
		}
		if _, err := a.Grad(); !errors.Is(err, errs.ErrNoGradient) {
			t.Fatalf("a gradient committed: %v", err)
		}
		if _, err := b.Grad(); !errors.Is(err, errs.ErrNoGradient) {
			t.Fatalf("b gradient committed: %v", err)
		}
	})

	t.Run("nil_gradient_for_differentiable_input", func(t *testing.T) {
		tape := NewTape()
		defer tape.Close()
		if err := tape.RegisterOperation(Operation{
			Name: "nil_grad",
			Backward: func(_ context.Context, _ *tensor.Tensor, _ []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
				return []*tensor.Tensor{nil}, nil
			},
		}); err != nil {
			t.Fatal(err)
		}
		in, _ := tensor.From([]float32{1, 2}, 2)
		defer in.Close()
		x, err := tape.NewVariable(in, true)
		if err != nil {
			t.Fatal(err)
		}
		out, _ := tensor.From([]float32{1, 2}, 2)
		defer out.Close()
		y, err := tape.Apply("nil_grad", []*Variable{x}, out)
		if err != nil {
			t.Fatal(err)
		}
		err = tape.Backward(ctx, y)
		if err == nil {
			// Jika engine menerima nil sebagai "tidak dapat didiferensiasikan", gradien harus tidak ada.
			if _, gerr := x.Grad(); gerr != nil && !errors.Is(gerr, errs.ErrNoGradient) {
				t.Fatalf("unexpected grad state: %v", gerr)
			}
			return
		}
		if _, gerr := x.Grad(); !errors.Is(gerr, errs.ErrNoGradient) {
			t.Fatalf("gradient committed after nil grad error: %v", gerr)
		}
	})
}
