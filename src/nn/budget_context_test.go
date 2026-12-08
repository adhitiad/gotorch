package nn

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/tensor"
)

func budgetedReLUContext(t *testing.T, limit int64) (*Context, *autograd.Tape, *memory.Budget) {
	t.Helper()
	tape, err := NewTape()
	if err != nil {
		t.Fatal(err)
	}
	budget, err := memory.NewBudget(memory.BudgetConfig{Limits: memory.BudgetLimits{ActivationsBytes: limit}})
	if err != nil {
		t.Fatal(err)
	}
	ctx, err := NewContextWithBudget(tape, budget)
	if err != nil {
		t.Fatal(err)
	}
	return ctx, tape, budget
}

func TestContextBudgetForwardReserveAndRelease(t *testing.T) {
	ctx, tape, budget := budgetedReLUContext(t, 1<<20)
	inputTensor, err := tensor.NewTensor(dtype.Float32, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	if err := tensor.Write(inputTensor, []float32{1, -2, 3, -4, 5, -6}); err != nil {
		t.Fatal(err)
	}
	input, err := tape.NewVariable(inputTensor, false)
	_ = inputTensor.Close()
	if err != nil {
		t.Fatal(err)
	}
	relu, err := NewReLU("relu")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := relu.Forward(ctx, input); err != nil {
		t.Fatal(err)
	}
	// Output [2,3] float32 = 24 byte tercatat di kategori activations.
	if got := budget.Stats().Usage.ActivationsBytes; got != 24 {
		t.Fatalf("usage=%d want 24", got)
	}
	if err := tape.Close(); err != nil {
		t.Fatal(err)
	}
	if got := budget.Stats().Usage.ActivationsBytes; got != 0 {
		t.Fatalf("sesudah tape.Close usage=%d want 0", got)
	}
}

func TestContextBudgetRejectsQueuePolicy(t *testing.T) {
	tape, err := NewTape()
	if err != nil {
		t.Fatal(err)
	}
	budget, err := memory.NewBudget(memory.BudgetConfig{Policy: memory.PressureQueue})
	if err != nil {
		t.Fatal(err)
	}
	ctx, err := NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
	if err := ctx.SetBudget(budget); err == nil {
		t.Fatal("SetBudget dengan policy queue harus ditolak")
	}
	if ctx.Budget() != nil || ctx.Allocator() != nil {
		t.Fatalf("state context berubah setelah tolak: budget=%v allocator=%v", ctx.Budget(), ctx.Allocator())
	}
}

func TestContextBudgetForwardExhausted(t *testing.T) {
	ctx, tape, budget := budgetedReLUContext(t, 8)
	inputTensor, err := tensor.NewTensor(dtype.Float32, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	if err := tensor.Write(inputTensor, []float32{1, -2, 3, -4, 5, -6}); err != nil {
		t.Fatal(err)
	}
	input, err := tape.NewVariable(inputTensor, false)
	_ = inputTensor.Close()
	if err != nil {
		t.Fatal(err)
	}
	relu, err := NewReLU("relu")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := relu.Forward(ctx, input); !errors.Is(err, memory.ErrMemoryLimit) {
		t.Fatalf("err=%v want ErrMemoryLimit", err)
	}
	if got := budget.Stats().Usage.ActivationsBytes; got != 0 {
		t.Fatalf("usage sesudah gagal=%d want 0 (tidak ada status parsial)", got)
	}
	_ = tape.Close()
}

func TestContextBudgetBackward(t *testing.T) {
	setup := func(limit int64) (*Context, *autograd.Tape, *memory.Budget, *autograd.Variable) {
		ctx, tape, budget := budgetedReLUContext(t, limit)
		inputTensor, err := tensor.NewTensor(dtype.Float32, 2, 3)
		if err != nil {
			t.Fatal(err)
		}
		if err := tensor.Write(inputTensor, []float32{1, -2, 3, -4, 5, -6}); err != nil {
			t.Fatal(err)
		}
		input, err := tape.NewVariable(inputTensor, true)
		_ = inputTensor.Close()
		if err != nil {
			t.Fatal(err)
		}
		relu, err := NewReLU("relu")
		if err != nil {
			t.Fatal(err)
		}
		out, err := relu.Forward(ctx, input)
		if err != nil {
			t.Fatal(err)
		}
		sum, err := tape.Sum(out)
		if err != nil {
			t.Fatal(err)
		}
		return ctx, tape, budget, sum
	}

	// Budget = puncak forward (output transien 24B + snapshot tape 24B):
	// steady-state forward 24B terpakai, grad backward tidak muat.
	ctx, tape, _, sum := setup(48)
	if err := tape.Backward(ctx.BackwardContext(context.Background()), sum); !errors.Is(err, memory.ErrMemoryLimit) {
		t.Fatalf("backward err=%v want ErrMemoryLimit", err)
	}
	_ = tape.Close()

	// Budget cukup: backward sukses, lalu tape.Close melepas semuanya.
	// (Puncak backward mencakup gradien ter-stage untuk dua variabel.)
	ctx, tape, budget, sum := setup(256)
	if err := tape.Backward(ctx.BackwardContext(context.Background()), sum); err != nil {
		t.Fatal(err)
	}
	if got := budget.Stats().Usage.ActivationsBytes; got == 0 {
		t.Fatal("usage harus > 0 selama tape hidup")
	}
	if err := tape.Close(); err != nil {
		t.Fatal(err)
	}
	if got := budget.Stats().Usage.ActivationsBytes; got != 0 {
		t.Fatalf("sesudah close usage=%d want 0", got)
	}
}
