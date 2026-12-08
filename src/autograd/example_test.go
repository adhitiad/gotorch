package autograd_test

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/tensor"
)

// ExampleTape demonstrates reverse-mode differentiation of x*x + x, whose
// derivative is 2*x + 1.
func ExampleTape() {
	input, err := tensor.From([]float64{1, 2, 3}, 3)
	if err != nil {
		panic(err)
	}
	defer input.Close()

	tape := autograd.NewTape()
	defer tape.Close()

	x, err := tape.NewVariable(input, true)
	if err != nil {
		panic(err)
	}
	squared, err := tape.Mul(x, x)
	if err != nil {
		panic(err)
	}
	shifted, err := tape.Add(squared, x)
	if err != nil {
		panic(err)
	}
	loss, err := tape.Sum(shifted)
	if err != nil {
		panic(err)
	}
	if err := tape.Backward(context.Background(), loss); err != nil {
		panic(err)
	}

	gradient, err := x.Grad()
	if err != nil {
		panic(err)
	}
	defer gradient.Close()

	values, err := tensor.Read[float64](gradient)
	if err != nil {
		panic(err)
	}
	fmt.Println(values)
	// Output:
	// [3 5 7]
}
