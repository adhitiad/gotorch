package tensor_test

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/tensor"
)

// ExampleFrom demonstrates typed construction, element access, and metadata
// inspection for a contiguous tensor.
func ExampleFrom() {
	t, err := tensor.From([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		panic(err)
	}
	defer t.Close()

	values, err := tensor.Read[float32](t)
	if err != nil {
		panic(err)
	}
	value, err := tensor.At[float32](t, 1, 0)
	if err != nil {
		panic(err)
	}
	metadata, err := t.Metadata()
	if err != nil {
		panic(err)
	}

	fmt.Println(values, value)
	fmt.Println(metadata.Shape().Dims(), metadata.IsContiguous())
	// Output:
	// [1 2 3 4] 3
	// [2 2] true
}
