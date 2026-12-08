package compiler_test

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
)

// ExampleLowerGraph demonstrates building a typed graph and lowering it to an
// executable plan with a bounded worker count.
func ExampleLowerGraph() {
	graph := compiler.NewGraph("contoh")
	left, err := graph.AddValue(dtype.Float32, []int64{2, 2})
	if err != nil {
		panic(err)
	}
	right, err := graph.AddValue(dtype.Float32, []int64{2, 2})
	if err != nil {
		panic(err)
	}
	add, err := graph.AddNode(compiler.OpAdd, left, right)
	if err != nil {
		panic(err)
	}
	if _, err := graph.AddNode(compiler.OpOutput, add.Outputs[0]); err != nil {
		panic(err)
	}

	plan, err := compiler.LowerGraph(graph, nil, 2)
	if err != nil {
		panic(err)
	}
	fmt.Println(plan.Len(), plan.MaxWorkers())
	// Output:
	// 2 2
}

// ExampleDefaultSessionConfig shows the explicit default configuration
// constructor.
func ExampleDefaultSessionConfig() {
	config := compiler.DefaultSessionConfig()
	fmt.Println(config.Name, config.MaxWorkers)
	// Output:
	// compiler 1
}
