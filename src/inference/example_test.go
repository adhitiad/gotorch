package inference_test

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/inference"
)

// ExampleNewSession demonstrates submitting one request to a bounded worker
// pool and reading the result from its channel.
func ExampleNewSession() {
	ctx := context.Background()
	session, err := inference.NewSession(2, 4, func(ctx context.Context, input any) (any, error) {
		value, ok := input.(int)
		if !ok {
			return nil, fmt.Errorf("input is not an int")
		}
		return value * value, nil
	})
	if err != nil {
		panic(err)
	}
	if err := session.Start(ctx); err != nil {
		panic(err)
	}
	defer session.Close()

	results, err := session.Submit(ctx, 7)
	if err != nil {
		panic(err)
	}
	result := <-results
	if result.Err != nil {
		panic(result.Err)
	}
	fmt.Println(result.Data)
	// Output:
	// 49
}
