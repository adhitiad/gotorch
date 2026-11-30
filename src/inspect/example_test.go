package inspect_test

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/inspect"
)

func ExampleEnvironment() {
	info := inspect.Environment()
	fmt.Println(info.GoVersion != "", info.Compatibility.Version > 0)
	// Output: true true
}
