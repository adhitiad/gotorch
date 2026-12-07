package main

import (
	"fmt"
	"io"
	"sort"

	"github.com/adhitiad/gotorch/src/interop"
)

func runArch(out io.Writer) error {
	archs := interop.HuggingFaceArchitectures()
	sort.Slice(archs, func(i, j int) bool { return archs[i].ModelType < archs[j].ModelType })
	for _, a := range archs {
		fmt.Fprintf(out, "arch=%s status=%s gotorch=%s norm=%s ff=%s position=%s classes=%d dtypes=%d\n",
			a.ModelType, a.Status, a.GoTorchArch, a.Norm, a.FeedForward, a.Position, len(a.HFClasses), len(a.DTypes))
	}
	// Explicit lookup example.
	llama, ok := interop.LookupHuggingFaceArchitecture("llama")
	fmt.Fprintf(out, "lookup=llama found=%v status=%s\n", ok, llama.Status)
	_, ok = interop.LookupHuggingFaceArchitecture("unknown-arch")
	fmt.Fprintf(out, "lookup=unknown-arch found=%v\n", ok)
	return nil
}
