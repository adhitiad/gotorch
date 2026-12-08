// Command examples menjalankan contoh GoTorch yang dipublikasikan untuk tiga
// jalur bertahap: inference, training dan distributed. Setiap contoh memakai
// API nyata, deterministik, dan tidak memerlukan jaringan atau Python.
package main

import (
	"fmt"
	"io"
	"os"
)

const helpText = `GoTorch progressive examples

Usage:
  go run ./cmd/examples inference
  go run ./cmd/examples training
  go run ./cmd/examples mlp
  go run ./cmd/examples transformer
  go run ./cmd/examples distributed
  go run ./cmd/examples compiled
  go run ./cmd/examples interop
  go run ./cmd/examples arch
  go run ./cmd/examples bundle
  go run ./cmd/examples backend
  go run ./cmd/examples workflow
  go run ./cmd/examples rag
  go run ./cmd/examples help
`

func main() {
	if err := run(os.Args[1:], os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, "examples:", err)
		os.Exit(2)
	}
}

// run memetakan satu nama contoh ke implementasinya. Writer disuntikkan supaya
// keluaran dapat diverifikasi tanpa menjalankan proses terpisah.
func run(args []string, out io.Writer) error {
	if len(args) != 1 {
		return fmt.Errorf("expected exactly one example name")
	}
	switch args[0] {
	case "help", "-h", "--help":
		_, err := io.WriteString(out, helpText)
		return err
	case "inference":
		return runInference(out)
	case "training":
		return runTraining(out)
	case "mlp":
		return runMLPRecipe(out)
	case "transformer":
		return runTransformerRecipe(out)
	case "distributed":
		return runDistributed(out)
	case "compiled":
		return runCompiled(out)
	case "interop":
		return runInterop(out)
	case "arch":
		return runArch(out)
	case "bundle":
		return runBundleWorkflow(out)
	case "backend":
		return runBackend(out)
	case "workflow":
		return runWorkflow(out)
	case "rag":
		return runRAG(out)
	default:
		return fmt.Errorf("unknown example %q", args[0])
	}
}
