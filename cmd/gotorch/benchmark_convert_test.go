package main

import (
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/cli"
)

func TestRunBenchmarkCommand(t *testing.T) {
	code, stdout, stderr := execute("--format=json", "benchmark", "--op=add", "--dtype=float32", "--layout=contiguous", "--size=128", "--iters=2", "--warmup=1")
	if code != cli.ExitOK || stderr != "" {
		t.Fatalf("code=%d stderr=%q stdout=%s", code, stderr, stdout)
	}
	if !strings.Contains(stdout, `"ns_per_op"`) || !strings.Contains(stdout, `"backend"`) {
		t.Fatalf("stdout=%s", stdout)
	}

	code, stdout, stderr = execute("--format=json", "benchmark", "--op=matmul")
	if code != cli.ExitUsage || !strings.Contains(stdout, "unsupported benchmark op") {
		t.Fatalf("code=%d stderr=%q stdout=%s", code, stderr, stdout)
	}
}

func TestRunConvertCommandRequiresGGUF(t *testing.T) {
	code, stdout, stderr := execute("--format=json", "convert")
	if code != cli.ExitUsage || stderr != "" || !strings.Contains(stdout, "requires --gguf") {
		t.Fatalf("code=%d stderr=%q stdout=%s", code, stderr, stdout)
	}
}
