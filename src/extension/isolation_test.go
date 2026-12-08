package extension

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

type fakeRunner struct {
	out []byte
	err error
	req ProcessRequest
}

func (f *fakeRunner) Run(_ context.Context, req ProcessRequest) ([]byte, error) {
	f.req = req
	return f.out, f.err
}

func TestDescribeProcess(t *testing.T) {
	d := validDescriptor("demo")
	b, err := json.Marshal(d)
	if err != nil {
		t.Fatal(err)
	}
	r := &fakeRunner{out: b}
	got, err := DescribeProcess(context.Background(), r)
	if err != nil {
		t.Fatalf("DescribeProcess: %v", err)
	}
	if got.Name != "demo" || r.req.Op != "describe" {
		t.Fatalf("got=%+v req=%+v", got, r.req)
	}

	r.out = []byte(`{"name":"Bad"}`)
	if _, err := DescribeProcess(context.Background(), r); err == nil {
		t.Fatal("expected error")
	}
	if _, err := DescribeProcess(context.Background(), nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil runner err=%v", err)
	}
}

func TestConformanceProcess(t *testing.T) {
	report := ConformanceReport{Extension: "demo", Passed: true, Checks: []ConformanceCheck{{Name: "descriptor", Passed: true}}}
	b, _ := json.Marshal(report)
	r := &fakeRunner{out: b}
	got, err := ConformanceProcess(context.Background(), r)
	if err != nil {
		t.Fatalf("ConformanceProcess: %v", err)
	}
	if !got.Passed || got.Extension != "demo" || r.req.Op != "conformance" {
		t.Fatalf("got=%+v req=%+v", got, r.req)
	}

	r.out = []byte(`{"extension":"demo","passed":true,"checks":[{"name":"x","passed":false}]}`)
	if _, err := ConformanceProcess(context.Background(), r); err == nil {
		t.Fatal("expected inconsistent report error")
	}
	r.out = []byte(`{"extension":"demo","passed":true,"checks":[]}`)
	if _, err := ConformanceProcess(context.Background(), r); err == nil {
		t.Fatal("expected empty checks error")
	}
}

func TestDecodeProcessJSONRejectsTrailingAndUnknown(t *testing.T) {
	var d Descriptor
	if err := decodeProcessJSON([]byte(`{"name":"demo"} {}`), &d); !errors.Is(err, ErrProcessIsolation) {
		t.Fatalf("err=%v", err)
	}
	if err := decodeProcessJSON([]byte(`{"name":"demo","extra":1}`), &d); !errors.Is(err, ErrProcessIsolation) {
		t.Fatalf("err=%v", err)
	}
}

func TestExecRunnerValidation(t *testing.T) {
	r := ExecRunner{}
	if err := r.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("err=%v", err)
	}
	r = ExecRunner{Path: "echo", Args: []string{"ok"}, MaxOutput: 1024, Timeout: time.Second}
	if err := r.Validate(); err != nil {
		t.Fatalf("validate: %v", err)
	}
	r.Args = make([]string, MaxProcessArgs+1)
	if err := r.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("err=%v", err)
	}
}

func TestExecRunnerRunHelperProcess(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	runner := ExecRunner{Path: exe, Args: []string{"-test.run=TestHelperProcessExtension", "--", "describe"}, Timeout: 5 * time.Second, MaxOutput: MaxProcessOutputBytes}
	runner.LookPath = func(string) (string, error) { return exe, nil }
	runner.CommandCtx = func(ctx context.Context, _ string, args ...string) *exec.Cmd {
		cmd := exec.CommandContext(ctx, exe, args...)
		cmd.Env = append(os.Environ(), "GO_WANT_HELPER_PROCESS_EXTENSION=1")
		return cmd
	}
	got, err := DescribeProcess(context.Background(), runner)
	if err != nil {
		t.Fatalf("DescribeProcess: %v", err)
	}
	if got.Name != "demo" {
		t.Fatalf("got=%+v", got)
	}
}

func TestExecRunnerRejectsBadOutput(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	runner := ExecRunner{Path: exe, Args: []string{"-test.run=TestHelperProcessExtension", "--", "bad"}, Timeout: 5 * time.Second, MaxOutput: 16}
	runner.LookPath = func(string) (string, error) { return exe, nil }
	runner.CommandCtx = func(ctx context.Context, _ string, args ...string) *exec.Cmd {
		cmd := exec.CommandContext(ctx, exe, args...)
		cmd.Env = append(os.Environ(), "GO_WANT_HELPER_PROCESS_EXTENSION=1")
		return cmd
	}
	_, err = DescribeProcess(context.Background(), runner)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestHelperProcessExtension(t *testing.T) {
	if os.Getenv("GO_WANT_HELPER_PROCESS_EXTENSION") != "1" {
		return
	}
	args := os.Args
	idx := -1
	for i, a := range args {
		if a == "--" {
			idx = i
			break
		}
	}
	if idx < 0 || idx+1 >= len(args) {
		os.Exit(2)
	}
	mode := args[idx+1]
	switch mode {
	case "describe":
		d := validDescriptor("demo")
		b, _ := json.Marshal(d)
		os.Stdout.Write(b)
		os.Exit(0)
	case "bad":
		os.Stdout.WriteString(strings.Repeat("x", 128))
		os.Exit(0)
	default:
		os.Exit(2)
	}
}
