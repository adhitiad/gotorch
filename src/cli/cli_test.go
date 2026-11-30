package cli_test

import (
	"errors"
	"fmt"
	"testing"

	"github.com/adhitiad/gotorch/src/cli"
	"github.com/adhitiad/gotorch/src/errs"
)

func TestParseFormat(t *testing.T) {
	for name, want := range map[string]cli.Format{
		"text": cli.TextFormat,
		"JSON": cli.JSONFormat,
		"json": cli.JSONFormat,
	} {
		got, err := cli.ParseFormat(name)
		if err != nil || got != want {
			t.Fatalf("ParseFormat(%q) = %q, %v; want %q", name, got, err, want)
		}
	}
	if _, err := cli.ParseFormat("yaml"); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("ParseFormat(yaml) error = %v; want ErrInvalidArgument", err)
	}
}

func TestEnvelopeValidate(t *testing.T) {
	if _, err := cli.NewEnvelope("version", map[string]int{"a": 1}); err != nil {
		t.Fatalf("NewEnvelope: %v", err)
	}
	if _, err := cli.NewErrorEnvelope("tokenize", cli.CodeInvalidArgument, "missing --text"); err != nil {
		t.Fatalf("NewErrorEnvelope: %v", err)
	}

	cases := []struct {
		name string
		env  cli.Envelope
	}{
		{"bad version", cli.Envelope{SchemaVersion: 2, Command: "version", Status: cli.StatusOK}},
		{"bad command", cli.Envelope{SchemaVersion: cli.SchemaVersion, Command: "Bad_Name", Status: cli.StatusOK}},
		{"bad status", cli.Envelope{SchemaVersion: cli.SchemaVersion, Command: "version", Status: "pending"}},
		{"ok with error", cli.Envelope{SchemaVersion: cli.SchemaVersion, Command: "version", Status: cli.StatusOK, Error: &cli.Error{Code: cli.CodeExecution, Message: "x"}}},
		{"error without detail", cli.Envelope{SchemaVersion: cli.SchemaVersion, Command: "version", Status: cli.StatusError}},
		{"error with data", cli.Envelope{SchemaVersion: cli.SchemaVersion, Command: "version", Status: cli.StatusError, Data: 1, Error: &cli.Error{Code: cli.CodeExecution, Message: "x"}}},
		{"bad error code", cli.Envelope{SchemaVersion: cli.SchemaVersion, Command: "version", Status: cli.StatusError, Error: &cli.Error{Code: "oops", Message: "x"}}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if err := tc.env.Validate(); !errors.Is(err, errs.ErrInvalidArgument) && !errors.Is(err, errs.ErrUnsupportedSerializationVersion) {
				t.Fatalf("Validate error = %v; want a stable sentinel", err)
			}
		})
	}
}

func TestExitCode(t *testing.T) {
	ok, err := cli.NewEnvelope("version", nil)
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		code cli.ErrorCode
		want int
	}{
		{cli.CodeInvalidArgument, cli.ExitUsage},
		{cli.CodeUnknownCommand, cli.ExitUsage},
		{cli.CodeExecution, cli.ExitError},
	}
	if got := cli.ExitCode(ok); got != cli.ExitOK {
		t.Fatalf("ExitCode(ok) = %d; want %d", got, cli.ExitOK)
	}
	for _, tc := range cases {
		failed, err := cli.NewErrorEnvelope("version", tc.code, "failure")
		if err != nil {
			t.Fatal(err)
		}
		if got := cli.ExitCode(failed); got != tc.want {
			t.Fatalf("ExitCode(%s) = %d; want %d", tc.code, got, tc.want)
		}
	}
}

func ExampleNewEnvelope() {
	env, err := cli.NewEnvelope("version", struct {
		Version string `json:"version"`
	}{Version: "0.1.0-alpha.1"})
	if err != nil {
		panic(err)
	}
	fmt.Println(env.Command)
	// Output: version
}
