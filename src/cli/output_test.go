package cli_test

import (
	"bytes"
	"errors"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/cli"
	"github.com/adhitiad/gotorch/src/errs"
)

type testData struct {
	Name  string `json:"name"`
	Count int    `json:"count"`
}

func TestWriteJSON(t *testing.T) {
	env, err := cli.NewEnvelope("version", testData{Name: "gotorch", Count: 2})
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := cli.Write(&out, cli.JSONFormat, env); err != nil {
		t.Fatalf("Write: %v", err)
	}
	want := "{\"schema_version\":1,\"command\":\"version\",\"status\":\"ok\",\"data\":{\"name\":\"gotorch\",\"count\":2}}\n"
	if out.String() != want {
		t.Fatalf("output = %q; want %q", out.String(), want)
	}
}

func TestWriteJSONErrorEnvelope(t *testing.T) {
	env, err := cli.NewErrorEnvelope("tokenize", cli.CodeInvalidArgument, "missing --text")
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := cli.Write(&out, cli.JSONFormat, env); err != nil {
		t.Fatal(err)
	}
	want := "{\"schema_version\":1,\"command\":\"tokenize\",\"status\":\"error\",\"error\":{\"code\":\"invalid_argument\",\"message\":\"missing --text\"}}\n"
	if out.String() != want {
		t.Fatalf("output = %q; want %q", out.String(), want)
	}
}

func TestWriteText(t *testing.T) {
	env, err := cli.NewEnvelope("version", testData{Name: "gotorch", Count: 2})
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := cli.Write(&out, cli.TextFormat, env); err != nil {
		t.Fatal(err)
	}
	got := out.String()
	for _, part := range []string{
		"schema_version: 1\n",
		"command: version\n",
		"status: ok\n",
		"data:\n{\n  \"name\": \"gotorch\",\n  \"count\": 2\n}\n",
	} {
		if !strings.Contains(got, part) {
			t.Fatalf("output %q does not contain %q", got, part)
		}
	}
}

func TestWriteRejectsBeforeWriting(t *testing.T) {
	env, err := cli.NewEnvelope("version", make(chan int))
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := cli.Write(&out, cli.TextFormat, env); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Write error = %v; want ErrInvalidArgument", err)
	}
	if out.Len() != 0 {
		t.Fatalf("partial output = %q; want none", out.String())
	}
	if err := cli.Write(nil, cli.JSONFormat, env); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil writer error = %v; want ErrInvalidArgument", err)
	}
}

func TestWriteRejectsInvalidFormat(t *testing.T) {
	env, err := cli.NewEnvelope("version", nil)
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := cli.Write(&out, cli.Format("yaml"), env); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Write error = %v; want ErrInvalidArgument", err)
	}
}

func ExampleWrite() {
	env, err := cli.NewEnvelope("version", testData{Name: "gotorch", Count: 0})
	if err != nil {
		panic(err)
	}
	if err := cli.Write(new(bytes.Buffer), cli.JSONFormat, env); err != nil {
		panic(err)
	}
}
