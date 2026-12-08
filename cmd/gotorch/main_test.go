package main

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/cli"
)

type envelopeResult struct {
	SchemaVersion int             `json:"schema_version"`
	Command       string          `json:"command"`
	Status        string          `json:"status"`
	Data          json.RawMessage `json:"data"`
	Error         *struct {
		Code    string `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
}

func execute(args ...string) (int, string, string) {
	var stdout, stderr bytes.Buffer
	code := run(args, &stdout, &stderr)
	return code, stdout.String(), stderr.String()
}

func decodeEnvelope(t *testing.T, raw string) envelopeResult {
	t.Helper()
	var result envelopeResult
	if err := json.Unmarshal([]byte(raw), &result); err != nil {
		t.Fatalf("decode %q: %v", raw, err)
	}
	if result.SchemaVersion != cli.SchemaVersion {
		t.Fatalf("schema_version = %d; want %d", result.SchemaVersion, cli.SchemaVersion)
	}
	return result
}

func TestRunVersionJSON(t *testing.T) {
	code, stdout, stderr := execute("--format=json", "version")
	if code != cli.ExitOK || stderr != "" {
		t.Fatalf("run = %d, stderr %q", code, stderr)
	}
	result := decodeEnvelope(t, stdout)
	if result.Command != "version" || result.Status != "ok" || result.Error != nil {
		t.Fatalf("envelope = %+v", result)
	}
	var data struct {
		Version string `json:"version"`
		Module  string `json:"module"`
	}
	if err := json.Unmarshal(result.Data, &data); err != nil {
		t.Fatal(err)
	}
	if data.Version == "" || data.Module != "github.com/adhitiad/gotorch" {
		t.Fatalf("version data = %+v", data)
	}
}

func TestRunTokenizeJSON(t *testing.T) {
	code, stdout, stderr := execute("--format", "json", "tokenize", "--tokenizer=byte", "--text=halo dunia")
	if code != cli.ExitOK || stderr != "" {
		t.Fatalf("run = %d, stderr %q", code, stderr)
	}
	result := decodeEnvelope(t, stdout)
	if result.Command != "tokenize" || result.Status != "ok" {
		t.Fatalf("envelope = %+v", result)
	}
	var data struct {
		Tokenizer  string  `json:"tokenizer"`
		TokenCount int     `json:"token_count"`
		RoundTrip  bool    `json:"round_trip"`
		IDs        []int64 `json:"ids"`
	}
	if err := json.Unmarshal(result.Data, &data); err != nil {
		t.Fatal(err)
	}
	if data.Tokenizer != "byte" || data.TokenCount == 0 || !data.RoundTrip || len(data.IDs) == 0 {
		t.Fatalf("tokenize data = %+v", data)
	}
}

func TestRunUnknownCommandJSON(t *testing.T) {
	code, stdout, stderr := execute("--format=json", "missing")
	if code != cli.ExitUsage || stderr != "" {
		t.Fatalf("run = %d, stderr %q", code, stderr)
	}
	result := decodeEnvelope(t, stdout)
	if result.Command != "missing" || result.Status != "error" || result.Error == nil || result.Error.Code != string(cli.CodeUnknownCommand) {
		t.Fatalf("envelope = %+v", result)
	}
	if len(result.Data) != 0 {
		t.Fatalf("error envelope carries data: %s", result.Data)
	}
}

func TestRunArgumentErrors(t *testing.T) {
	code, stdout, stderr := execute("tokenize", "--tokenizer=byte")
	if code != cli.ExitUsage || stdout != "" || !strings.Contains(stderr, "--text") {
		t.Fatalf("run = %d, stdout %q, stderr %q", code, stdout, stderr)
	}

	code, _, stderr = execute("tokenize", "--text=x", "--vocab=0")
	if code != cli.ExitUsage || !strings.Contains(stderr, "--vocab") {
		t.Fatalf("run = %d, stderr %q", code, stderr)
	}

	code, stdout, _ = execute("--format=json", "tokenize", "--text=x", "--tokenizer=unknown")
	if code != cli.ExitUsage {
		t.Fatalf("run = %d", code)
	}
	result := decodeEnvelope(t, stdout)
	if result.Error == nil || result.Error.Code != string(cli.CodeInvalidArgument) {
		t.Fatalf("envelope = %+v", result)
	}
}

func TestRunGlobalFlags(t *testing.T) {
	code, stdout, stderr := execute("--format=yaml", "version")
	if code != cli.ExitUsage || stdout != "" || !strings.Contains(stderr, "unknown output format") {
		t.Fatalf("run = %d, stdout %q, stderr %q", code, stdout, stderr)
	}
	code, stdout, stderr = execute("--unknown", "version")
	if code != cli.ExitUsage || stdout != "" || !strings.Contains(stderr, "unknown global flag") {
		t.Fatalf("run = %d, stdout %q, stderr %q", code, stdout, stderr)
	}
	code, stdout, stderr = execute("--format")
	if code != cli.ExitUsage || stdout != "" || !strings.Contains(stderr, "--format requires a value") {
		t.Fatalf("run = %d, stdout %q, stderr %q", code, stdout, stderr)
	}
}

func TestRunHelp(t *testing.T) {
	code, stdout, stderr := execute("--help")
	if code != cli.ExitOK || stderr != "" || !strings.Contains(stdout, "[core]") || !strings.Contains(stdout, "[data]") {
		t.Fatalf("run = %d, stdout %q, stderr %q", code, stdout, stderr)
	}

	code, stdout, stderr = execute("--format=json", "help")
	if code != cli.ExitOK || stderr != "" {
		t.Fatalf("run = %d, stderr %q", code, stderr)
	}
	result := decodeEnvelope(t, stdout)
	if result.Command != "help" || result.Status != "ok" {
		t.Fatalf("envelope = %+v", result)
	}
	var data struct {
		Groups []struct {
			Name     string `json:"name"`
			Commands []struct {
				Name string `json:"name"`
			} `json:"commands"`
		} `json:"groups"`
	}
	if err := json.Unmarshal(result.Data, &data); err != nil {
		t.Fatal(err)
	}
	if len(data.Groups) != 5 {
		t.Fatalf("help groups = %+v", data.Groups)
	}
	wantGroups := []string{"core", "data", "inspect", "profile", "registry"}
	for i, want := range wantGroups {
		if data.Groups[i].Name != want {
			t.Fatalf("help group %d = %q; want %q", i, data.Groups[i].Name, want)
		}
	}
	if len(data.Groups[0].Commands) != 3 || len(data.Groups[1].Commands) != 1 ||
		len(data.Groups[2].Commands) != 5 || len(data.Groups[3].Commands) != 2 ||
		len(data.Groups[4].Commands) != 1 {
		t.Fatalf("help data = %+v", data)
	}
}

func TestRunDefaultFormatIsText(t *testing.T) {
	code, stdout, stderr := execute("version")
	if code != cli.ExitOK || stderr != "" || !strings.Contains(stdout, "status: ok") {
		t.Fatalf("run = %d, stdout %q, stderr %q", code, stdout, stderr)
	}
}
