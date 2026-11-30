package main

import (
	"encoding/json"
	"strings"
	"testing"
)

type profilePlanResult struct {
	Steps      []profileStep `json:"steps"`
	TotalBytes int64         `json:"total_bytes"`
	MaxWorkers int           `json:"max_workers"`
}

type profileStep struct {
	Op    string `json:"op"`
	Bytes int64  `json:"bytes"`
}

func TestRunProfileJSON(t *testing.T) {
	code, out, _ := execute("--format=json", "profile", "--ops=add,mul", "--shape=2,3", "--workers=2")
	if code != 0 {
		t.Fatalf("exit code = %d, stdout = %s", code, out)
	}
	env := decodeEnvelope(t, out)
	if env.Command != "profile" || env.Status != "ok" {
		t.Fatalf("envelope = %+v", env)
	}
	var result profilePlanResult
	if err := json.Unmarshal(env.Data, &result); err != nil {
		t.Fatalf("decode data: %v", err)
	}
	if len(result.Steps) != 3 {
		t.Fatalf("len(steps) = %d, want 3", len(result.Steps))
	}
	if result.Steps[0].Op != "add" || result.Steps[1].Op != "mul" {
		t.Fatalf("ops = %+v", result.Steps)
	}
	if result.TotalBytes != 72 {
		t.Fatalf("total_bytes = %d, want 72", result.TotalBytes)
	}
	if result.MaxWorkers != 2 {
		t.Fatalf("max_workers = %d, want 2", result.MaxWorkers)
	}
}

func TestRunProfileText(t *testing.T) {
	code, out, errOut := execute("profile", "--ops=relu", "--shape=4")
	if code != 0 {
		t.Fatalf("exit code = %d, stdout = %s, stderr = %s", code, out, errOut)
	}
	if !strings.Contains(out, "command: profile") {
		t.Fatalf("stdout missing command line: %s", out)
	}
	if !strings.Contains(out, "\"op\": \"relu\"") {
		t.Fatalf("stdout missing relu step: %s", out)
	}
}

func TestRunProfileArgumentErrors(t *testing.T) {
	cases := []struct {
		name string
		args []string
	}{
		{"bad op", []string{"--format=json", "profile", "--ops=bogus"}},
		{"zero dim", []string{"--format=json", "profile", "--shape=0,3"}},
		{"too many dims", []string{"--format=json", "profile", "--shape=2,2,2,2,2"}},
		{"bad dtype", []string{"--format=json", "profile", "--dtype=int8"}},
		{"zero workers", []string{"--format=json", "profile", "--workers=0"}},
		{"positional", []string{"--format=json", "profile", "extra"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			code, out, _ := execute(tc.args...)
			if code != 2 {
				t.Fatalf("exit code = %d, stdout = %s", code, out)
			}
			env := decodeEnvelope(t, out)
			if env.Status != "error" || env.Error == nil || env.Error.Code != "invalid_argument" {
				t.Fatalf("envelope = %+v", env)
			}
		})
	}
}

func TestHelpIncludesProfile(t *testing.T) {
	code, out, _ := execute("--format=json", "help")
	if code != 0 {
		t.Fatalf("exit code = %d, stdout = %s", code, out)
	}
	if !strings.Contains(out, "\"name\":\"profile\"") {
		t.Fatalf("help output missing profile group: %s", out)
	}
}
