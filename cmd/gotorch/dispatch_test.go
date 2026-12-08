package main

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/cli"
)

type dispatchEnvelopeData struct {
	Preference string `json:"preference"`
	Backends   []struct {
		Name string `json:"name"`
		Kind string `json:"kind"`
	} `json:"backends"`
	Probes []struct {
		Operation    string `json:"operation"`
		DType        string `json:"dtype"`
		Layout       string `json:"layout"`
		Selected     string `json:"selected"`
		SelectedKind string `json:"selected_kind"`
		Fallback     bool   `json:"fallback"`
		Backends     []struct {
			Kind     string `json:"kind"`
			Coverage string `json:"coverage"`
			Eligible bool   `json:"eligible"`
			Selected bool   `json:"selected"`
		} `json:"backends"`
		Problems []struct {
			Code string `json:"code"`
		} `json:"problems"`
	} `json:"probes"`
	Problems []struct {
		Code string `json:"code"`
	} `json:"problems"`
}

func decodeDispatchEnvelope(t *testing.T, raw string) dispatchEnvelopeData {
	t.Helper()
	result := decodeEnvelope(t, raw)
	if result.Command != "dispatch" || result.Status != "ok" || result.Error != nil {
		t.Fatalf("envelope = %+v", result)
	}
	var data dispatchEnvelopeData
	if err := json.Unmarshal(result.Data, &data); err != nil {
		t.Fatal(err)
	}
	return data
}

func TestRunDispatchJSON(t *testing.T) {
	code, stdout, stderr := execute("--format=json", "dispatch", "--op=add,mul,add", "--dtype=float32", "--layout=contiguous")
	if code != cli.ExitOK || stderr != "" {
		t.Fatalf("run = %d, stderr %q", code, stderr)
	}
	data := decodeDispatchEnvelope(t, stdout)
	if len(data.Probes) != 2 {
		t.Fatalf("probes = %+v, want duplicate operation removed", data.Probes)
	}
	if data.Probes[0].Operation != "add" || data.Probes[1].Operation != "mul" {
		t.Fatalf("probes = %+v", data.Probes)
	}
	for _, probe := range data.Probes {
		if probe.Selected == "" || probe.SelectedKind == "" {
			t.Fatalf("probe = %+v, want selected backend", probe)
		}
		if len(probe.Problems) != 0 {
			t.Fatalf("probe problems = %+v", probe.Problems)
		}
	}
	if len(data.Backends) == 0 {
		t.Fatalf("backends = %+v, want registered backend snapshot", data.Backends)
	}
}

func TestRunDispatchStructuredUnsupportedProblem(t *testing.T) {
	code, stdout, stderr := execute("--format=json", "dispatch", "--op=not-a-real-op")
	if code != cli.ExitOK || stderr != "" {
		t.Fatalf("run = %d, stderr %q", code, stderr)
	}
	data := decodeDispatchEnvelope(t, stdout)
	if len(data.Probes) != 1 || len(data.Problems) != 1 {
		t.Fatalf("data = %+v", data)
	}
	if data.Probes[0].Problems[0].Code != "unsupported_operation" || data.Problems[0].Code != "unsupported_operation" {
		t.Fatalf("problems = %+v / %+v", data.Probes[0].Problems, data.Problems)
	}
}

func TestRunDispatchPreferenceAndText(t *testing.T) {
	code, stdout, stderr := execute("dispatch", "--op=add", "--preference=reference")
	if code != cli.ExitOK || stderr != "" {
		t.Fatalf("run = %d, stderr %q", code, stderr)
	}
	if !strings.Contains(stdout, "status: ok") || !strings.Contains(stdout, "probes") {
		t.Fatalf("text output = %q", stdout)
	}
}

func TestRunDispatchArgumentErrors(t *testing.T) {
	cases := []struct {
		name string
		args []string
		want string
	}{
		{"missing op", []string{"dispatch"}, "--op is required"},
		{"empty op entry", []string{"dispatch", "--op=add,,mul"}, "empty operation name"},
		{"unknown dtype", []string{"dispatch", "--op=add", "--dtype=int9"}, "unknown dtype"},
		{"unknown layout", []string{"dispatch", "--op=add", "--layout=padded"}, "unknown layout"},
		{"unknown preference", []string{"dispatch", "--op=add", "--preference=gpu"}, "unknown backend preference"},
		{"positional", []string{"dispatch", "--op=add", "extra"}, "no positional arguments"},
	}
	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			code, stdout, stderr := execute(testCase.args...)
			if code != cli.ExitUsage {
				t.Fatalf("run = %d, want %d", code, cli.ExitUsage)
			}
			if stdout != "" || !strings.Contains(stderr, testCase.want) {
				t.Fatalf("stdout %q, stderr %q; want %q", stdout, stderr, testCase.want)
			}
		})
	}
}
