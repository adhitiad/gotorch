package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/cli"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/extension"
	"github.com/adhitiad/gotorch/src/interop"
)

const cliHelperEnv = "GOTORCH_CLI_INTEGRATION_HELPER"

func TestMain(m *testing.M) {
	if os.Getenv(cliHelperEnv) == "1" {
		main()
		return
	}
	os.Exit(m.Run())
}

type cliProcessResult struct {
	code   int
	stdout string
	stderr string
}

func runCLIProcess(t *testing.T, args ...string) cliProcessResult {
	t.Helper()
	cmd := exec.Command(os.Args[0], args...)
	cmd.Env = append(os.Environ(), cliHelperEnv+"=1")
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	err := cmd.Run()
	var exitErr *exec.ExitError
	if err != nil {
		if !errors.As(err, &exitErr) {
			t.Fatalf("run CLI process: %v", err)
		}
	}
	code := 0
	if exitErr != nil {
		code = exitErr.ExitCode()
	}
	return cliProcessResult{code: code, stdout: stdout.String(), stderr: stderr.String()}
}

func TestCLIProcessEnvelopeContract(t *testing.T) {
	cases := []struct {
		name          string
		args          []string
		wantCode      int
		wantCommand   string
		wantStatus    string
		wantErrorCode cli.ErrorCode
		wantOnStdout  bool
	}{
		{
			name:         "json success",
			args:         []string{"--format=json", "version"},
			wantCode:     cli.ExitOK,
			wantCommand:  "version",
			wantStatus:   string(cli.StatusOK),
			wantOnStdout: true,
		},
		{
			name:          "json error",
			args:          []string{"--format=json", "missing"},
			wantCode:      cli.ExitUsage,
			wantCommand:   "missing",
			wantStatus:    string(cli.StatusError),
			wantErrorCode: cli.CodeUnknownCommand,
			wantOnStdout:  true,
		},
		{
			name:          "text error",
			args:          []string{"--format=yaml", "version"},
			wantCode:      cli.ExitUsage,
			wantCommand:   "cli",
			wantStatus:    string(cli.StatusError),
			wantErrorCode: cli.CodeInvalidArgument,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			result := runCLIProcess(t, tc.args...)
			if result.code != tc.wantCode {
				t.Fatalf("exit code = %d; want %d; stdout %q; stderr %q", result.code, tc.wantCode, result.stdout, result.stderr)
			}
			if tc.wantOnStdout {
				if result.stderr != "" {
					t.Fatalf("stderr = %q; want empty", result.stderr)
				}
				if count := strings.Count(result.stdout, "\n"); count != 1 || !strings.HasSuffix(result.stdout, "\n") {
					t.Fatalf("JSON output = %q; want exactly one terminated line", result.stdout)
				}
				envelope := decodeEnvelope(t, result.stdout)
				if envelope.Command != tc.wantCommand || envelope.Status != tc.wantStatus {
					t.Fatalf("envelope = %+v", envelope)
				}
				if tc.wantErrorCode == "" {
					if envelope.Error != nil || len(envelope.Data) == 0 {
						t.Fatalf("success envelope = %+v", envelope)
					}
				} else {
					if envelope.Error == nil || envelope.Error.Code != string(tc.wantErrorCode) || len(envelope.Data) != 0 {
						t.Fatalf("error envelope = %+v", envelope)
					}
				}
				return
			}
			if result.stdout != "" {
				t.Fatalf("stdout = %q; want empty", result.stdout)
			}
			for _, line := range []string{
				"command: " + tc.wantCommand,
				"status: " + tc.wantStatus,
				"error.code: " + string(tc.wantErrorCode),
			} {
				if !strings.Contains(result.stderr, line) {
					t.Fatalf("stderr %q does not contain %q", result.stderr, line)
				}
			}
		})
	}
}

func TestCLIProcessRegistryWorkflow(t *testing.T) {
	root := filepath.Dir(writeCLIModel(t))
	path := writeCLIRegistry(t, root)

	result := runCLIProcess(t, "--format=json", "registry", "list", "--file="+path)
	if result.code != cli.ExitOK || result.stderr != "" {
		t.Fatalf("list = %+v", result)
	}
	envelope := decodeEnvelope(t, result.stdout)
	var listData struct {
		Entries []struct {
			Name string `json:"name"`
		} `json:"entries"`
	}
	if err := json.Unmarshal(envelope.Data, &listData); err != nil {
		t.Fatal(err)
	}
	if len(listData.Entries) != 1 || listData.Entries[0].Name != "llama-local" {
		t.Fatalf("list data = %+v", listData)
	}

	for _, wantOK := range []bool{true, false} {
		if !wantOK {
			corrupt := filepath.Join(root, "model", interop.HuggingFaceConfigFileName)
			if err := os.WriteFile(corrupt, []byte(cliModelConfig+"\n"), 0o600); err != nil {
				t.Fatal(err)
			}
		}
		result = runCLIProcess(t, "--format=json", "registry", "verify", "--file="+path)
		if result.code != cli.ExitOK || result.stderr != "" {
			t.Fatalf("verify = %+v", result)
		}
		envelope = decodeEnvelope(t, result.stdout)
		want := `"ok":true`
		if !wantOK {
			want = `"ok":false`
		}
		if !strings.Contains(string(envelope.Data), want) {
			t.Fatalf("verify data = %s; want %s", envelope.Data, want)
		}
	}
}

type integrationExtension struct {
	descriptor extension.Descriptor
}

func newIntegrationExtension() integrationExtension {
	return integrationExtension{descriptor: extension.Descriptor{
		Name:         "integration-diagnostics",
		Version:      "1.0.0",
		APIVersion:   extension.APIVersion,
		Capabilities: []extension.Capability{extension.CapabilityDiagnostics},
		Description:  "Integration diagnostics provider",
	}}
}

func (e integrationExtension) Descriptor() extension.Descriptor { return e.descriptor }

func (integrationExtension) Diagnostics() string { return "provider ready" }

func TestExtensionCannotRegisterCLICommand(t *testing.T) {
	before := newRegistry()
	beforeNames := before.CommandNames()
	beforeGroups := before.Groups()

	extensions := extension.NewRegistry()
	provider := newIntegrationExtension()
	if err := extensions.Register(provider); err != nil {
		t.Fatal(err)
	}
	resolved, err := extensions.Resolve(provider.descriptor.Name, extension.CapabilityDiagnostics)
	if err != nil {
		t.Fatal(err)
	}
	diagnostics, ok := resolved.(interface{ Diagnostics() string })
	if !ok || diagnostics.Diagnostics() != "provider ready" {
		t.Fatalf("resolved provider = %T", resolved)
	}
	if _, err := extensions.Resolve(provider.descriptor.Name, extension.CapabilityBackend); !errors.Is(err, extension.ErrCapabilityNotDeclared) {
		t.Fatalf("undeclared capability error = %v; want ErrCapabilityNotDeclared", err)
	}
	withSecret := newIntegrationExtension()
	withSecret.descriptor.Metadata = map[string]string{"api_key": "secret"}
	if err := extensions.Register(withSecret); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("credential metadata error = %v; want ErrInvalidArgument", err)
	}

	after := newRegistry()
	if !reflect.DeepEqual(after.CommandNames(), beforeNames) || !reflect.DeepEqual(after.Groups(), beforeGroups) {
		t.Fatalf("CLI registry changed after extension registration: %+v", after.Groups())
	}
	if _, ok := after.Lookup(provider.descriptor.Name); ok {
		t.Fatal("extension appeared in the CLI command registry")
	}

	code, stdout, stderr := execute("--format=json", "help")
	if code != cli.ExitOK || stderr != "" {
		t.Fatalf("help = %d, stderr %q", code, stderr)
	}
	if strings.Contains(stdout, provider.descriptor.Name) {
		t.Fatalf("help output contains extension name: %s", stdout)
	}
	envelope := decodeEnvelope(t, stdout)
	if envelope.Command != "help" || envelope.Status != string(cli.StatusOK) {
		t.Fatalf("help envelope = %+v", envelope)
	}
	var helpData struct {
		Groups []struct {
			Name string `json:"name"`
		} `json:"groups"`
	}
	if err := json.Unmarshal(envelope.Data, &helpData); err != nil {
		t.Fatal(err)
	}
	if len(helpData.Groups) != 5 {
		t.Fatalf("help groups = %+v", helpData.Groups)
	}
}
