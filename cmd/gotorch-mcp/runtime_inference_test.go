// Package main — uji run_bounded_inference (TASK_46 T46.3). Backend palsu
// berada pada batas inference.ModelBackend sehingga ModelRuntime asli
// menegakkan admission antrean/in-flight/workspace; adapter GGUF dan
// pemuat startup diuji di runtime_inference_load_test.go.
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/inference"
)

// fakeInferenceBackend adalah inference.ModelBackend terkendali untuk uji.
type fakeInferenceBackend struct {
	mu            sync.Mutex
	calls         int
	lastMaxTokens int
	entered       chan struct{}
	gate          chan struct{}
	delay         time.Duration
	text          string
	tokens        int
	panicNext     bool
}

func newFakeInferenceBackend() *fakeInferenceBackend {
	return &fakeInferenceBackend{entered: make(chan struct{}, 16)}
}

func (b *fakeInferenceBackend) Validate(_ context.Context) error { return nil }
func (b *fakeInferenceBackend) Prepare(_ context.Context) error  { return nil }
func (b *fakeInferenceBackend) Warmup(_ context.Context) error   { return nil }
func (b *fakeInferenceBackend) Close(_ context.Context) error    { return nil }

func (b *fakeInferenceBackend) Infer(ctx context.Context, input any) (any, error) {
	b.mu.Lock()
	b.calls++
	if b.panicNext {
		b.panicNext = false
		b.mu.Unlock()
		panic("boom /secret/model/path")
	}
	b.mu.Unlock()
	select {
	case b.entered <- struct{}{}:
	default:
	}
	if b.gate != nil {
		select {
		case <-b.gate:
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
	if b.delay > 0 {
		timer := time.NewTimer(b.delay)
		select {
		case <-timer.C:
		case <-ctx.Done():
			timer.Stop()
			return nil, ctx.Err()
		}
	}
	request, ok := input.(boundedGenerateInput)
	if !ok {
		return nil, fmt.Errorf("unsupported input %T", input)
	}
	b.mu.Lock()
	b.lastMaxTokens = request.MaxOutputTokens
	b.mu.Unlock()
	text := b.text
	if text == "" {
		text = "generated: " + request.Prompt
	}
	tokens := b.tokens
	if tokens <= 0 {
		tokens = request.MaxOutputTokens
	}
	return boundedGenerateOutput{Text: text, TokensGenerated: tokens}, nil
}

func (b *fakeInferenceBackend) callCount() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.calls
}

func makeFakeRuntime(t *testing.T, backend *fakeInferenceBackend, limits inference.ModelLimits) *inference.ModelRuntime {
	t.Helper()
	runtime, err := inference.NewModelRuntime(
		inference.ModelIdentity{ModelID: "qwen-a", Version: "1.0.0", Revision: "abc123"},
		inference.CapabilitySnapshot{Backend: "fake-backend", DType: "float32", MaxSequenceLength: 128},
		limits, backend)
	if err != nil {
		t.Fatalf("NewModelRuntime: %v", err)
	}
	if err := runtime.Load(context.Background()); err != nil {
		t.Fatalf("runtime Load: %v", err)
	}
	t.Cleanup(func() { _ = runtime.Close(context.Background()) })
	return runtime
}

func defaultFakeLimits() inference.ModelLimits {
	return inference.ModelLimits{MaxInFlight: 2, MaxQueue: 2}
}

func inferenceTestModels(t *testing.T, backend *fakeInferenceBackend, limits inference.ModelLimits) *BoundedInferenceModels {
	t.Helper()
	models := NewBoundedInferenceModels()
	models.Add("qwen-05b", makeFakeRuntime(t, backend, limits))
	return models
}

func inferenceTestPolicy(t *testing.T, mutate func(*RuntimeToolsConfig)) *RuntimePolicy {
	t.Helper()
	config := RuntimeToolsConfig{
		Enabled: true,
		ModelAliases: []ModelAlias{
			{Alias: "qwen-05b", ModelName: "qwen-a", Revision: "abc123"},
			{Alias: "ghost-1", ModelName: "ghost-model", Revision: "rev-ghost"},
		},
		ToolPolicies: []ToolPolicy{
			{Name: "runtime_status", Enabled: true, AuthorizedRoles: []string{"operator"}},
			{Name: "list_approved_models", Enabled: true, AuthorizedRoles: []string{"operator"}},
			{Name: "inspect_approved_model", Enabled: true, AuthorizedRoles: []string{"operator"}},
			{Name: "list_available_backends", Enabled: true, AuthorizedRoles: []string{"operator"}},
			{Name: "run_bounded_inference", Enabled: true, AuthorizedRoles: []string{"operator"},
				MaxInputBytes: 16, MaxOutputTokens: 16, MaxContextTokens: 128},
		},
		Timeouts: TimeoutConfig{MCPRequestTimeout: 10 * time.Second, InferenceTimeout: 10 * time.Second},
	}
	if mutate != nil {
		mutate(&config)
	}
	policy, err := NewRuntimePolicy(config)
	if err != nil {
		t.Fatalf("NewRuntimePolicy: %v", err)
	}
	return policy
}

func inferenceTestServer(t *testing.T, models *BoundedInferenceModels, mutate func(*RuntimeToolsConfig)) *Server {
	t.Helper()
	policy := inferenceTestPolicy(t, mutate)
	source := &RegistryRuntimeSource{Policy: policy, Registry: runtimeTestRegistry(t)}
	if models != nil {
		source.ReadyFn = models.Ready
	}
	return NewServerWithRuntimeModels(testCatalog(t), policy, source, models)
}

func rawToolCall(server *Server, ctx context.Context, name, args string) (string, bool) {
	request := fmt.Sprintf(
		`{"jsonrpc":"2.0","id":"r1","method":"tools/call","params":{"_meta":{%q:%q,%q:{}},"name":%q,"arguments":%s}}`,
		metaProtocolVersionKey, modernProtocol, metaClientCapabilitiesKey, name, args)
	reply, err := server.handleMessage(ctx, []byte(request))
	if err != nil || reply == nil {
		return "no reply", true
	}
	var parsed rpcTestResponse
	if err := json.Unmarshal(reply.body, &parsed); err != nil {
		return "unparseable reply", true
	}
	var result struct {
		Content []struct {
			Text string `json:"text"`
		} `json:"content"`
		IsError bool `json:"isError"`
	}
	if err := json.Unmarshal(parsed.Result, &result); err != nil || len(result.Content) == 0 {
		return "no content", true
	}
	return result.Content[0].Text, result.IsError
}

func waitEntered(t *testing.T, backend *fakeInferenceBackend) {
	t.Helper()
	select {
	case <-backend.entered:
	case <-time.After(5 * time.Second):
		t.Fatal("fake backend was not entered")
	}
}

func TestRunBoundedInferenceHappyPath(t *testing.T) {
	backend := newFakeInferenceBackend()
	server := inferenceTestServer(t, inferenceTestModels(t, backend, defaultFakeLimits()), nil)
	text, isError := modernToolCall(t, server, operatorCtx(), "run_bounded_inference",
		`{"alias":"qwen-05b","prompt":"hello","max_output_tokens":8}`)
	if isError {
		t.Fatalf("bounded inference failed: %s", text)
	}
	var result boundedInferenceResult
	if err := json.Unmarshal([]byte(text), &result); err != nil {
		t.Fatal(err)
	}
	if result.Alias != "qwen-05b" || result.ModelName != "qwen-a" || result.Revision != "abc123" ||
		result.Backend != "fake-backend" || result.Output != "generated: hello" ||
		result.OutputTrust != outputTrustUntrusted || result.Truncated ||
		result.MaxOutputTokens != 8 || result.TokensGenerated != 8 || result.FinishReason != "completed" {
		t.Fatalf("unexpected inference result: %+v", result)
	}
	backend.mu.Lock()
	lastMax := backend.lastMaxTokens
	backend.mu.Unlock()
	if lastMax != 8 {
		t.Fatalf("backend saw max_output_tokens=%d, want 8", lastMax)
	}
	// Tanpa max_output_tokens eksplisit, batas policy (16) dipakai.
	text, isError = modernToolCall(t, server, operatorCtx(), "run_bounded_inference",
		`{"alias":"qwen-05b","prompt":"hi"}`)
	if isError {
		t.Fatalf("default-token inference failed: %s", text)
	}
	if err := json.Unmarshal([]byte(text), &result); err != nil {
		t.Fatal(err)
	}
	if result.MaxOutputTokens != 16 {
		t.Fatalf("default max_output_tokens must be policy cap 16, got %+v", result)
	}
}

func TestRunBoundedInferenceAdvertisedOnlyWithModels(t *testing.T) {
	withoutModels := runtimeTestServer(t)
	if containsName(modernToolsListNames(t, withoutModels, operatorCtx()), "run_bounded_inference") {
		t.Fatal("server without loaded models must not advertise run_bounded_inference")
	}
	withModels := inferenceTestServer(t, inferenceTestModels(t, newFakeInferenceBackend(), defaultFakeLimits()), nil)
	names := modernToolsListNames(t, withModels, operatorCtx())
	if !containsName(names, "run_bounded_inference") {
		t.Fatalf("server with loaded models must advertise run_bounded_inference, got %v", names)
	}
	// Keanggotaan T46 (inferensi sudah diasertakan di atas); hitungan total
	// tidak diasertakan karena alat observability TASK_47 paralel dapat
	// bertambah.
	for _, want := range []string{"list_packages", "get_package_docs", "search_docs", "list_skills", "get_skill",
		"runtime_status", "list_approved_models", "inspect_approved_model", "list_available_backends"} {
		if !containsName(names, want) {
			t.Fatalf("server with loaded models must advertise %q (T46), got %v", want, names)
		}
	}
}

func TestRunBoundedInferenceDeniedWithoutOracle(t *testing.T) {
	backend := newFakeInferenceBackend()
	server := inferenceTestServer(t, inferenceTestModels(t, backend, defaultFakeLimits()), nil)
	viewerCtx := withRuntimeCaller(context.Background(), RuntimeCaller{Principal: "v-1", Roles: []string{"viewer"}, Authenticated: true})
	emptyPrincipalCtx := withRuntimeCaller(context.Background(), RuntimeCaller{Roles: []string{"operator"}, Authenticated: true})
	cases := []struct {
		name string
		ctx  context.Context
		args string
	}{
		{"unknown alias", operatorCtx(), `{"alias":"nope-1","prompt":"hi"}`},
		{"not allowlisted", operatorCtx(), `{"alias":"hidden-model","prompt":"hi"}`},
		{"allowlisted but not loaded", operatorCtx(), `{"alias":"ghost-1","prompt":"hi"}`},
		{"traversal alias", operatorCtx(), `{"alias":"../etc/passwd","prompt":"hi"}`},
		{"wrong role", viewerCtx, `{"alias":"qwen-05b","prompt":"hi"}`},
		{"no caller", context.Background(), `{"alias":"qwen-05b","prompt":"hi"}`},
		{"empty principal", emptyPrincipalCtx, `{"alias":"qwen-05b","prompt":"hi"}`},
	}
	for _, tc := range cases {
		text, isError := modernToolCall(t, server, tc.ctx, "run_bounded_inference", tc.args)
		if !isError || text != runtimeToolDeniedMessage {
			t.Fatalf("%s: got (%q, %v), want identical generic denial", tc.name, text, isError)
		}
	}
	if backend.callCount() != 0 {
		t.Fatalf("denied calls must never reach backend, calls=%d", backend.callCount())
	}
}

func TestRunBoundedInferenceValidation(t *testing.T) {
	backend := newFakeInferenceBackend()
	server := inferenceTestServer(t, inferenceTestModels(t, backend, defaultFakeLimits()), nil)
	cases := []struct {
		name string
		args string
		want string
	}{
		{"empty prompt", `{"alias":"qwen-05b","prompt":""}`, "prompt is required"},
		{"oversized prompt", `{"alias":"qwen-05b","prompt":"0123456789abcdefg"}`, "prompt exceeds size limit"},
		{"tokens above cap", `{"alias":"qwen-05b","prompt":"hi","max_output_tokens":17}`, "max_output_tokens exceeds policy limit"},
		{"negative tokens", `{"alias":"qwen-05b","prompt":"hi","max_output_tokens":-1}`, "max_output_tokens must not be negative"},
		{"path field", `{"alias":"qwen-05b","prompt":"hi","path":"/etc/passwd"}`, "invalid arguments"},
		{"url field", `{"alias":"qwen-05b","prompt":"hi","url":"https://example.invalid/m"}`, "invalid arguments"},
		{"backend override", `{"alias":"qwen-05b","prompt":"hi","backend":"gpu"}`, "invalid arguments"},
	}
	for _, tc := range cases {
		text, isError := modernToolCall(t, server, operatorCtx(), "run_bounded_inference", tc.args)
		if !isError || !strings.Contains(text, tc.want) {
			t.Fatalf("%s: got (%q, %v), want error containing %q", tc.name, text, isError, tc.want)
		}
	}
	if backend.callCount() != 0 {
		t.Fatalf("invalid calls must never reach backend, calls=%d", backend.callCount())
	}
}

// Uji konkurensi, timeout, panic, truncasi, rate limit, workspace, dan
// antrean ada di runtime_inference_limits_test.go.
