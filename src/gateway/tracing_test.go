package gateway

import (
	"context"
	"encoding/json"
	"net/http/httptest"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/observability"
)

// TestGatewayWorkerTracedDistributedRequest menjalankan jalur gateway ->
// router -> HTTP worker -> handler worker sebagai server HTTP sungguhan
// dan membuktikan satu trace terhubung melewati batas proses: span
// resolve dan route di gateway, span client RPC, lalu span server di
// worker dengan parent = span client (via header traceparent).
func TestGatewayWorkerTracedDistributedRequest(t *testing.T) {
	gatewayRecorder, err := observability.NewMemoryRecorder(16)
	if err != nil {
		t.Fatal(err)
	}
	workerRecorder, err := observability.NewMemoryRecorder(16)
	if err != nil {
		t.Fatal(err)
	}
	gatewayTracer := observability.NewTracer(gatewayRecorder)
	workerTracer := observability.NewTracer(workerRecorder)

	workerBackend := &fakeChat{text: "worker answer", usage: Usage{PromptTokens: 3, CompletionTokens: 2}}
	workerHandler, err := NewWorkerHandler(WorkerHandlerConfig{Chat: workerBackend, Tracer: workerTracer})
	if err != nil {
		t.Fatal(err)
	}
	workerSrv := httptest.NewServer(workerHandler)
	defer workerSrv.Close()

	executor, err := NewHTTPWorkerExecutor(workerSrv.URL, "", nil)
	if err != nil {
		t.Fatal(err)
	}
	executor.Tracer = gatewayTracer

	dir, err := NewDirectory(VerifierFunc(func(context.Context, CapabilityDescriptor) error { return nil }), nil, DirectoryOptions{})
	if err != nil {
		t.Fatal(err)
	}
	desc := CapabilityDescriptor{
		SchemaVersion: CapabilitySchemaVersion,
		WorkerID:      "worker-1",
		ModelID:       "chat-model",
		ModelRevision: "rev-1",
		Architecture:  "test-arch",
		Tokenizer:     "test-tokenizer",
		Quantization:  "none",
		ContextLimit:  4096,
		Platform:      runtime.GOOS + "/" + runtime.GOARCH,
		MemoryBytes:   1 << 30,
		MaxConcurrent: 2,
		Tasks:         []Task{TaskChat},
	}
	if _, err := dir.Register(context.Background(), "", desc); err != nil {
		t.Fatal(err)
	}
	if err := dir.MarkReady(context.Background(), "", "worker-1", "chat-model"); err != nil {
		t.Fatal(err)
	}
	router, err := NewRouter(RouterConfig{
		Policy:    PolicyWorkersOnly,
		Directory: dir,
		Executors: map[string]WorkerExecutor{"worker-1": executor},
		Tracer:    gatewayTracer,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		_ = router.Stop(ctx)
	})
	localShouldNotRun := &fakeChat{text: "local-should-not-run"}
	srv, err := NewServer(
		[]Model{{ID: "chat-model", Chat: localShouldNotRun, ContextLimit: 4096}},
		Config{Router: router, Tracer: gatewayTracer, MaxRequestDuration: time.Minute},
	)
	if err != nil {
		t.Fatal(err)
	}

	rec := doRequest(t, srv.Handler(), "POST", "/v1/chat/completions",
		`{"model":"chat-model","messages":[{"role":"user","content":"SECRET PROMPT TEXT"}]}`,
		map[string]string{"X-Request-Id": "req-trace-1", "X-Correlation-Id": "corr-trace-1"})
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "worker answer") {
		t.Fatalf("chat=%d %s", rec.Code, rec.Body.String())
	}
	if localShouldNotRun.prompt != "" {
		t.Fatal("backend lokal tidak boleh berjalan pada policy workers_only")
	}

	gatewayRecords := gatewayRecorder.Snapshot()
	workerRecords := workerRecorder.Snapshot()
	if len(gatewayRecords) != 3 {
		t.Fatalf("gateway records=%d want resolve+rpc+route: %+v", len(gatewayRecords), gatewayRecords)
	}
	if len(workerRecords) != 1 {
		t.Fatalf("worker records=%d want 1 server span: %+v", len(workerRecords), workerRecords)
	}
	byStage := map[observability.Stage]observability.SpanRecord{}
	for _, record := range gatewayRecords {
		byStage[record.Stage] = record
	}
	resolveRec := byStage[observability.StageModelResolve]
	rpcRec := byStage[observability.StageWorkerRPC]
	routeRec := byStage[observability.StageGatewayRoute]
	if resolveRec.Trace.TraceID == "" || rpcRec.Trace.TraceID != resolveRec.Trace.TraceID || routeRec.Trace.TraceID != resolveRec.Trace.TraceID {
		t.Fatalf("trace gateway terputus: resolve=%+v rpc=%+v route=%+v", resolveRec.Trace, rpcRec.Trace, routeRec.Trace)
	}
	if rpcRec.Trace.ParentSpanID != routeRec.Trace.SpanID {
		t.Fatalf("rpc client bukan anak route: rpc parent=%s route span=%s", rpcRec.Trace.ParentSpanID, routeRec.Trace.SpanID)
	}
	if !routeRec.HasDeadline {
		t.Fatalf("route span harus mencatat deadline request: %+v", routeRec)
	}
	for _, record := range gatewayRecords {
		if record.Correlation.RequestID != "req-trace-1" || record.Correlation.CorrelationID != "corr-trace-1" {
			t.Fatalf("korelasi gateway hilang pada %v: %+v", record.Stage, record.Correlation)
		}
	}
	serverRec := workerRecords[0]
	if serverRec.Stage != observability.StageWorkerRPC || serverRec.Trace.TraceID != rpcRec.Trace.TraceID || serverRec.Trace.ParentSpanID != rpcRec.Trace.SpanID {
		t.Fatalf("span server worker tidak tertaut ke span client: server=%+v client=%+v", serverRec.Trace, rpcRec.Trace)
	}
	if serverRec.Correlation.RequestID != "req-trace-1" || serverRec.Correlation.CorrelationID != "corr-trace-1" {
		t.Fatalf("korelasi worker hilang: %+v", serverRec.Correlation)
	}
	all, err := json.Marshal([]any{gatewayRecords, workerRecords})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(all), "SECRET PROMPT") {
		t.Fatalf("span record membocorkan prompt: %s", all)
	}
}
