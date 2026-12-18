package serving

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/observability"
)

func newTracedServer(t *testing.T) (*Server, *observability.MemoryRecorder) {
	t.Helper()
	recorder, err := observability.NewMemoryRecorder(16)
	if err != nil {
		t.Fatal(err)
	}
	srv, err := New(Config{
		MaxBodyBytes: 1024,
		Tracer:       observability.NewTracer(recorder),
	}, ModelInfo{ModelID: "m", Version: "v1", Ready: true}, fakeInfer{})
	if err != nil {
		t.Fatal(err)
	}
	return srv, recorder
}

// TestServerTracedResponseAndTransferSpans membuktikan Config.Tracer
// merekam span transfer (baca body) sebagai anak span response (handler)
// dalam satu trace, tanpa payload masuk ke record span mana pun.
func TestServerTracedResponseAndTransferSpans(t *testing.T) {
	srv, recorder := newTracedServer(t)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	resp, err := http.Post(ts.URL+"/v1/infer", "application/json", strings.NewReader(`{"input":"SECRET-INPUT"}`))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status=%d want 200", resp.StatusCode)
	}

	records := recorder.Snapshot()
	if len(records) != 2 {
		t.Fatalf("records=%d want transfer+response: %+v", len(records), records)
	}
	// Transfer selesai lebih dulu (anak), response menyusul (induk).
	transfer, response := records[0], records[1]
	if transfer.Stage != observability.StageTransfer || response.Stage != observability.StageResponse {
		t.Fatalf("stages=%v,%v want transfer,response", transfer.Stage, response.Stage)
	}
	if transfer.Phase != observability.PhaseFinish || response.Phase != observability.PhaseFinish {
		t.Fatalf("phases=%v,%v want finish,finish", transfer.Phase, response.Phase)
	}
	if transfer.Trace.TraceID != response.Trace.TraceID {
		t.Fatalf("trace terputus: transfer=%+v response=%+v", transfer.Trace, response.Trace)
	}
	if transfer.Trace.ParentSpanID != response.Trace.SpanID {
		t.Fatalf("transfer bukan anak response: transfer=%+v response=%+v", transfer.Trace, response.Trace)
	}
	data, err := json.Marshal(records)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(data), "SECRET-INPUT") {
		t.Fatalf("span record membocorkan payload request: %s", data)
	}
}

// TestServerTracedHealthOnlyResponseSpan membuktikan endpoint tanpa body
// (healthz) hanya merekam span response, tanpa span transfer.
func TestServerTracedHealthOnlyResponseSpan(t *testing.T) {
	srv, recorder := newTracedServer(t)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	resp, err := http.Get(ts.URL + "/healthz")
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status=%d want 200", resp.StatusCode)
	}
	records := recorder.Snapshot()
	if len(records) != 1 || records[0].Stage != observability.StageResponse {
		t.Fatalf("records=%+v want satu span response saja", records)
	}
}
