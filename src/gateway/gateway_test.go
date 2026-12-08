package gateway

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/inference"
	"github.com/adhitiad/gotorch/src/rag"
	"github.com/adhitiad/gotorch/src/tensor"
)

type fakeChat struct {
	prompt    string
	text      string
	usage     Usage
	err       error
	streamErr error
	block     atomic.Bool
	started   atomic.Bool
}

func (f *fakeChat) Generate(_ context.Context, prompt string, _ int) (string, Usage, error) {
	f.prompt = prompt
	if f.err != nil {
		return "", Usage{}, f.err
	}
	return f.text, f.usage, nil
}

func (f *fakeChat) GenerateStream(ctx context.Context, prompt string, _ int, emit func(string) error) (Usage, error) {
	f.prompt = prompt
	f.started.Store(true)
	if err := emit("hel"); err != nil {
		return Usage{}, err
	}
	if f.block.Load() {
		<-ctx.Done()
		return Usage{}, ctx.Err()
	}
	if f.streamErr != nil {
		return Usage{}, f.streamErr
	}
	if err := emit("lo"); err != nil {
		return Usage{}, err
	}
	return Usage{PromptTokens: 3, CompletionTokens: 2}, nil
}

type fakeEmbed struct{ err error }

func (fakeEmbed) Embed(_ context.Context, inputs []string) ([][]float64, error) {
	out := make([][]float64, len(inputs))
	for i := range inputs {
		out[i] = []float64{float64(len(inputs)), 1}
	}
	return out, nil
}

func newTestServer(t *testing.T, chat *fakeChat, cfg Config) *Server {
	t.Helper()
	backend := chat
	if backend == nil {
		backend = &fakeChat{text: "hello from fake", usage: Usage{PromptTokens: 3, CompletionTokens: 4}}
	}
	srv, err := NewServer([]Model{
		{ID: "chat-model", Chat: backend, ContextLimit: 4096},
		{ID: "embed-model", Embed: fakeEmbed{}},
	}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	return srv
}

func doRequest(t *testing.T, handler http.Handler, method, path, body string, headers map[string]string) *httptest.ResponseRecorder {
	t.Helper()
	req := httptest.NewRequest(method, path, strings.NewReader(body))
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	return rec
}

func decodeBody(t *testing.T, rec *httptest.ResponseRecorder) map[string]any {
	t.Helper()
	var out map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
		t.Fatalf("body bukan JSON: %v (%s)", err, rec.Body.String())
	}
	return out
}

func errorCode(t *testing.T, rec *httptest.ResponseRecorder) string {
	t.Helper()
	body := decodeBody(t, rec)
	errObj, _ := body["error"].(map[string]any)
	code, _ := errObj["code"].(string)
	return code
}

func TestHealthReadyModelsDiagnostics(t *testing.T) {
	chat := &fakeChat{text: "x"}
	srv := newTestServer(t, chat, Config{})
	h := srv.Handler()

	rec := doRequest(t, h, "GET", "/healthz", "", nil)
	if rec.Code != 200 || decodeBody(t, rec)["status"] != "ok" {
		t.Fatalf("healthz=%d %s", rec.Code, rec.Body.String())
	}
	rec = doRequest(t, h, "GET", "/readyz", "", nil)
	if rec.Code != 200 || decodeBody(t, rec)["status"] != "ready" {
		t.Fatalf("readyz=%d %s", rec.Code, rec.Body.String())
	}
	rec = doRequest(t, h, "GET", "/v1/models", "", nil)
	body := decodeBody(t, rec)
	data, _ := body["data"].([]any)
	if len(data) != 2 {
		t.Fatalf("models=%v", body)
	}
	first := data[0].(map[string]any)
	caps := first["capabilities"].(map[string]any)
	if first["id"] != "chat-model" || caps["chat"] != true || caps["embeddings"] != false {
		t.Fatalf("model=%v", first)
	}
	rec = doRequest(t, h, "GET", "/v1/models/embed-model", "", nil)
	if rec.Code != 200 {
		t.Fatalf("model by id=%d %s", rec.Code, rec.Body.String())
	}
	rec = doRequest(t, h, "GET", "/v1/models/nope", "", nil)
	if rec.Code != 404 || errorCode(t, rec) != "model_not_found" {
		t.Fatalf("unknown model=%d %s", rec.Code, rec.Body.String())
	}
	rec = doRequest(t, h, "GET", "/diagnostics", "", nil)
	if rec.Code != 200 || strings.Contains(rec.Body.String(), "hello from fake") {
		t.Fatalf("diagnostics=%d %s", rec.Code, rec.Body.String())
	}

	empty, err := NewServer(nil, Config{})
	if err != nil {
		t.Fatal(err)
	}
	rec = doRequest(t, empty.Handler(), "GET", "/readyz", "", nil)
	if rec.Code != 503 {
		t.Fatalf("readyz kosong=%d want 503", rec.Code)
	}
}

func TestChatNonStreamAssemblyAndDefaults(t *testing.T) {
	chat := &fakeChat{text: "hello from fake", usage: Usage{PromptTokens: 3, CompletionTokens: 4}}
	h := newTestServer(t, chat, Config{}).Handler()
	payload := `{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"}],"max_tokens":4}`
	rec := doRequest(t, h, "POST", "/v1/chat/completions", payload, map[string]string{"X-Request-Id": "client-req-1"})
	if rec.Code != 200 {
		t.Fatalf("chat=%d %s", rec.Code, rec.Body.String())
	}
	if rec.Header().Get("X-Request-Id") != "client-req-1" {
		t.Fatalf("request id header=%q", rec.Header().Get("X-Request-Id"))
	}
	if chat.prompt != "system: Be brief.\nuser: Hi\nassistant:" {
		t.Fatalf("prompt=%q", chat.prompt)
	}
	body := decodeBody(t, rec)
	choices := body["choices"].([]any)
	choice := choices[0].(map[string]any)
	msg := choice["message"].(map[string]any)
	if msg["content"] != "hello from fake" || choice["finish_reason"] != "length" {
		t.Fatalf("choice=%v", choice)
	}
	usage := body["usage"].(map[string]any)
	if usage["total_tokens"] != float64(7) {
		t.Fatalf("usage=%v want total 7", usage)
	}
	// ID request tidak valid (spasi) diganti server.
	rec = doRequest(t, h, "POST", "/v1/chat/completions", payload, map[string]string{"X-Request-Id": "has space"})
	if !strings.HasPrefix(rec.Header().Get("X-Request-Id"), "req-") {
		t.Fatalf("generated request id=%q", rec.Header().Get("X-Request-Id"))
	}
}

func TestChatValidationErrors(t *testing.T) {
	h := newTestServer(t, nil, Config{MaxBodyBytes: 128}).Handler()
	cases := []struct {
		name, body string
		status     int
		code       string
	}{
		{"json rusak", "{nope", 400, "invalid_json"},
		{"field tak dikenal", `{"messages":[{"role":"user","content":"x"}],"bogus":1}`, 400, "invalid_json"},
		{"pesan kosong", `{"messages":[]}`, 400, "invalid_messages"},
		{"role buruk", `{"messages":[{"role":"tool","content":"x"}]}`, 400, "invalid_role"},
		{"konten kosong", `{"messages":[{"role":"user","content":"  "}]}`, 400, "invalid_messages"},
		{"n bukan 1", `{"messages":[{"role":"user","content":"x"}],"n":2}`, 400, "unsupported_n"},
		{"max_tokens 0", `{"messages":[{"role":"user","content":"x"}],"max_tokens":0}`, 400, "invalid_max_tokens"},
		{"max_tokens di atas cap", `{"messages":[{"role":"user","content":"x"}],"max_tokens":99999}`, 400, "invalid_max_tokens"},
		{"model tak dikenal", `{"model":"nope","messages":[{"role":"user","content":"x"}]}`, 404, "model_not_found"},
		{"model tanpa chat", `{"model":"embed-model","messages":[{"role":"user","content":"x"}]}`, 400, "model_not_capable"},
		{"body berlebih", `{"messages":[{"role":"user","content":"` + strings.Repeat("a", 300) + `"}]}`, 413, "request_too_large"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rec := doRequest(t, h, "POST", "/v1/chat/completions", tc.body, nil)
			if rec.Code != tc.status || errorCode(t, rec) != tc.code {
				t.Fatalf("status=%d code=%s want %d/%s body=%s", rec.Code, errorCode(t, rec), tc.status, tc.code, rec.Body.String())
			}
			if strings.Contains(rec.Body.String(), `"content"`) {
				t.Fatalf("error membocorkan isi request: %s", rec.Body.String())
			}
		})
	}
	rec := doRequest(t, h, "GET", "/v1/chat/completions", "", nil)
	if rec.Code != 405 {
		t.Fatalf("method=%d want 405", rec.Code)
	}
}

func TestBackendLimitErrorMaps429(t *testing.T) {
	chat := &fakeChat{err: fmt.Errorf("%w: prompt tokens exceed", errs.ErrResourceExhausted)}
	h := newTestServer(t, chat, Config{}).Handler()
	rec := doRequest(t, h, "POST", "/v1/chat/completions", `{"messages":[{"role":"user","content":"secret prompt"}]}`, nil)
	if rec.Code != 429 || errorCode(t, rec) != "limit_exceeded" {
		t.Fatalf("status=%d %s", rec.Code, rec.Body.String())
	}
	if strings.Contains(rec.Body.String(), "secret prompt") || strings.Contains(rec.Body.String(), "prompt tokens exceed") {
		t.Fatalf("error membocorkan detail backend/prompt: %s", rec.Body.String())
	}
}

func TestChatStreamSuccessAndMidStreamError(t *testing.T) {
	chat := &fakeChat{}
	h := newTestServer(t, chat, Config{}).Handler()
	rec := doRequest(t, h, "POST", "/v1/chat/completions",
		`{"model":"chat-model","messages":[{"role":"user","content":"hi"}],"stream":true}`, nil)
	if rec.Code != 200 || !strings.Contains(rec.Header().Get("Content-Type"), "text/event-stream") {
		t.Fatalf("stream=%d ct=%q", rec.Code, rec.Header().Get("Content-Type"))
	}
	body := rec.Body.String()
	if !strings.Contains(body, `"content":"hel"`) || !strings.Contains(body, `"content":"lo"`) {
		t.Fatalf("deltas hilang:\n%s", body)
	}
	if !strings.Contains(body, `"finish_reason":"stop"`) || !strings.HasSuffix(strings.TrimSpace(body), "data: [DONE]") {
		t.Fatalf("terminal stream salah:\n%s", body)
	}

	chat.streamErr = errors.New("backend meledak dengan secret")
	rec = doRequest(t, h, "POST", "/v1/chat/completions",
		`{"model":"chat-model","messages":[{"role":"user","content":"hi"}],"stream":true}`, nil)
	body = rec.Body.String()
	if !strings.Contains(body, "event: error") || strings.Contains(body, "[DONE]") || strings.Contains(body, "backend meledak") {
		t.Fatalf("mid-stream error salah:\n%s", body)
	}
}

func TestChatStreamDisconnectCleanup(t *testing.T) {
	chat := &fakeChat{}
	chat.block.Store(true)
	srv := httptest.NewServer(newTestServer(t, chat, Config{}).Handler())
	defer srv.Close()

	ctx, cancel := context.WithCancel(context.Background())
	req, _ := http.NewRequestWithContext(ctx, "POST", srv.URL+"/v1/chat/completions",
		strings.NewReader(`{"model":"chat-model","messages":[{"role":"user","content":"hi"}],"stream":true}`))
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	buf := make([]byte, 64)
	_, _ = resp.Body.Read(buf) // delta pertama
	cancel()
	_, _ = io.ReadAll(resp.Body)
	_ = resp.Body.Close()

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if !chat.started.Load() {
			time.Sleep(10 * time.Millisecond)
			continue
		}
		break
	}
	// Server tetap hidup dan melayani request berikutnya setelah disconnect.
	chat.block.Store(false)
	resp2, err := http.Get(srv.URL + "/healthz")
	if err != nil {
		t.Fatalf("server mati setelah disconnect: %v", err)
	}
	_ = resp2.Body.Close()
	if resp2.StatusCode != 200 {
		t.Fatalf("healthz setelah disconnect=%d", resp2.StatusCode)
	}
}

func TestEmbeddingsSubset(t *testing.T) {
	h := newTestServer(t, nil, Config{}).Handler()
	rec := doRequest(t, h, "POST", "/v1/embeddings", `{"model":"embed-model","input":["a","bb"]}`, nil)
	if rec.Code != 200 {
		t.Fatalf("embed=%d %s", rec.Code, rec.Body.String())
	}
	body := decodeBody(t, rec)
	data := body["data"].([]any)
	if len(data) != 2 {
		t.Fatalf("data=%v", body)
	}
	rec = doRequest(t, h, "POST", "/v1/embeddings", `{"input":"solo"}`, nil)
	if rec.Code != 200 {
		t.Fatalf("embed default model=%d %s", rec.Code, rec.Body.String())
	}
	rec = doRequest(t, h, "POST", "/v1/embeddings", `{"model":"embed-model","input":"x","dimensions":9}`, nil)
	if rec.Code != 400 || errorCode(t, rec) != "dimensions_mismatch" {
		t.Fatalf("dimensions=%d %s", rec.Code, rec.Body.String())
	}
	rec = doRequest(t, h, "POST", "/v1/embeddings", `{"model":"embed-model","input":"x","encoding_format":"base64"}`, nil)
	if rec.Code != 400 || errorCode(t, rec) != "unsupported_encoding_format" {
		t.Fatalf("encoding=%d %s", rec.Code, rec.Body.String())
	}
	rec = doRequest(t, h, "POST", "/v1/embeddings", `{"model":"chat-model","input":"x"}`, nil)
	if rec.Code != 400 || errorCode(t, rec) != "model_not_capable" {
		t.Fatalf("chat model embed=%d %s", rec.Code, rec.Body.String())
	}
}

func TestAuthTokenOptionalBearer(t *testing.T) {
	h := newTestServer(t, nil, Config{AuthToken: "s3cret"}).Handler()
	rec := doRequest(t, h, "GET", "/healthz", "", nil)
	if rec.Code != 200 {
		t.Fatalf("healthz tanpa auth=%d (harus tetap 200)", rec.Code)
	}
	rec = doRequest(t, h, "GET", "/v1/models", "", nil)
	if rec.Code != 401 {
		t.Fatalf("models tanpa auth=%d want 401", rec.Code)
	}
	rec = doRequest(t, h, "GET", "/v1/models", "", map[string]string{"Authorization": "Bearer wrong"})
	if rec.Code != 401 {
		t.Fatalf("models auth salah=%d want 401", rec.Code)
	}
	rec = doRequest(t, h, "GET", "/v1/models", "", map[string]string{"Authorization": "Bearer s3cret"})
	if rec.Code != 200 {
		t.Fatalf("models auth benar=%d %s", rec.Code, rec.Body.String())
	}
}

func TestServerValidation(t *testing.T) {
	if _, err := NewServer([]Model{{ID: "bad id!", Chat: &fakeChat{}}}, Config{}); err == nil {
		t.Fatal("model id invalid harus ditolak")
	}
	if _, err := NewServer([]Model{{ID: "x"}}, Config{}); err == nil {
		t.Fatal("model tanpa backend harus ditolak")
	}
	dup := Model{ID: "x", Chat: &fakeChat{}}
	if _, err := NewServer([]Model{dup, dup}, Config{}); err == nil {
		t.Fatal("model duplikat harus ditolak")
	}
	if _, err := NewServer(nil, Config{DefaultMaxTokens: 10, MaxTokensCap: 5}); err == nil {
		t.Fatal("default > cap harus ditolak")
	}
	if _, err := NewServer(nil, Config{AuthToken: "has space"}); err == nil {
		t.Fatal("token dengan spasi harus ditolak")
	}
}

// TestTextGeneratorAdapter membuktikan adapter backend nyata
// (inference.TextGenerator dengan forward+tokenizer fixture) bekerja
// lewat interface gateway untuk generate dan stream.
func TestTextGeneratorAdapter(t *testing.T) {
	tok, err := data.NewTokenizerFunc(
		func(_ context.Context, text string) (*data.Encoding, error) {
			ids := make([]int64, 0, len(text))
			tokens := make([]string, 0, len(text))
			offsets := make([][2]int64, 0, len(text))
			special := make([]bool, 0, len(text))
			for i, r := range text {
				ids = append(ids, int64(r%8))
				tokens = append(tokens, string(r))
				offsets = append(offsets, [2]int64{int64(i), int64(i + 1)})
				special = append(special, false)
			}
			return data.NewEncoding(ids, tokens, offsets, special)
		},
		func(_ context.Context, ids []int64) (string, error) {
			b := make([]byte, 0, len(ids))
			for _, id := range ids {
				b = append(b, byte('a'+rune(id%8)))
			}
			return string(b), nil
		}, 8, nil)
	if err != nil {
		t.Fatal(err)
	}
	forward := func(_ context.Context, inputIDs []int64, _ *generation.KVCache) (*tensor.Tensor, *generation.KVCache, error) {
		vocab := 8
		next := (int(inputIDs[len(inputIDs)-1]) + 1) % vocab
		logits := make([]float32, vocab)
		logits[next] = 10
		tensor76, err := tensor.NewTensor(dtype.Float32, 1, 1, int64(vocab))
		if err != nil {
			return nil, nil, err
		}
		if err := tensor.Write(tensor76, logits); err != nil {
			_ = tensor76.Close()
			return nil, nil, err
		}
		return tensor76, nil, nil
	}
	gen := &inference.TextGenerator{
		Tokenizer: tok, ForwardFn: forward,
		Sampling: generation.SamplingConfig{Temperature: 0, RepetitionPenalty: 1, Seed: 42},
		Limits:   inference.TextLimits{MaxPromptTokens: 16, MaxNewTokens: 4, MaxTotalTokens: 20},
	}
	backend, err := TextGeneratorBackend(gen)
	if err != nil {
		t.Fatal(err)
	}
	text, usage, err := backend.Generate(context.Background(), "ab", 3)
	if err != nil {
		t.Fatal(err)
	}
	// Teks kosong wajar: tokenizer fixture tidak memiliki vocab id→string,
	// yang dibuktikan adapter adalah jalur generate + hitungan token.
	if usage.CompletionTokens != 3 || usage.PromptTokens != 2 {
		t.Fatalf("text=%q usage=%+v", text, usage)
	}
	deltas := 0
	usage, err = backend.GenerateStream(context.Background(), "ab", 2, func(string) error { deltas++; return nil })
	if err != nil {
		t.Fatal(err)
	}
	if deltas != 2 || usage.CompletionTokens != 2 {
		t.Fatalf("deltas=%d usage=%+v", deltas, usage)
	}
	if _, err := TextGeneratorBackend(nil); err == nil {
		t.Fatal("generator nil harus ditolak")
	}
}

// TestRagEmbedderAdapter membuktikan adapter rag.Embedder menghasilkan
// vektor berdimensi konsisten lewat EmbedBackend.
func TestRagEmbedderAdapter(t *testing.T) {
	emb, err := rag.NewHashEmbedder(4, rag.MetricCosine)
	if err != nil {
		t.Fatal(err)
	}
	backend, err := RagEmbedderBackend(emb)
	if err != nil {
		t.Fatal(err)
	}
	vectors, err := backend.Embed(context.Background(), []string{"a", "b"})
	if err != nil {
		t.Fatal(err)
	}
	if len(vectors) != 2 || len(vectors[0]) != 4 {
		t.Fatalf("vectors=%v", vectors)
	}
	if _, err := RagEmbedderBackend(nil); err == nil {
		t.Fatal("embedder nil harus ditolak")
	}
}
