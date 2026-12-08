package gateway

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// t18MockChat adalah ChatBackend tiruan untuk tes gateway T18.3.
type t18MockChat struct {
	mu     sync.Mutex
	calls  int32
	delay  time.Duration
	fail   bool
	stream func(ctx context.Context, prompt string, maxTokens int, emit func(delta string) error) (Usage, error)
}

func (m *t18MockChat) Generate(ctx context.Context, prompt string, maxTokens int) (string, Usage, error) {
	m.mu.Lock()
	m.calls++
	m.mu.Unlock()
	if m.fail {
		return "", Usage{}, errs.ErrResourceExhausted
	}
	if m.delay > 0 {
		select {
		case <-ctx.Done():
			return "", Usage{}, ctx.Err()
		case <-time.After(m.delay):
		}
	}
	return "reply: " + prompt, Usage{PromptTokens: 3, CompletionTokens: 2}, nil
}

func (m *t18MockChat) GenerateStream(ctx context.Context, prompt string, maxTokens int, emit func(delta string) error) (Usage, error) {
	if m.stream != nil {
		return m.stream(ctx, prompt, maxTokens, emit)
	}
	if err := emit("delta1"); err != nil {
		return Usage{}, err
	}
	if err := emit("delta2"); err != nil {
		return Usage{}, err
	}
	return Usage{PromptTokens: 3, CompletionTokens: 2}, nil
}

// t18MockEmbed adalah EmbedBackend tiruan.
type t18MockEmbed struct {
	mu    sync.Mutex
	calls int32
}

func (m *t18MockEmbed) Embed(ctx context.Context, inputs []string) ([][]float64, error) {
	m.mu.Lock()
	m.calls++
	m.mu.Unlock()
	out := make([][]float64, len(inputs))
	for i := range inputs {
		out[i] = []float64{0.1, 0.2, 0.3}
	}
	return out, nil
}

// newT18GatewayServer membuat httptest.Server dengan gateway yang memuat
// model chat dan/atau embeddings yang disediakan (topologi lokal, tanpa
// transport terdistribusi).
func newT18GatewayServer(t *testing.T, chat ChatBackend, embed EmbedBackend) *httptest.Server {
	t.Helper()
	var models []Model
	if chat != nil {
		models = append(models, Model{ID: "t18-chat", Chat: chat, ContextLimit: 2048})
	}
	if embed != nil {
		models = append(models, Model{ID: "t18-embed", Embed: embed, ContextLimit: 512})
	}
	if len(models) == 0 {
		t.Fatal("at least one of chat or embed backend is required")
	}
	srv, err := NewServer(models, Config{})
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	return httptest.NewServer(srv.Handler())
}

// TestT18GatewayLocal menguji operasi gateway lokal tanpa transport
// terdistribusi: healthz, daftar model, chat non-stream (T18.0/T18.3).
func TestT18GatewayLocal(t *testing.T) {
	chat := &t18MockChat{}
	ts := newT18GatewayServer(t, chat, nil)
	defer ts.Close()

	// Healthz.
	res, err := http.Get(ts.URL + "/healthz")
	if err != nil {
		t.Fatalf("healthz: %v", err)
	}
	if res.StatusCode != http.StatusOK {
		t.Fatalf("healthz status = %d, want 200", res.StatusCode)
	}
	io.Copy(io.Discard, res.Body)
	res.Body.Close()

	// Daftar model.
	res, err = http.Get(ts.URL + "/v1/models")
	if err != nil {
		t.Fatalf("models: %v", err)
	}
	if res.StatusCode != http.StatusOK {
		t.Fatalf("models status = %d, want 200", res.StatusCode)
	}
	var modelsResp struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.NewDecoder(res.Body).Decode(&modelsResp); err != nil {
		res.Body.Close()
		t.Fatalf("decode models: %v", err)
	}
	res.Body.Close()
	ids := map[string]bool{}
	for _, m := range modelsResp.Data {
		ids[m.ID] = true
	}
	if !ids["t18-chat"] {
		t.Fatalf("expected t18-chat, got %v", ids)
	}

	// Chat non-stream.
	body := `{"model":"t18-chat","messages":[{"role":"user","content":"hello"}],"stream":false}`
	res, err = http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatalf("chat: %v", err)
	}
	if res.StatusCode != http.StatusOK {
		io.Copy(io.Discard, res.Body)
		res.Body.Close()
		t.Fatalf("chat status = %d, want 200", res.StatusCode)
	}
	var chatResp struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.NewDecoder(res.Body).Decode(&chatResp); err != nil {
		res.Body.Close()
		t.Fatalf("decode chat: %v", err)
	}
	res.Body.Close()
	if len(chatResp.Choices) == 0 || chatResp.Choices[0].Message.Content == "" {
		t.Fatalf("expected non-empty chat content, got %+v", chatResp)
	}
	if got := atomicLoadCalls(chat); got < 1 {
		t.Fatalf("chat backend calls = %d, want >= 1", got)
	}
}

func atomicLoadCalls(m *t18MockChat) int32 {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.calls
}

// TestT18GatewayStream menguji respons SSE streaming dari gateway (T18.3).
func TestT18GatewayStream(t *testing.T) {
	chat := &t18MockChat{}
	ts := newT18GatewayServer(t, chat, nil)
	defer ts.Close()

	body := `{"model":"t18-chat","messages":[{"role":"user","content":"stream this"}],"stream":true}`
	res, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatalf("stream chat: %v", err)
	}
	if res.StatusCode != http.StatusOK {
		io.Copy(io.Discard, res.Body)
		res.Body.Close()
		t.Fatalf("stream chat status = %d, want 200", res.StatusCode)
	}
	defer res.Body.Close()
	data, err := io.ReadAll(res.Body)
	if err != nil {
		t.Fatalf("read stream: %v", err)
	}
	text := string(data)
	if !strings.Contains(text, "delta1") || !strings.Contains(text, "delta2") {
		t.Fatalf("expected SSE deltas, got %q", text)
	}
}

// TestT18GatewayEmbed menguji endpoint embeddings gateway (T18.3).
func TestT18GatewayEmbed(t *testing.T) {
	embed := &t18MockEmbed{}
	ts := newT18GatewayServer(t, nil, embed)
	defer ts.Close()

	body := `{"model":"t18-embed","input":["hello world"]}`
	res, err := http.Post(ts.URL+"/v1/embeddings", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatalf("embeddings: %v", err)
	}
	if res.StatusCode != http.StatusOK {
		io.Copy(io.Discard, res.Body)
		res.Body.Close()
		t.Fatalf("embeddings status = %d, want 200", res.StatusCode)
	}
	defer res.Body.Close()
	var embResp struct {
		Data []struct {
			Embedding []float64 `json:"embedding"`
		} `json:"data"`
	}
	if err := json.NewDecoder(res.Body).Decode(&embResp); err != nil {
		t.Fatalf("decode embeddings: %v", err)
	}
	if len(embResp.Data) != 1 || len(embResp.Data[0].Embedding) != 3 {
		t.Fatalf("expected one embedding of dim 3, got %+v", embResp.Data)
	}
}

// TestT18GatewayConcurrency menguji antrean dan batas in-flight gateway di
// bawah beban konkret (T18.3).
func TestT18GatewayConcurrency(t *testing.T) {
	chat := &t18MockChat{delay: 100 * time.Millisecond}
	ts := newT18GatewayServer(t, chat, nil)
	defer ts.Close()

	const n = 12
	var wg sync.WaitGroup
	errCh := make(chan error, n)
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			body := `{"model":"t18-chat","messages":[{"role":"user","content":"q"}]}`
			res, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
			if err != nil {
				errCh <- err
				return
			}
			io.Copy(io.Discard, res.Body)
			res.Body.Close()
			if res.StatusCode != http.StatusOK && res.StatusCode != http.StatusServiceUnavailable && res.StatusCode != http.StatusTooManyRequests {
				errCh <- errorsNewStatusf("unexpected status %d", res.StatusCode)
				return
			}
		}(i)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		if err != nil {
			t.Fatalf("concurrent request error: %v", err)
		}
	}
	if got := atomicLoadCalls(chat); got < n/2 {
		t.Fatalf("chat backend calls = %d, want >= %d under concurrency", got, n/2)
	}
}

func errorsNewStatusf(format string, args ...any) error {
	return &statusError{msg: fmt.Sprintf(format, args...)}
}

type statusError struct{ msg string }

func (e *statusError) Error() string { return e.msg }
