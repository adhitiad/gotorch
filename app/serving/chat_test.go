package serving

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// chatFakeInfer meniru konvensi adapter existing (map prompt -> map text):
// ia menangkap input yang diterima handler chat dan mengembalikan teks
// dengan generated_tokens yang dilaporkan eksplisit.
type chatFakeInfer struct {
	gotInput any
}

func (f *chatFakeInfer) Infer(_ context.Context, input any) (any, error) {
	f.gotInput = input
	return map[string]any{"text": "hello from chat", "generated_tokens": 3}, nil
}

type chatFakeStreamInfer struct{ chatFakeInfer }

func (f *chatFakeStreamInfer) InferStream(_ context.Context, input any, emit func(any) error) error {
	f.gotInput = input
	if err := emit("hel"); err != nil {
		return err
	}
	return emit(map[string]any{"text": "lo"})
}

func newChatServer(t *testing.T, infer Inferencer) *httptest.Server {
	t.Helper()
	srv, err := New(Config{MaxBodyBytes: 4096}, ModelInfo{ModelID: "m", Version: "v1", Ready: true}, infer)
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)
	return ts
}

func postChat(t *testing.T, url, body string) *http.Response {
	t.Helper()
	resp, err := http.Post(url+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { resp.Body.Close() })
	return resp
}

type chatRespForTest struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Model   string `json:"model"`
	Choices []struct {
		Index        int    `json:"index"`
		FinishReason string `json:"finish_reason"`
		Message      struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"message"`
	} `json:"choices"`
	Usage struct {
		PromptTokens     int `json:"prompt_tokens"`
		CompletionTokens int `json:"completion_tokens"`
		TotalTokens      int `json:"total_tokens"`
	} `json:"usage"`
}

func TestChatCompletionsNonStream(t *testing.T) {
	fake := &chatFakeInfer{}
	ts := newChatServer(t, fake)

	resp := postChat(t, ts.URL, `{"model":"m","messages":[{"role":"system","content":"be brief"},{"role":"user","content":"hi"}],"max_tokens":8}`)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status=%d want 200", resp.StatusCode)
	}
	var got chatRespForTest
	if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
		t.Fatal(err)
	}
	if got.Object != "chat.completion" || got.Model != "m" || !strings.HasPrefix(got.ID, "chatcmpl-") {
		t.Fatalf("respons=%+v", got)
	}
	if len(got.Choices) != 1 || got.Choices[0].Message.Role != "assistant" || got.Choices[0].Message.Content != "hello from chat" {
		t.Fatalf("choices=%+v", got.Choices)
	}
	if got.Choices[0].FinishReason != "stop" {
		t.Fatalf("finish_reason=%q want stop", got.Choices[0].FinishReason)
	}
	if got.Usage.CompletionTokens != 3 || got.Usage.TotalTokens != 3 || got.Usage.PromptTokens != 0 {
		t.Fatalf("usage=%+v want completion=3 total=3 prompt=0 (tidak diukur)", got.Usage)
	}
	// Input handler harus merakit prompt "role: content" + penutup assistant
	// dan meneruskan max_tokens.
	input, ok := fake.gotInput.(map[string]any)
	if !ok {
		t.Fatalf("input inferencer=%T want map[string]any", fake.gotInput)
	}
	if input["prompt"] != "system: be brief\nuser: hi\nassistant:" {
		t.Fatalf("prompt=%q", input["prompt"])
	}
	if input["max_tokens"] != 8 {
		t.Fatalf("max_tokens=%v want 8", input["max_tokens"])
	}
}

func TestChatCompletionsStringOutput(t *testing.T) {
	ts := newChatServer(t, plainStringInfer{})
	resp := postChat(t, ts.URL, `{"messages":[{"role":"user","content":"hi"}]}`)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status=%d want 200", resp.StatusCode)
	}
	var got chatRespForTest
	if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
		t.Fatal(err)
	}
	if len(got.Choices) != 1 || got.Choices[0].Message.Content != "plain text" {
		t.Fatalf("choices=%+v want konten plain text", got.Choices)
	}
	if got.Usage.TotalTokens != 0 {
		t.Fatalf("usage total=%d want 0 (inferencer tidak melaporkan token)", got.Usage.TotalTokens)
	}
}

type plainStringInfer struct{}

func (plainStringInfer) Infer(_ context.Context, _ any) (any, error) { return "plain text", nil }

func TestChatCompletionsValidation(t *testing.T) {
	ts := newChatServer(t, &chatFakeInfer{})
	cases := []struct {
		name string
		body string
		code string
	}{
		{"pesan kosong", `{"messages":[]}`, "invalid_messages"},
		{"role tidak dikenal", `{"messages":[{"role":"tool","content":"x"}]}`, "invalid_role"},
		{"konten kosong", `{"messages":[{"role":"user","content":"  "}]}`, "invalid_messages"},
		{"n bukan 1", `{"messages":[{"role":"user","content":"x"}],"n":2}`, "unsupported_n"},
		{"temperature di luar", `{"messages":[{"role":"user","content":"x"}],"temperature":3}`, "invalid_temperature"},
		{"max_tokens nol", `{"messages":[{"role":"user","content":"x"}],"max_tokens":0}`, "invalid_max_tokens"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			resp := postChat(t, ts.URL, tc.body)
			if resp.StatusCode != http.StatusBadRequest {
				t.Fatalf("status=%d want 400", resp.StatusCode)
			}
			var env chatErrorEnvelope
			if err := json.NewDecoder(resp.Body).Decode(&env); err != nil {
				t.Fatal(err)
			}
			if env.Error.Code != tc.code || env.Error.Type != "invalid_request_error" {
				t.Fatalf("error=%+v want code %s", env.Error, tc.code)
			}
		})
	}
}

func TestChatCompletionsUnknownModelAndStrictDecode(t *testing.T) {
	ts := newChatServer(t, &chatFakeInfer{})

	resp := postChat(t, ts.URL, `{"model":"tidak-ada","messages":[{"role":"user","content":"hi"}]}`)
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("status=%d want 404 untuk model asing", resp.StatusCode)
	}
	resp.Body.Close()

	resp = postChat(t, ts.URL, `{"messages":[{"role":"user","content":"hi"}],"field_asing":1}`)
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("status=%d want 400 untuk field tak dikenal (strict decode)", resp.StatusCode)
	}
}

func TestChatCompletionsMethodNotAllowed(t *testing.T) {
	ts := newChatServer(t, &chatFakeInfer{})
	resp, err := http.Get(ts.URL + "/v1/chat/completions")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusMethodNotAllowed {
		t.Fatalf("status=%d want 405", resp.StatusCode)
	}
	var env chatErrorEnvelope
	if err := json.NewDecoder(resp.Body).Decode(&env); err != nil {
		t.Fatal(err)
	}
	if env.Error.Code != "method_not_allowed" {
		t.Fatalf("error=%+v", env.Error)
	}
}

func TestChatCompletionsStream(t *testing.T) {
	ts := newChatServer(t, &chatFakeStreamInfer{})

	resp := postChat(t, ts.URL, `{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}`)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status=%d want 200", resp.StatusCode)
	}
	if ct := resp.Header.Get("Content-Type"); ct != "text/event-stream" {
		t.Fatalf("content-type=%q want text/event-stream", ct)
	}
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	text := string(data)
	for _, want := range []string{
		`"object":"chat.completion.chunk"`,
		`"content":"hel"`,
		`"content":"lo"`,
		`"finish_reason":"stop"`,
		"data: [DONE]",
	} {
		if !strings.Contains(text, want) {
			t.Fatalf("stream tidak mengandung %q:\n%s", want, text)
		}
	}
	if strings.Index(text, `"content":"hel"`) > strings.Index(text, `"content":"lo"`) {
		t.Fatalf("urutan delta salah:\n%s", text)
	}
}

func TestChatCompletionsStreamUnsupported(t *testing.T) {
	ts := newChatServer(t, &chatFakeInfer{}) // tanpa InferStream

	resp := postChat(t, ts.URL, `{"messages":[{"role":"user","content":"hi"}],"stream":true}`)
	if resp.StatusCode != http.StatusNotImplemented {
		t.Fatalf("status=%d want 501", resp.StatusCode)
	}
	var env chatErrorEnvelope
	if err := json.NewDecoder(resp.Body).Decode(&env); err != nil {
		t.Fatal(err)
	}
	if env.Error.Code != "streaming_not_supported" {
		t.Fatalf("error=%+v", env.Error)
	}
}
