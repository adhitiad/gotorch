package gateway_test

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"

	"github.com/adhitiad/gotorch/src/gateway"
)

func ExampleServer_Handler() {
	backend := gateway.FuncChatBackend{
		GenerateFn: func(_ context.Context, prompt string, _ int) (string, gateway.Usage, error) {
			return "hello from gateway", gateway.Usage{PromptTokens: 2, CompletionTokens: 3}, nil
		},
	}
	srv, err := gateway.NewServer([]gateway.Model{{ID: "demo", Chat: backend}}, gateway.Config{})
	if err != nil {
		panic(err)
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"model":"demo","messages":[{"role":"user","content":"hi"}],"max_tokens":8}`))
	if err != nil {
		panic(err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	fmt.Println(resp.StatusCode, strings.Contains(string(body), "hello from gateway"))
	// Output: 200 true
}
