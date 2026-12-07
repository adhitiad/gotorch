package serving

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"testing"
)

func FuzzDecodeInferRequest(f *testing.F) {
	f.Add([]byte(`{"input":{"prompt":"hi"}}`))
	f.Add([]byte(`{"input":null}`))
	f.Add([]byte(`{}`))
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 4096 {
			return
		}
		req := httptest.NewRequest(http.MethodPost, "/v1/infer", bytes.NewReader(data))
		rec := httptest.NewRecorder()
		_, _ = decodeInferRequest(rec, req, 4096)
	})
}
