package serving

import (
	"bytes"
	"encoding/json"
	"errors"
	"net/http"
	"strings"
)

var errServingResponseTooLarge = errors.New("serving: response exceeds configured limit")

// limitedBuffer membatasi byte yang benar-benar disimpan saat encoding:
// begitu batas terlampaui, Write gagal dan buffer tidak menumbuh lagi,
// sehingga peak memory encoding dibatasi limit (bukan ukuran penuh
// nilai yang di-encode). Limit <= 0 berarti tanpa batas penyimpanan.
type limitedBuffer struct {
	bytes.Buffer
	limit    int64
	exceeded bool
}

func (b *limitedBuffer) Write(p []byte) (int, error) {
	if b.limit > 0 && int64(b.Buffer.Len())+int64(len(p)) > b.limit {
		b.exceeded = true
		return 0, errServingResponseTooLarge
	}
	return b.Buffer.Write(p)
}

// sanitizeRequestID menerima hanya ID ASCII yang terlihat dan berukuran wajar,
// sehingga nilai dari klien tidak dapat menyuntikkan baris log baru.
func sanitizeRequestID(id string) string {
	id = strings.TrimSpace(id)
	if id == "" || len(id) > 128 {
		return ""
	}
	for _, r := range id {
		if r < 0x21 || r > 0x7e {
			return ""
		}
	}
	return id
}

type statusRecorder struct {
	http.ResponseWriter
	status int
	bytes  int
}

func (r *statusRecorder) WriteHeader(code int) {
	if r.status == 0 {
		r.status = code
		r.ResponseWriter.WriteHeader(code)
	}
}

func (r *statusRecorder) Write(p []byte) (int, error) {
	if r.status == 0 {
		r.status = http.StatusOK
	}
	n, err := r.ResponseWriter.Write(p)
	r.bytes += n
	return n, err
}

func (r *statusRecorder) Unwrap() http.ResponseWriter { return r.ResponseWriter }

func (r *statusRecorder) Flush() {
	if f, ok := r.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeJSONLimited(w http.ResponseWriter, status int, v any, limit int64) {
	buf := &limitedBuffer{limit: limit}
	if err := json.NewEncoder(buf).Encode(v); err != nil {
		if buf.exceeded {
			writeJSON(w, http.StatusInternalServerError, map[string]any{"error": "response too large"})
			return
		}
		writeJSON(w, http.StatusInternalServerError, map[string]any{"error": "encode response"})
		return
	}
	if limit > 0 && int64(buf.Len()) > limit {
		writeJSON(w, http.StatusInternalServerError, map[string]any{"error": "response too large"})
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(buf.Bytes())
}
