package gateway

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

var errResponseTooLarge = errors.New("gateway: response too large")

type chatChunk struct {
	ID      string       `json:"id"`
	Object  string       `json:"object"`
	Created int64        `json:"created"`
	Model   string       `json:"model"`
	Choices []chatChoice `json:"choices"`
}

// sseWriter menulis event SSE dengan batas byte respons total. Backend
// yang menyalahi kontrak emit sinkron tetap aman karena write diserialkan
// mutex.
type sseWriter struct {
	w       http.ResponseWriter
	flusher http.Flusher
	mu      sync.Mutex
	max     int64
	bytes   int64
	tooBig  bool
	// ctx stream: pembatalannya memasang deadline tulis lampau lewat
	// ResponseController sehingga write yang menggantung pada klien
	// lambat terlepas, bukan mengunci produser/relay selamanya.
	ctx       context.Context
	watchOnce sync.Once
	stopWatch func() bool
}

func (s *sseWriter) armWriteDeadlineWatcher() {
	if s.ctx == nil {
		return
	}
	s.watchOnce.Do(func() {
		s.stopWatch = context.AfterFunc(s.ctx, func() {
			_ = http.NewResponseController(s.w).SetWriteDeadline(time.Unix(0, 1))
		})
	})
}

// disarmWriteDeadlineWatcher menghentikan watcher deadline tulis dan,
// bila ctx stream masih hidup (penyelesaian normal), membersihkan
// deadline lampau yang mungkin sudah terpasang. Tanpa pembersihan ini,
// cancel() defer di handler HTTP dapat memicu watcher tepat sebelum
// net/http menulis chunk terminator respons, sehingga terminator
// gagal dan klien menerima unexpected EOF pada stream yang sukses.
// Bila ctx sudah batal (klien pergi/timeout), deadline lampau
// dipertahankan agar writer menggantung lain tetap terlepas.
func (s *sseWriter) disarmWriteDeadlineWatcher() {
	if s.stopWatch != nil {
		s.stopWatch()
	}
	if s.ctx != nil && s.ctx.Err() != nil {
		return
	}
	_ = http.NewResponseController(s.w).SetWriteDeadline(time.Time{})
}

// writeEvent menulis satu event SSE di bawah mu. Semua jalur
// penulisan (emit dari backend, event error terminal, chunk akhir)
// wajib terserialisasi di sini: goroutine emit yang ditinggalkan
// relay stream router dapat masih berada di dalam write yang
// terblokir saat jalur error terminal berjalan pada goroutine lain,
// dan ResponseWriter tidak aman untuk penulisan konkuren. Pemanggil
// yang sudah memegang mu memakai writeEventLocked.
func (s *sseWriter) writeEvent(event string, value any) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.writeEventLocked(event, value)
}

func (s *sseWriter) writeEventLocked(event string, value any) error {
	s.armWriteDeadlineWatcher()
	if s.ctx != nil {
		if err := s.ctx.Err(); err != nil {
			return err
		}
	}
	data, err := json.Marshal(value)
	if err != nil {
		return err
	}
	if event != "" {
		if _, err := fmt.Fprintf(s.w, "event: %s\n", event); err != nil {
			return err
		}
	}
	if _, err := fmt.Fprintf(s.w, "data: %s\n\n", data); err != nil {
		return err
	}
	s.flusher.Flush()
	return nil
}

func (s *sseWriter) writeDone() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.writeDoneLocked()
}

func (s *sseWriter) writeDoneLocked() error {
	s.armWriteDeadlineWatcher()
	if s.ctx != nil {
		if err := s.ctx.Err(); err != nil {
			return err
		}
	}
	_, err := fmt.Fprint(s.w, "data: [DONE]\n\n")
	if err == nil {
		s.flusher.Flush()
	}
	return err
}

// serveChatStream menjalankan satu chat streaming. Semantik terminal:
// sukses diakhiri chunk finish_reason lalu [DONE]; kegagalan setelah
// stream mulai dikirim sebagai event error generik tanpa [DONE];
// disconnect klien menghentikan backend lewat ctx dan tidak menulis lagi.
func (s *Server) serveChatStream(w http.ResponseWriter, r *http.Request, ctx context.Context, modelID string, maxTokens int, generate func(ctx context.Context, emit func(delta string) error) (Usage, error), done func(ok bool)) bool {
	flusher, ok := w.(http.Flusher)
	if !ok {
		done(false)
		writeError(w, r, http.StatusInternalServerError, "internal_error", "internal_error", "streaming not supported by transport")
		return false
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)
	flusher.Flush()

	sw := &sseWriter{w: w, flusher: flusher, max: s.cfg.MaxResponseBytes, ctx: ctx}
	defer sw.disarmWriteDeadlineWatcher()
	// ID dan waktu chunk diisi lewat pembungkus emit agar sseWriter tetap
	// generik terhadap isi.
	baseID := "chatcmpl-" + requestID(r)
	created := time.Now().Unix()
	emit := func(delta string) error {
		if delta == "" {
			return nil
		}
		sw.mu.Lock()
		defer sw.mu.Unlock()
		sw.bytes += int64(len(delta))
		if sw.max > 0 && sw.bytes > sw.max {
			sw.tooBig = true
			return errResponseTooLarge
		}
		chunk := chatChunk{
			ID: baseID, Object: "chat.completion.chunk", Created: created, Model: modelID,
			Choices: []chatChoice{{Index: 0, Delta: &deltaJSON{Content: delta}}},
		}
		return sw.writeEventLocked("", chunk)
	}

	usage, err := generate(ctx, emit)
	if err != nil {
		done(false)
		// tooBig ditulis emit di bawah mu; baca snapshot di bawah mu
		// yang sama (goroutine emit yang ditinggalkan relay dapat
		// masih menulis saat ini).
		sw.mu.Lock()
		tooBig := sw.tooBig
		sw.mu.Unlock()
		code, message := "internal_error", "internal error"
		errType := "internal_error"
		switch {
		case tooBig:
			code, message, errType = "response_too_large", "response too large", "invalid_request_error"
		case errors.Is(err, errs.ErrResourceExhausted):
			code, message, errType = "limit_exceeded", "request exceeds configured limit", "rate_limit_error"
		case ctx.Err() != nil:
			// Termasuk disconnect klien: tulis best-effort (koneksi
			// mungkin sudah mati, kegagalan tulis diabaikan).
			code, message, errType = "request_cancelled", "request cancelled", "invalid_request_error"
		}
		_ = sw.writeEvent("error", errorEnvelope{Error: errorObject{
			Message: message, Type: errType, Code: code, RequestID: requestID(r),
		}})
		return false
	}

	usage = usage.normalized()
	finish := finishReason(usage, maxTokens)
	sw.mu.Lock()
	finalErr := sw.writeEventLocked("", chatChunk{
		ID: baseID, Object: "chat.completion.chunk", Created: created, Model: modelID,
		Choices: []chatChoice{{Index: 0, Delta: &deltaJSON{}, FinishReason: &finish}},
	})
	if finalErr == nil {
		finalErr = sw.writeDoneLocked()
	}
	sw.mu.Unlock()
	done(finalErr == nil)
	return finalErr == nil
}
