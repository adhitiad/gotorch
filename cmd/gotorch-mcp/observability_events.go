// Package main — observability_events.go mengimplementasikan
// list_runtime_events TASK_47 T47.2: daftar terbatas event audit alat
// runtime MCP milik pemanggil yang tersimpan. Sumbernya adalah LogRecord
// TASK_21 TASK_46 yang sudah diredaksi Logger sebelum sink; ring di sini
// hanya retensi adapter berbatas dari record yang sudah aman itu — bukan
// log runtime umum dan bukan penjelajah log mentah. Proyeksi respons
// memakai allowlist field audit sehingga correlation, trace, dan payload
// tidak pernah terekspos.
package main

import (
	"context"
	"encoding/json"
	"io"
	"sort"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/observability"
)

// Batas paginasi list_runtime_events. Snapshot ring dibatasi kapasitas
// retensi, halaman dibatasi di sini, dan respons akhir dibatasi cap output
// alat runtime existing (64 KiB, tolak utuh).
const (
	defaultRuntimeEventsLimit = 20
	maxRuntimeEventsLimit     = 50
	maxRuntimeEventsOffset    = 256
)

// boundedAuditRing adalah ring in-process berbatas record audit yang sudah
// diredaksi. Record disalin dalam (termasuk map Fields) saat Emit sehingga
// pemanggil tidak dapat mengubah isi tersimpan lewat referensi bersama.
type boundedAuditRing struct {
	mu       sync.Mutex
	capacity int
	records  []observability.LogRecord
}

func newBoundedAuditRing(capacity int) *boundedAuditRing {
	if capacity < minRetainedRuns {
		capacity = minRetainedRuns
	}
	if capacity > maxRetainedRuns {
		capacity = maxRetainedRuns
	}
	return &boundedAuditRing{capacity: capacity}
}

func newBoundedAuditRingForPolicy(policy *RuntimePolicy) *boundedAuditRing {
	capacity, _ := clampedRetention(policy)
	return newBoundedAuditRing(capacity)
}

// Emit mengimplementasikan observability.LogSink.
func (r *boundedAuditRing) Emit(record observability.LogRecord) error {
	if r == nil {
		return nil
	}
	copied := record
	if record.Fields != nil {
		copied.Fields = make(map[string]any, len(record.Fields))
		for key, value := range record.Fields {
			copied.Fields[key] = value
		}
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if len(r.records) >= r.capacity {
		// Drop-oldest: salin slice agar backing array lama tidak tumbuh.
		r.records = append([]observability.LogRecord(nil), r.records[1:]...)
	}
	r.records = append(r.records, copied)
	return nil
}

// snapshot mengembalikan salinan record tersimpan terlama→terbaru.
func (r *boundedAuditRing) snapshot() []observability.LogRecord {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]observability.LogRecord, len(r.records))
	for i, record := range r.records {
		copied := record
		if record.Fields != nil {
			copied.Fields = make(map[string]any, len(record.Fields))
			for key, value := range record.Fields {
				copied.Fields[key] = value
			}
		}
		out[i] = copied
	}
	return out
}

func (r *boundedAuditRing) len() int {
	if r == nil {
		return 0
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return len(r.records)
}

// multiLogSink meneruskan satu record yang sudah diredaksi ke beberapa
// sink secara berurutan. Sink nil dilewati; error pertama dikembalikan
// (Logger mengaitkannya sebagai kegagalan sink tanpa mengubah hasil).
// Ring audit tidak pernah error.
type multiLogSink struct {
	sinks []observability.LogSink
}

func (s multiLogSink) Emit(record observability.LogRecord) error {
	var firstErr error
	for _, sink := range s.sinks {
		if sink == nil {
			continue
		}
		if err := sink.Emit(record); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

// newAuditTeeLogger membuat Logger audit produksi: record teredaksi
// diteruskan ke JSONSink stderr existing dan ke ring retensi adapter
// (bila terikat) untuk list_runtime_events.
func newAuditTeeLogger(ring *boundedAuditRing, stderr io.Writer) *observability.Logger {
	sinks := []observability.LogSink{&observability.JSONSink{Writer: stderr}}
	if ring != nil {
		sinks = append(sinks, ring)
	}
	logger, err := observability.NewLogger(multiLogSink{sinks: sinks}, observability.LevelInfo)
	if err != nil {
		return nil
	}
	return logger
}

// AuditRing mengembalikan ring retensi audit terikat server (nil bila
// server tidak dibangun lewat konstruktor runtime). Wiring main
// memasang ring yang sama sebagai sink kedua Logger audit.
func (s *Server) AuditRing() *boundedAuditRing {
	if s == nil {
		return nil
	}
	return s.auditRing
}

// runtimeEventProjection adalah proyeksi allowlist satu event audit.
// Correlation dan trace sengaja tidak disertakan; principal tidak
// disertakan karena selalu sama dengan pemanggil.
type runtimeEventProjection struct {
	Time          time.Time                   `json:"time"`
	Level         observability.Level         `json:"level"`
	Message       string                      `json:"message"`
	Stage         observability.Stage         `json:"stage,omitempty"`
	Phase         observability.Phase         `json:"phase,omitempty"`
	ErrorCategory observability.ErrorCategory `json:"error_category,omitempty"`
	DurationMS    int64                       `json:"duration_ms"`
	Fields        map[string]any              `json:"fields"`
}

// runtimeEventsResult adalah envelope respons list_runtime_events. Total
// adalah jumlah event milik pemanggil dalam retensi saat snapshot diambil.
type runtimeEventsResult struct {
	Events []runtimeEventProjection `json:"events"`
	Count  int                      `json:"count"`
	Total  int                      `json:"total"`
}

type listRuntimeEventsArgs struct {
	Limit  int `json:"limit,omitempty"`
	Offset int `json:"offset,omitempty"`
}

var runtimeEventFieldAllowlist = []string{"tool", "decision", "reason", "alias", "tokens_generated"}

func projectRuntimeEvent(record observability.LogRecord) runtimeEventProjection {
	fields := make(map[string]any, len(runtimeEventFieldAllowlist))
	for _, key := range runtimeEventFieldAllowlist {
		if value, ok := record.Fields[key]; ok {
			fields[key] = value
		}
	}
	return runtimeEventProjection{
		Time:          record.Time,
		Level:         record.Level,
		Message:       record.Message,
		Stage:         record.Stage,
		Phase:         record.Phase,
		ErrorCategory: record.ErrorCategory,
		DurationMS:    record.DurationMS,
		Fields:        fields,
	}
}

func (s *Server) callListRuntimeEvents(ctx context.Context, rawArgs json.RawMessage) map[string]any {
	var args listRuntimeEventsArgs
	if err := strictUnmarshal(rawArgs, &args); err != nil {
		return toolTextResult("invalid arguments: "+err.Error(), true)
	}
	if !s.runtimeAllowed(ctx, "list_runtime_events") {
		return runtimeDeniedResult()
	}
	limit := args.Limit
	if limit == 0 {
		limit = defaultRuntimeEventsLimit
	}
	if limit < 1 || limit > maxRuntimeEventsLimit || args.Offset < 0 || args.Offset > maxRuntimeEventsOffset {
		return toolTextResult("invalid arguments: limit must be between 1 and 50 and offset between 0 and 256", true)
	}
	if s.auditRing == nil {
		return runtimeJSONResult(runtimeEventsResult{
			Events: []runtimeEventProjection{},
			Count:  0,
			Total:  0,
		})
	}
	caller, _ := runtimeCallerFromContext(ctx)
	records := s.auditRing.snapshot()
	own := make([]observability.LogRecord, 0, len(records))
	for _, record := range records {
		if principal, _ := record.Fields["principal"].(string); principal == caller.Principal && caller.Principal != "" {
			own = append(own, record)
		}
	}
	// Terbaru lebih dulu; snapshot ring sudah terurut waktu simpan, dibalik
	// stabil tanpa membaca klaim waktu dari record itu sendiri.
	sort.SliceStable(own, func(i, j int) bool { return i > j })
	total := len(own)
	var page []observability.LogRecord
	if args.Offset < total {
		end := args.Offset + limit
		if end > total {
			end = total
		}
		page = own[args.Offset:end]
	}
	events := make([]runtimeEventProjection, 0, len(page))
	for _, record := range page {
		events = append(events, projectRuntimeEvent(record))
	}
	return runtimeJSONResult(runtimeEventsResult{
		Events: events,
		Count:  len(events),
		Total:  total,
	})
}
