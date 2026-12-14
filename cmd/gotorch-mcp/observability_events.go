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

// boundedAuditRing adalah ring buffer sirkular in-process berbatas
// record audit yang sudah diredaksi (pola MemoryRecorder TASK_21):
// Emit O(1), record terlama tertimpa saat penuh. Record disalin dalam
// (termasuk map Fields) saat Emit sehingga pemanggil tidak dapat
// mengubah isi tersimpan lewat referensi bersama.
type boundedAuditRing struct {
	mu       sync.Mutex
	capacity int
	records  []observability.LogRecord
	next     int
	stored   int
}

func newBoundedAuditRing(capacity int) *boundedAuditRing {
	if capacity < minRetainedRuns {
		capacity = minRetainedRuns
	}
	if capacity > maxRetainedRuns {
		capacity = maxRetainedRuns
	}
	return &boundedAuditRing{capacity: capacity, records: make([]observability.LogRecord, capacity)}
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
	if len(r.records) == 0 {
		// Nilai nol ring diinisialisasi malas: kapasitas preset yang sah
		// dipertahankan (di-clamp), bukan ditimpa ke minimum.
		if r.capacity < minRetainedRuns {
			r.capacity = minRetainedRuns
		}
		if r.capacity > maxRetainedRuns {
			r.capacity = maxRetainedRuns
		}
		r.records = make([]observability.LogRecord, r.capacity)
	}
	// Ring yang sudah teralokasi adalah kebenaran kapasitasnya sendiri;
	// field capacity tidak boleh menunjuk di luar slice teralokasi.
	r.capacity = len(r.records)
	r.records[r.next] = copied
	r.next = (r.next + 1) % r.capacity
	if r.stored < r.capacity {
		r.stored++
	}
	return nil
}

// snapshot mengembalikan salinan record tersimpan terlama→terbaru.
func (r *boundedAuditRing) snapshot() []observability.LogRecord {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.stored == 0 || len(r.records) == 0 {
		return []observability.LogRecord{}
	}
	r.capacity = len(r.records)
	out := make([]observability.LogRecord, 0, r.stored)
	start := (r.next - r.stored + r.capacity) % r.capacity
	for i := 0; i < r.stored; i++ {
		record := r.records[(start+i)%r.capacity]
		copied := record
		if record.Fields != nil {
			copied.Fields = make(map[string]any, len(record.Fields))
			for key, value := range record.Fields {
				copied.Fields[key] = value
			}
		}
		out = append(out, copied)
	}
	return out
}

func (r *boundedAuditRing) len() int {
	if r == nil {
		return 0
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.stored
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
	if observabilityCtxCancelled(ctx) {
		return toolTextResult(runtimeRequestCancelled, true)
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
	// Terbaru lebih dulu; snapshot ring sudah terurut waktu simpan,
	// dibalik eksplisit tanpa membaca klaim waktu dari record itu sendiri.
	for i, j := 0, len(own)-1; i < j; i, j = i+1, j-1 {
		own[i], own[j] = own[j], own[i]
	}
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
