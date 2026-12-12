package audit

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
)

const defaultMaxEvents = 8192

// Config mengonfigurasi Store. Retensi adalah jumlah event
// maksimum yang dipertahankan; nol berarti bawaan (8192).
// Aplikasi yang membutuhkan retensi lebih panjang mengekspor
// record secara berkala sebelum penggusuran FIFO.
type Config struct {
	MaxEvents int
	Now       func() time.Time
}

// Head adalah kepala rantai saat ini untuk penjangkaran eksternal:
// operator mencocokkan Sequence+Hash ini dengan salinan ekspor
// terakhirnya untuk mendeteksi pemotongan ekor atau penggantian
// seluruh store.
type Head struct {
	Sequence   uint64 `json:"sequence"`
	Hash       string `json:"hash"`
	AnchorHash string `json:"anchor_hash"`
	Retained   int    `json:"retained"`
	Evicted    uint64 `json:"evicted"`
}

// Stats adalah counter operasional store.
type Stats struct {
	Recorded   uint64
	Duplicates uint64
	Retained   int
	Evicted    uint64
}

// Filter menyaring pembacaan Events. Field nol berarti tanpa
// filter pada dimensi itu. Limit positif membatasi jumlah
// hasil; nol berarti semua yang dipertahankan dan cocok.
type Filter struct {
	TenantID identity.TenantID
	Category Category
	Action   string
	Outcome  Outcome
	Since    time.Time
	Until    time.Time
	Limit    int
}

// Store adalah audit log terbatas dengan hash chain. Aman untuk
// pemakaian bersamaan.
type Store struct {
	mu        sync.Mutex
	now       func() time.Time
	maxEvents int
	events    []Event
	byID      map[string]uint64
	lastSeq   uint64
	lastHash  string
	anchor    string
	recorded  uint64
	dupes     uint64
	evicted   uint64
}

// NewStore membuat store kosong tervalidasi.
func NewStore(cfg Config) (*Store, error) {
	if cfg.MaxEvents < 0 {
		return nil, fmt.Errorf("%w: audit max events must not be negative", errs.ErrInvalidArgument)
	}
	now := cfg.Now
	if now == nil {
		now = time.Now
	}
	maxEvents := cfg.MaxEvents
	if maxEvents == 0 {
		maxEvents = defaultMaxEvents
	}
	return &Store{
		now:       now,
		maxEvents: maxEvents,
		byID:      make(map[string]uint64),
	}, nil
}

// Append mencatat satu record: menetapkan sequence monoton,
// prev-hash, dan hash, lalu mempertahankan EventID bila
// diberikan. EventID yang sudah dipertahankan dengan isi identik
// mengembalikan event tersimpan dengan Duplicate=true pada
// panggilan kedua. EventID yang sama dengan isi berbeda ditolak
// sebagai konflik agar record tidak hilang diam-diam.
func (s *Store) Append(ctx context.Context, rec Record) (Event, AppendResult, error) {
	if s == nil {
		return Event{}, AppendResult{}, fmt.Errorf("%w: nil audit store", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return Event{}, AppendResult{}, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return Event{}, AppendResult{}, fmt.Errorf("audit append: %w", err)
	}
	if err := rec.Validate(); err != nil {
		return Event{}, AppendResult{}, err
	}
	if rec.SchemaVersion == 0 {
		rec.SchemaVersion = CurrentSchemaVersion
	}
	if rec.EventID == "" {
		id, err := randomEventID()
		if err != nil {
			return Event{}, AppendResult{}, err
		}
		rec.EventID = id
	}
	timestampProvided := !rec.Timestamp.IsZero()
	if !timestampProvided {
		rec.Timestamp = s.now()
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	if seq, ok := s.byID[rec.EventID]; ok {
		if existing := s.findLocked(seq); existing != nil {
			same, err := sameAppendContent(existing.Record, rec, timestampProvided)
			if err != nil {
				return Event{}, AppendResult{}, fmt.Errorf("audit compare: %w", err)
			}
			if !same {
				return Event{}, AppendResult{}, fmt.Errorf("%w: audit event ID reused with different content", errs.ErrInvalidArgument)
			}
			s.dupes++
			return existing.Clone(), AppendResult{Duplicate: true}, nil
		}
	}
	s.lastSeq++
	ev := Event{Record: rec.Clone(), Sequence: s.lastSeq, PrevHash: s.lastHash}
	hash, err := ev.computeHash()
	if err != nil {
		return Event{}, AppendResult{}, fmt.Errorf("audit hash: %w", err)
	}
	ev.Hash = hash
	s.lastSeq = ev.Sequence
	s.lastHash = ev.Hash
	s.events = append(s.events, ev)
	s.byID[ev.EventID] = ev.Sequence
	s.recorded++
	s.evictLocked()
	return ev.Clone(), AppendResult{}, nil
}

// AppendResult melaporkan hasil satu Append.
type AppendResult struct {
	Duplicate bool
}

func (s *Store) findLocked(seq uint64) *Event {
	for i := range s.events {
		if s.events[i].Sequence == seq {
			return &s.events[i]
		}
	}
	return nil
}

// sameAppendContent membandingkan record replay dengan record
// tersimpan. Timestamp diabaikan bila pemanggil tidak memasoknya
// (Append yang mengisi jam store), dan perbandingan memakai encoding
// JSON agar peta details nil dan kosong diperlakukan sama.
func sameAppendContent(existing, incoming Record, timestampProvided bool) (bool, error) {
	if timestampProvided && !existing.Timestamp.Equal(incoming.Timestamp) {
		return false, nil
	}
	a, b := existing, incoming
	a.Timestamp = time.Time{}
	b.Timestamp = time.Time{}
	aJSON, err := json.Marshal(a)
	if err != nil {
		return false, err
	}
	bJSON, err := json.Marshal(b)
	if err != nil {
		return false, err
	}
	return bytes.Equal(aJSON, bJSON), nil
}

func (s *Store) evictLocked() {
	for len(s.events) > s.maxEvents {
		oldest := s.events[0]
		s.events = s.events[1:]
		s.anchor = oldest.Hash
		delete(s.byID, oldest.EventID)
		s.evicted++
	}
	if len(s.events) > 0 && s.maxEvents <= int(^uint(0)>>1)/4 && cap(s.events) > 4*s.maxEvents {
		kept := make([]Event, len(s.events))
		copy(kept, s.events)
		s.events = kept
	}
}

// Verify memvalidasi rantai hash atas record yang dipertahankan,
// berjangkar pada hash record tergusur terakhir (atau genesis).
// Mengembalikan ErrIntegrityMismatch dengan sequence pertama
// yang rusak.
func (s *Store) Verify(ctx context.Context) error {
	if ctx == nil {
		return fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return fmt.Errorf("audit verify: %w", err)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	prev := s.anchor
	for i := range s.events {
		ev := s.events[i]
		if ev.PrevHash != prev {
			return fmt.Errorf("%w: sequence %d prev-hash link broken", ErrIntegrityMismatch, ev.Sequence)
		}
		computed, err := ev.computeHash()
		if err != nil {
			return fmt.Errorf("audit verify hash: %w", err)
		}
		if computed != ev.Hash {
			return fmt.Errorf("%w: sequence %d hash mismatch", ErrIntegrityMismatch, ev.Sequence)
		}
		prev = ev.Hash
	}
	return nil
}

// Head mengembalikan kepala rantai saat ini.
func (s *Store) Head() Head {
	s.mu.Lock()
	defer s.mu.Unlock()
	return Head{
		Sequence:   s.lastSeq,
		Hash:       s.lastHash,
		AnchorHash: s.anchor,
		Retained:   len(s.events),
		Evicted:    s.evicted,
	}
}

// Stats mengembalikan counter store.
func (s *Store) Stats() Stats {
	s.mu.Lock()
	defer s.mu.Unlock()
	return Stats{
		Recorded:   s.recorded,
		Duplicates: s.dupes,
		Retained:   len(s.events),
		Evicted:    s.evicted,
	}
}

// Events mengembalikan salinan record yang cocok dengan filter
// dalam urutan sequence menaik.
func (s *Store) Events(filter Filter) []Event {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]Event, 0, len(s.events))
	for _, ev := range s.events {
		if filter.TenantID != "" && ev.TenantID != filter.TenantID {
			continue
		}
		if filter.Category != "" && ev.Category != filter.Category {
			continue
		}
		if filter.Action != "" && string(ev.Action) != filter.Action {
			continue
		}
		if filter.Outcome != "" && ev.Outcome != filter.Outcome {
			continue
		}
		if !filter.Since.IsZero() && ev.Timestamp.Before(filter.Since) {
			continue
		}
		if !filter.Until.IsZero() && ev.Timestamp.After(filter.Until) {
			continue
		}
		out = append(out, ev.Clone())
		if filter.Limit > 0 && len(out) >= filter.Limit {
			break
		}
	}
	return out
}

// Export menulis seluruh record yang dipertahankan sebagai JSON
// Lines dalam urutan sequence. Ekspor adalah snapshot; pembaca
// memverifikasi integritas dengan Verify pada store yang sama
// atau dengan mencocokkan Head yang diekspor aplikasi.
func (s *Store) Export(ctx context.Context, w io.Writer) error {
	if ctx == nil {
		return fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if w == nil {
		return fmt.Errorf("%w: audit export writer is required", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return fmt.Errorf("audit export: %w", err)
	}
	encoder := json.NewEncoder(w)
	for _, ev := range s.Events(Filter{}) {
		if err := ctx.Err(); err != nil {
			return fmt.Errorf("audit export: %w", err)
		}
		if err := encoder.Encode(ev); err != nil {
			return fmt.Errorf("audit export encode: %w", err)
		}
	}
	return nil
}

func randomEventID() (string, error) {
	var buf [16]byte
	if _, err := rand.Read(buf[:]); err != nil {
		return "", fmt.Errorf("generate audit event ID: %w", err)
	}
	return "audit-" + hex.EncodeToString(buf[:]), nil
}
