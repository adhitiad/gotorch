// Package hybrid menyediakan manajemen memori host-device tanpa CGo:
// arena memori host page-locked (pinned) dengan alokasi berbatas, borrow
// zero-copy melalui accelerator.BorrowedBuffer, dan penahanan masa hidup
// selama pekerjaan device asinkron belum selesai.
package hybrid

import (
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
)

// HostDevice adalah identitas CPU eksplisit untuk placement pinned.
var HostDevice = accelerator.Device{Kind: accelerator.DeviceKindCPU, ID: "cpu:0"}

// Default limits sengaja berbatas; pemanggil harus memilih batas eksplisit
// untuk beban yang lebih besar.
const (
	DefaultMaxBytes    int64 = 64 << 20
	DefaultMaxBuffers        = 256
	DefaultMaxOps            = 64
	DefaultSlabBytes   int64 = 64 << 10
	DefaultAlignment   int64 = 256
	maxPinnedAlignment int64 = 1 << 20
)

// Config mengatur batas akuntansi, ukuran slab minimum, dan alignment
// alokasi arena pinned.
type Config struct {
	Limits    accelerator.ResourceLimits
	SlabBytes int64
	Alignment int64
}

// DefaultConfig mengembalikan konfigurasi pinned arena yang berbatas.
func DefaultConfig() Config {
	return Config{
		Limits: accelerator.ResourceLimits{
			MaxBytes:      DefaultMaxBytes,
			MaxBuffers:    DefaultMaxBuffers,
			MaxOperations: DefaultMaxOps,
		},
		SlabBytes: DefaultSlabBytes,
		Alignment: DefaultAlignment,
	}
}

// Validate memeriksa batas, alignment, dan ukuran slab.
func (c Config) Validate() error {
	if err := c.Limits.Validate(); err != nil {
		return fmt.Errorf("hybrid limits: %w", err)
	}
	if c.Alignment <= 0 || c.Alignment > maxPinnedAlignment || c.Alignment&(c.Alignment-1) != 0 {
		return fmt.Errorf("%w: pinned alignment %d must be a power of two in [1,%d]", errs.ErrInvalidArgument, c.Alignment, maxPinnedAlignment)
	}
	if c.SlabBytes < c.Alignment || c.SlabBytes > maxPinnedAlignment*1024 {
		return fmt.Errorf("%w: pinned slab bytes %d out of range", errs.ErrInvalidArgument, c.SlabBytes)
	}
	return nil
}

// span adalah rentang byte setengah terbuka [start,end) di dalam satu slab.
type span struct {
	start int64
	end   int64
}

type slab struct {
	region *pinnedRegion
	data   []byte
	free   []span
	active int
}

// Arena mengelola slab memori host pinned dan akuntansi budget. Semua buffer
// yang dialokasikan melekat pada arena ini dan wajib ditutup melalui Close.
type Arena struct {
	mu     sync.Mutex
	config Config
	budget *accelerator.Budget
	slabs  []*slab
	closed bool
}

// NewArena membuat arena pinned dengan konfigurasi tervalidasi. Tidak ada
// alokasi OS sampai buffer pertama diminta.
func NewArena(config Config) (*Arena, error) {
	if err := config.Validate(); err != nil {
		return nil, err
	}
	budget, err := accelerator.NewBudget(config.Limits)
	if err != nil {
		return nil, err
	}
	return &Arena{config: config, budget: budget}, nil
}

// Usage mengembalikan snapshot pemakaian budget arena.
func (a *Arena) Usage() accelerator.ResourceUsage {
	if a == nil {
		return accelerator.ResourceUsage{}
	}
	return a.budget.Usage()
}

// Close menandai arena tertutup dan melepas slab yang sudah tidak memiliki
// buffer aktif. Buffer yang masih hidup tetap valid sampai masing-masing
// ditutup; slab terakhir dilepas saat buffer terakhir pada slab itu ditutup.
// Close idempoten dan tidak memblokir buffer yang masih dipinjam.
func (a *Arena) Close() error {
	if a == nil {
		return errs.ErrInvalidArgument
	}
	a.mu.Lock()
	if a.closed {
		a.mu.Unlock()
		return nil
	}
	a.closed = true
	var release []*slab
	kept := a.slabs[:0]
	for _, s := range a.slabs {
		if s.active == 0 {
			release = append(release, s)
			continue
		}
		kept = append(kept, s)
	}
	a.slabs = kept
	a.mu.Unlock()
	return releaseSlabs(release)
}

// Allocate mengambil buffer pinned berukuran bytes. Ukuran nol ditolak agar
// tidak ada alamat fisik yang tidak terdefinisi.
func (a *Arena) Allocate(bytes int64) (*Buffer, error) {
	if a == nil {
		return nil, errs.ErrInvalidArgument
	}
	if bytes <= 0 {
		return nil, fmt.Errorf("%w: pinned allocation bytes %d must be positive", errs.ErrInvalidArgument, bytes)
	}
	a.mu.Lock()
	if a.closed {
		a.mu.Unlock()
		return nil, fmt.Errorf("%w: pinned arena is closed", errs.ErrInvalidState)
	}
	request := accelerator.ResourceRequest{Bytes: bytes, Buffers: 1}
	if err := a.budget.Reserve(request); err != nil {
		a.mu.Unlock()
		return nil, err
	}
	s, start, end, err := a.allocateLocked(bytes)
	if err != nil {
		_ = a.budget.Release(request)
		a.mu.Unlock()
		return nil, err
	}
	s.active++
	a.mu.Unlock()
	descriptor := accelerator.BufferDescriptor{
		Placement: accelerator.Placement{Device: HostDevice, Kind: accelerator.PlacementPinned},
		Ownership: accelerator.OwnershipAdapter,
		Bytes:     bytes,
	}
	return newBuffer(a, s, start, end, descriptor), nil
}

func (a *Arena) allocateLocked(bytes int64) (*slab, int64, int64, error) {
	for _, s := range a.slabs {
		if start, end, ok := takeSpan(s, bytes, a.config.Alignment); ok {
			return s, start, end, nil
		}
	}
	minimum := a.config.SlabBytes
	needed, ok := addOverflow(bytes, a.config.Alignment)
	if !ok {
		return nil, 0, 0, errs.ErrShapeOverflow
	}
	if needed > minimum {
		minimum = needed
	}
	slabBytes, ok := roundUp(minimum, osPageSize())
	if !ok {
		return nil, 0, 0, errs.ErrShapeOverflow
	}
	if slabBytes <= 0 {
		return nil, 0, 0, errs.ErrShapeOverflow
	}
	region, err := allocatePinnedRegion(slabBytes)
	if err != nil {
		return nil, 0, 0, fmt.Errorf("%w: %v", errs.ErrResourceExhausted, err)
	}
	s := &slab{region: region, data: region.data, free: []span{{start: 0, end: slabBytes}}}
	start, end, ok := takeSpan(s, bytes, a.config.Alignment)
	if !ok {
		_ = region.release()
		return nil, 0, 0, errs.ErrResourceExhausted
	}
	a.slabs = append(a.slabs, s)
	return s, start, end, nil
}

func takeSpan(s *slab, bytes, alignment int64) (int64, int64, bool) {
	for i, f := range s.free {
		start, ok := roundUp(f.start, alignment)
		if !ok || start > f.end {
			continue
		}
		end, ok := addOverflow(start, bytes)
		if !ok || end > f.end {
			continue
		}
		replacement := make([]span, 0, len(s.free)+1)
		replacement = append(replacement, s.free[:i]...)
		if start > f.start {
			replacement = append(replacement, span{start: f.start, end: start})
		}
		if end < f.end {
			replacement = append(replacement, span{start: end, end: f.end})
		}
		replacement = append(replacement, s.free[i+1:]...)
		s.free = replacement
		return start, end, true
	}
	return 0, 0, false
}

// releaseLocked mengembalikan span ke slab dan melepas slab bila arena sudah
// ditutup dan tidak ada buffer lain di slab tersebut.
func (a *Arena) releaseLocked(s *slab, start, end int64) (*slab, bool) {
	s.free = insertSpan(s.free, span{start: start, end: end})
	s.active--
	if !a.closed || s.active > 0 {
		return nil, false
	}
	for i, candidate := range a.slabs {
		if candidate == s {
			a.slabs = append(a.slabs[:i], a.slabs[i+1:]...)
			break
		}
	}
	return s, true
}

func insertSpan(free []span, add span) []span {
	out := make([]span, 0, len(free)+1)
	inserted := false
	for _, f := range free {
		if !inserted && add.start < f.start {
			out = append(out, add)
			inserted = true
		}
		out = append(out, f)
	}
	if !inserted {
		out = append(out, add)
	}
	merged := out[:0]
	for _, f := range out {
		if n := len(merged); n > 0 && merged[n-1].end == f.start {
			merged[n-1].end = f.end
			continue
		}
		merged = append(merged, f)
	}
	return merged
}

func releaseSlabs(slabs []*slab) error {
	var firstErr error
	for _, s := range slabs {
		if s == nil || s.region == nil {
			continue
		}
		if err := s.region.release(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	if firstErr != nil {
		return fmt.Errorf("%w: release pinned slab: %v", errs.ErrInvalidState, firstErr)
	}
	return nil
}

func addOverflow(a, b int64) (int64, bool) {
	if b > 0 && a > int64(^uint64(0)>>1)-b {
		return 0, false
	}
	return a + b, true
}

func roundUp(value, alignment int64) (int64, bool) {
	if value < 0 || alignment <= 0 {
		return 0, false
	}
	rem := value % alignment
	if rem == 0 {
		return value, true
	}
	return addOverflow(value, alignment-rem)
}
