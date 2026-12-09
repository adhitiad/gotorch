package observability

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// hardMaxMemorySamples adalah batas keras jumlah sampel tersimpan.
const hardMaxMemorySamples = 100000

// DefaultMemorySampleCapacity adalah kapasitas sampler default.
const DefaultMemorySampleCapacity = 256

// MemorySamplerOptions mengontrol sampler profil memori. Interval
// adalah pilihan eksplisit pemanggil: nol berarti hanya mode manual
// via Sample, interval positif dipakai Start.
type MemorySamplerOptions struct {
	Capacity int
	Interval time.Duration
	Now      func() time.Time
	// Collect mengizinkan injeksi kolektor deterministik pada pengujian;
	// nil berarti CollectMemoryProfile dengan jam Now.
	Collect func() MemoryProfile
}

// MemorySampler menyimpan potret memori terbaru dalam ring buffer
// berbatas. Pengumpulan mahal (lihat MemoryCollectionOverhead); sampler
// tidak pernah berjalan tanpa Start atau Sample yang diminta pemanggil.
type MemorySampler struct {
	capacity int
	interval time.Duration
	nowFn    func() time.Time
	collect  func() MemoryProfile

	mu      sync.Mutex
	samples []MemoryProfile
	next    int
	stored  int
	dropped uint64
}

// NewMemorySampler membuat sampler dengan batas tervalidasi.
func NewMemorySampler(opts MemorySamplerOptions) (*MemorySampler, error) {
	capacity := opts.Capacity
	if capacity == 0 {
		capacity = DefaultMemorySampleCapacity
	}
	if capacity < 1 || capacity > hardMaxMemorySamples {
		return nil, fmt.Errorf("%w: memory sampler capacity must be between 1 and %d", errs.ErrInvalidArgument, hardMaxMemorySamples)
	}
	if opts.Interval < 0 {
		return nil, fmt.Errorf("%w: memory sampler interval must not be negative", errs.ErrInvalidArgument)
	}
	nowFn := opts.Now
	if nowFn == nil {
		nowFn = time.Now
	}
	s := &MemorySampler{
		capacity: capacity,
		interval: opts.Interval,
		nowFn:    nowFn,
		samples:  make([]MemoryProfile, capacity),
	}
	s.collect = opts.Collect
	if s.collect == nil {
		s.collect = func() MemoryProfile {
			profile, err := CollectMemoryProfile(MemoryInputs{CollectedAt: s.nowFn()})
			if err != nil {
				// Kolektor dengan masukan kosong tidak dapat gagal
				// secara struktural; potret kosong terabaikan pemanggil
				// lewat Validate di Samples bila perlu.
				return MemoryProfile{}
			}
			return profile
		}
	}
	return s, nil
}

// Sample mengumpulkan satu profil sekarang dan menyimpannya (menggeser
// yang terlama bila penuh). Aman untuk panggilan konkuren; koleksi
// terjadi di luar kunci ring.
func (s *MemorySampler) Sample() MemoryProfile {
	if s == nil {
		return MemoryProfile{}
	}
	collect := s.collect
	if collect == nil {
		// Sampler nilai-nol: kumpulkan sekali tanpa menyimpan (kapasitas
		// nol), alih-alih panic pada fungsi/ring yang belum terinisialisasi.
		profile, err := CollectMemoryProfile(MemoryInputs{})
		if err != nil {
			return MemoryProfile{}
		}
		return profile
	}
	profile := collect()
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.capacity <= 0 || s.samples == nil {
		return profile
	}
	s.samples[s.next] = profile
	s.next = (s.next + 1) % s.capacity
	if s.stored < s.capacity {
		s.stored++
	} else {
		s.dropped++
	}
	return profile
}

// Start mengumpulkan sampel berkala sampai ctx selesai, lalu
// mengembalikan ctx.Err(). Interval nol ditolak (gunakan Sample manual).
func (s *MemorySampler) Start(ctx context.Context) error {
	if s == nil {
		return fmt.Errorf("%w: nil memory sampler", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if s.interval <= 0 {
		return fmt.Errorf("%w: memory sampler interval must be positive for Start", errs.ErrInvalidArgument)
	}
	s.Sample()
	ticker := time.NewTicker(s.interval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-ticker.C:
			s.Sample()
		}
	}
}

// Samples mengembalikan salinan sampel tersimpan dari terlama ke terbaru.
func (s *MemorySampler) Samples() []MemoryProfile {
	out := []MemoryProfile{}
	if s == nil {
		return out
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.stored == 0 {
		return out
	}
	start := (s.next - s.stored + s.capacity) % s.capacity
	for i := 0; i < s.stored; i++ {
		out = append(out, s.samples[(start+i)%s.capacity])
	}
	return out
}

// MemorySamplerStats adalah ringkasan sampler termasuk interval yang
// dipilih pemanggil, sehingga frekuensi pengumpulan (dan biayanya per
// MemoryCollectionOverhead) terlihat eksplisit.
type MemorySamplerStats struct {
	Capacity int           `json:"capacity"`
	Stored   int           `json:"stored"`
	Dropped  uint64        `json:"dropped"`
	Interval time.Duration `json:"interval"`
}

// Stats mengembalikan statistik sampler saat ini.
func (s *MemorySampler) Stats() MemorySamplerStats {
	if s == nil {
		return MemorySamplerStats{}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return MemorySamplerStats{
		Capacity: s.capacity,
		Stored:   s.stored,
		Dropped:  s.dropped,
		Interval: s.interval,
	}
}
