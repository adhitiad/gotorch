package training

import (
	"encoding/binary"
	"fmt"
	"math"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
)

// DefaultLossScaleGrowthInterval adalah jumlah langkah finite beruntun
// sebelum skala loss digandakan bila interval tidak ditentukan pemanggil.
const DefaultLossScaleGrowthInterval = 2000

// LossScaler menerapkan dynamic loss scaling: skala loss dikelola secara
// adaptif terhadap keberhasilan langkah. Pada pelatih yang
// mengintegrasikannya (OptimizerTrainer, DDPTrainer), gradien yang belum
// diskalakan penggunanya dibagi skala aktif lalu diperiksa finite sebelum
// optimizer melangkah; langkah dengan gradien tak hingga/NaN dilewati dan
// skala dikecilkan. Langkah yang melewatkan skala selama interval tertentu
// menggandakan skala.
//
// Resep yang ingin menskalakan loss sebelum backward (pre-backward scaling)
// membaca Scale() dan mengalikan loss mereka dengannya; pelatih membagi
// gradien kembali sebelum langkah optimizer, sehingga hasil numerik
// langkah tidak bergantung pada penskalaan.
type LossScaler struct {
	mu             sync.Mutex
	scale          float64
	initialScale   float64
	growthInterval int
	tracker        int
}

// NewLossScaler membentuk LossScaler baru. initialScale harus finite dan
// positif. growthInterval nol berarti DefaultLossScaleGrowthInterval;
// negatif ditolak.
func NewLossScaler(initialScale float64, growthInterval int) (*LossScaler, error) {
	if initialScale <= 0 || math.IsNaN(initialScale) || math.IsInf(initialScale, 0) {
		return nil, fmt.Errorf("%w: initial loss scale %g invalid", errs.ErrInvalidArgument, initialScale)
	}
	if growthInterval < 0 {
		return nil, fmt.Errorf("%w: loss scale growth interval %d invalid", errs.ErrInvalidArgument, growthInterval)
	}
	if growthInterval == 0 {
		growthInterval = DefaultLossScaleGrowthInterval
	}
	return &LossScaler{scale: initialScale, initialScale: initialScale, growthInterval: growthInterval}, nil
}

// Scale mengembalikan skala loss aktif. Scaler nil melaporkan 1.
func (s *LossScaler) Scale() float64 {
	if s == nil {
		return 1
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.scale
}

// Update mencatat hasil pemeriksaan finite satu langkah. Bila foundInf
// true, skala dikecilkan (tidak pernah di bawah skala awal bila skala awal
// <= 1, dan tidak pernah di bawah 1 bila skala awal > 1), penghitung
// pertumbuhan direset, dan true dikembalikan sebagai tanda langkah harus
// dilewati. Bila finite, penghitung naik dan skala digandakan setiap
// interval; false dikembalikan.
func (s *LossScaler) Update(foundInf bool) bool {
	if s == nil {
		return foundInf
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if foundInf {
		floor := s.initialScale
		if floor > 1 {
			floor = 1
		}
		s.scale /= 2
		if s.scale < floor {
			s.scale = floor
		}
		s.tracker = 0
		return true
	}
	s.tracker++
	if s.tracker >= s.growthInterval {
		if s.scale > math.MaxFloat64/2 {
			s.scale = math.MaxFloat64
		} else {
			s.scale *= 2
		}
		s.tracker = 0
	}
	return false
}

// UnscaleAndCheck membagi seluruh gradien parameter dengan skala aktif dan
// melaporkan apakah ada nilai tak hingga/NaN (diperiksa pada nilai sebelum
// pembagian). Scaler nil hanya melakukan pemeriksaan finite.
func (s *LossScaler) UnscaleAndCheck(ctx *nn.Context, parameters []optim.Param) (bool, error) {
	scale := s.Scale()
	if ctx == nil {
		return false, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	found := false
	err := transformGradients(ctx, parameters, func(values []float64) {
		for i, v := range values {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				found = true
			}
			values[i] = v / scale
		}
	})
	return found, err
}

var lossScalerMagic = [4]byte{'G', 'L', 'S', 'C'}

const lossScalerStateVersion uint32 = 1

// lossScalerStateLen adalah ukuran pasti state scaler terenkode:
// magic(4) + version(4) + scale(8) + tracker(8) + growthInterval(8).
const lossScalerStateLen = 32

// MarshalState menyandikan skala, penghitung pertumbuhan, dan interval.
func (s *LossScaler) MarshalState() ([]byte, error) {
	if s == nil {
		return nil, fmt.Errorf("%w: nil loss scaler", errs.ErrInvalidArgument)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	buffer := make([]byte, 0, lossScalerStateLen)
	buffer = append(buffer, lossScalerMagic[:]...)
	buffer = appendUint32(buffer, lossScalerStateVersion)
	buffer = appendUint64(buffer, math.Float64bits(s.scale))
	buffer = appendUint64(buffer, uint64(int64(s.tracker)))
	buffer = appendUint64(buffer, uint64(int64(s.growthInterval)))
	return buffer, nil
}

// UnmarshalState memulihkan scaler dari state terenkode. Seluruh validasi
// dilakukan sebelum mutasi; skala awal untuk lantai backoff diambil dari
// skala yang dipulihkan bila nilainya positif.
func (s *LossScaler) UnmarshalState(data []byte) error {
	if s == nil {
		return fmt.Errorf("%w: nil loss scaler", errs.ErrInvalidArgument)
	}
	if len(data) != lossScalerStateLen {
		return fmt.Errorf("%w: loss scaler state size %d, want %d", errs.ErrInvalidSerialization, len(data), lossScalerStateLen)
	}
	for index, item := range lossScalerMagic {
		if data[index] != item {
			return fmt.Errorf("%w: invalid loss scaler state magic", errs.ErrInvalidSerialization)
		}
	}
	if version := binary.LittleEndian.Uint32(data[4:]); version != lossScalerStateVersion {
		return fmt.Errorf("%w: loss scaler state version %d", errs.ErrUnsupportedSerializationVersion, version)
	}
	scale := math.Float64frombits(binary.LittleEndian.Uint64(data[8:]))
	tracker := int64(binary.LittleEndian.Uint64(data[16:]))
	interval := int64(binary.LittleEndian.Uint64(data[24:]))
	if scale <= 0 || math.IsNaN(scale) || math.IsInf(scale, 0) || tracker < 0 || interval <= 0 {
		return fmt.Errorf("%w: loss scaler state values out of range", errs.ErrInvalidSerialization)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.scale = scale
	s.tracker = int(tracker)
	s.growthInterval = int(interval)
	if s.initialScale <= 0 {
		s.initialScale = scale
	}
	return nil
}
