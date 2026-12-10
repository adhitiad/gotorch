// Package quantization menyediakan skema kuantisasi, metadata skala/titik-nol,
// dan kebijakan pembulatan untuk representasi bobot dan aktivasi dalam presisi
// rendah. Semua konversi bersifat eksplisit: tidak ada konversi tipe diam-diam.
package quantization

import (
	"fmt"
	"math"
	"sort"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// CalibrationMethod mengidentifikasi metode estimasi skala dari data kalibrasi.
type CalibrationMethod uint8

const (
	// CalibrationMinMax menggunakan rentang min/max yang diamati.
	CalibrationMinMax CalibrationMethod = iota
	// CalibrationMovingAverage menggunakan running average min/max dengan momentum.
	CalibrationMovingAverage
	// CalibrationPercentile menggunakan persentil (misal 99.9) dari nilai absolut.
	CalibrationPercentile
)

// String mengembalikan nama kanonik metode kalibrasi.
func (c CalibrationMethod) String() string {
	switch c {
	case CalibrationMinMax:
		return "min_max"
	case CalibrationMovingAverage:
		return "moving_average"
	case CalibrationPercentile:
		return "percentile"
	default:
		return fmt.Sprintf("calibration(%d)", c)
	}
}

// Valid melaporkan apakah c adalah metode yang terdefinisi.
func (c CalibrationMethod) Valid() bool {
	switch c {
	case CalibrationMinMax, CalibrationMovingAverage, CalibrationPercentile:
		return true
	}
	return false
}

// CalibrationStats menyimpan statistik agregasi dari semua sampel yang
// telah diamati untuk satu tensor.
type CalibrationStats struct {
	// Min adalah nilai minimum yang diamati.
	Min float64
	// Max adalah nilai maksimum yang diamati.
	Max float64
	// AbsMax adalah nilai absolut maksimum yang diamati.
	AbsMax float64
	// Mean adalah rata-rata semua nilai yang diamati.
	Mean float64
	// Count adalah jumlah sampel yang telah ditambahkan.
	Count int64
	// Sum adalah jumlah semua nilai yang diamati.
	Sum float64
	// SumSq adalah jumlah kuadrat semua nilai (untuk variansi/stddev).
	SumSq float64
	// AbsValues menyimpan semua nilai absolut untuk perhitungan persentil.
	AbsValues []float64
}

// Update menambahkan satu nilai ke statistik kalibrasi.
func (s *CalibrationStats) Update(v float64) {
	if s.Count == 0 {
		s.Min = v
		s.Max = v
		s.AbsMax = math.Abs(v)
	} else {
		if v < s.Min {
			s.Min = v
		}
		if v > s.Max {
			s.Max = v
		}
		abs := math.Abs(v)
		if abs > s.AbsMax {
			s.AbsMax = abs
		}
	}
	s.Sum += v
	s.SumSq += v * v
	s.Count++
	s.AbsValues = append(s.AbsValues, math.Abs(v))
	if s.Count > 0 {
		s.Mean = s.Sum / float64(s.Count)
	}
}

// Merge menggabungkan statistik lain ke dalam statistik ini.
func (s *CalibrationStats) Merge(other *CalibrationStats) {
	if other == nil || other.Count == 0 {
		return
	}
	if s.Count == 0 {
		*s = *other
		return
	}
	if other.Min < s.Min {
		s.Min = other.Min
	}
	if other.Max > s.Max {
		s.Max = other.Max
	}
	if other.AbsMax > s.AbsMax {
		s.AbsMax = other.AbsMax
	}
	s.Sum += other.Sum
	s.SumSq += other.SumSq
	s.Count += other.Count
	if s.Count > 0 {
		s.Mean = s.Sum / float64(s.Count)
	}
	s.AbsValues = append(s.AbsValues, other.AbsValues...)
}

// StdDev mengembalikan deviasi standar populasi dari nilai yang diamati.
func (s *CalibrationStats) StdDev() float64 {
	if s.Count == 0 {
		return 0
	}
	variance := s.SumSq/float64(s.Count) - s.Mean*s.Mean
	if variance < 0 {
		variance = 0
	}
	return math.Sqrt(variance)
}

// Percentile mengembalikan persentil p (0-100) dari nilai absolut yang diamati.
func (s *CalibrationStats) Percentile(p float64) float64 {
	if s.Count == 0 || len(s.AbsValues) == 0 {
		return 0
	}
	sorted := make([]float64, len(s.AbsValues))
	copy(sorted, s.AbsValues)
	sort.Float64s(sorted)
	if !(p > 0) {
		// p<=0 dan NaN keduanya jatuh di sini; endpoint bawah adalah min.
		return sorted[0]
	}
	if p >= 100 {
		return sorted[len(sorted)-1]
	}
	rank := p / 100.0 * float64(len(sorted)-1)
	lower := int(math.Floor(rank))
	upper := int(math.Ceil(rank))
	if lower == upper {
		return sorted[lower]
	}
	frac := rank - float64(lower)
	return sorted[lower]*(1-frac) + sorted[upper]*frac
}

// CalibrationObserver mengumpulkan statistik kalibrasi dari tensor selama
// jalankan model. Setelah cukup sampel, ia dapat menghasilkan skala dan
// titik-nol untuk kuantisasi.
type CalibrationObserver struct {
	// Name adalah nama pengamat untuk diagnostik.
	Name string
	// Method adalah metode estimasi skala.
	Method CalibrationMethod
	// Momentum digunakan untuk moving average (0-1). Nilai default 0.9.
	Momentum float64
	// Percentile adalah persentil yang digunakan untuk metode percentile (0-100).
	Percentile float64
	// MinAbs adalah batas minimum AbsMax sebelum skala dihitung (hindari skala
	// sangat kecil dari aktivasi mendekati nol).
	MinAbs float64
	// stats adalah statistik agregasi saat ini.
	stats CalibrationStats
	// initialized menandai apakah observer sudah memiliki setidaknya satu sampel.
	initialized bool
	// runningAbsMax adalah AbsMax yang di-average untuk moving average.
	runningAbsMax float64
}

// NewCalibrationObserver membuat CalibrationObserver baru.
func NewCalibrationObserver(name string, method CalibrationMethod) (*CalibrationObserver, error) {
	if name == "" {
		return nil, fmt.Errorf("%w: observer name must not be empty", errs.ErrInvalidArgument)
	}
	if !method.Valid() {
		return nil, fmt.Errorf("%w: invalid calibration method %q", errs.ErrInvalidArgument, method)
	}
	momentum := 0.9
	percentile := 99.9
	switch method {
	case CalibrationMovingAverage:
		momentum = 0.9
	case CalibrationPercentile:
		percentile = 99.9
	}
	return &CalibrationObserver{
		Name:        name,
		Method:      method,
		Momentum:    momentum,
		Percentile:  percentile,
		MinAbs:      1e-8,
		initialized: false,
	}, nil
}

// Observe menambahkan satu tensor ke statistik kalibrasi.
func (o *CalibrationObserver) Observe(t *tensor.Tensor) error {
	if o == nil {
		return errs.ErrInvalidArgument
	}
	if t == nil {
		return errs.ErrInvalidArgument
	}
	meta, err := t.Metadata()
	if err != nil {
		return err
	}
	if err != nil {
		return err
	}
	switch meta.DType() {
	case dtype.Float32:
		values, err := tensor.Read[float32](t)
		if err != nil {
			return err
		}
		for _, v := range values {
			o.observeFloat(float64(v))
		}
	case dtype.Float64:
		values, err := tensor.Read[float64](t)
		if err != nil {
			return err
		}
		for _, v := range values {
			o.observeFloat(v)
		}
	default:
		return fmt.Errorf("%w: cannot observe dtype %s for calibration", errs.ErrUnsupportedDType, meta.DType())
	}
	return nil
}

func (o *CalibrationObserver) observeFloat(v float64) {
	if !o.initialized {
		o.stats.Update(v)
		o.runningAbsMax = math.Abs(v)
		o.initialized = true
		return
	}
	switch o.Method {
	case CalibrationMinMax:
		o.stats.Update(v)
	case CalibrationMovingAverage:
		abs := math.Abs(v)
		o.runningAbsMax = o.Momentum*o.runningAbsMax + (1-o.Momentum)*abs
		o.stats.Update(v)
	case CalibrationPercentile:
		o.stats.Update(v)
	}
}

// ScaleZeroPoint mengembalikan skala dan titik-nol yang diestimasi dari
// statistik kalibrasi saat ini. Untuk int8, rentang adalah [-128, 127].
func (o *CalibrationObserver) ScaleZeroPoint() (float64, int64, error) {
	if o == nil {
		return 0, 0, errs.ErrInvalidArgument
	}
	if !o.initialized {
		return 0, 0, errs.ErrInvalidState
	}
	var absMax float64
	switch o.Method {
	case CalibrationMinMax:
		absMax = o.stats.AbsMax
	case CalibrationMovingAverage:
		absMax = o.runningAbsMax
	case CalibrationPercentile:
		absMax = o.stats.Percentile(o.Percentile)
	}
	if absMax < o.MinAbs {
		return 0, 0, errs.ErrInvalidState
	}
	// Skala untuk int8 simetris: absMax / 127.
	scale := absMax / 127.0
	if !(scale > 0) || math.IsInf(scale, 0) {
		return 0, 0, errs.ErrInvalidState
	}
	return scale, 0, nil
}

// Stats mengembalikan salinan statistik kalibrasi saat ini.
func (o *CalibrationObserver) Stats() CalibrationStats {
	return o.stats
}

// Reset mengosongkan statistik kalibrasi.
func (o *CalibrationObserver) Reset() {
	if o == nil {
		return
	}
	o.stats = CalibrationStats{}
	o.runningAbsMax = 0
	o.initialized = false
}

// CalibrateLayer menghasilkan QuantParams untuk satu lapisan berdasarkan
// statistik kalibrasi yang telah diamati.
func (o *CalibrationObserver) CalibrateLayer(axis int64) (*QuantParams, error) {
	if o == nil {
		return nil, errs.ErrInvalidArgument
	}
	scale, zeroPoint, err := o.ScaleZeroPoint()
	if err != nil {
		return nil, err
	}
	return &QuantParams{
		Scheme:     SchemePerTensor,
		Scales:     []float64{scale},
		ZeroPoints: []int64{zeroPoint},
		Axis:       axis,
		Rounding:   RoundingNearest,
	}, nil
}
