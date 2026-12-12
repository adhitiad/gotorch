// Package data menyediakan utilitas formatting dan normalisasi dataset untuk P6.
// Semua konstruktor memvalidasi masukan dan tidak pernah panic.
// Komentar dalam bahasa Indonesia; string error dalam bahasa Inggris.
package data

import (
	"context"
	"fmt"
	"math"
	"sort"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// columnStat menyimpan statistik normalisasi untuk satu kolom numerik.
type columnStat struct {
	name  string
	min   float64
	max   float64
	mean  float64
	std   float64
	count int
}

// NormalizationMethod menentukan metode normalisasi numerik.
type NormalizationMethod string

const (
	// MinMaxSkala nilai ke rentang [0, 1] berdasarkan min dan max.
	MinMax NormalizationMethod = "minmax"
	// ZScoreSkala nilai menggunakan mean dan standar deviasi (mean=0, std=1).
	ZScore NormalizationMethod = "zscore"
	// NoneTidak melakukan normalisasi numerik.
	None NormalizationMethod = "none"
)

// IsValid melaporkan apakah metode normalisasi dikenal.
func (m NormalizationMethod) IsValid() bool {
	switch m {
	case MinMax, ZScore, None:
		return true
	default:
		return false
	}
}

// TextNormalization menentukan metode normalisasi teks.
type TextNormalization string

const (
	// LowerCaseMengubah semua huruf menjadi kecil.
	LowerCase TextNormalization = "lowercase"
	// TrimSpacesMenghapus spasi di awal dan akhir teks.
	TrimSpaces TextNormalization = "trim"
	// CollapseWhitespaceMengganti sejumlah spasi berurangan dengan satu spasi.
	CollapseWhitespace TextNormalization = "collapse"
)

// IsValid melaporkan apakah metode normalisasi teks dikenal.
func (t TextNormalization) IsValid() bool {
	switch t {
	case LowerCase, TrimSpaces, CollapseWhitespace:
		return true
	default:
		return false
	}
}

// DatasetNormalizer menormalisasi nilai numerik dan teks dalam Sample.
// Statistik (min, max, mean, std) dihitung dari kumpulan Sample yang diberikan
// saat NormalizeDataset dipanggil. normalize/stats/fields diserialkan
// dengan mutex sehingga instansi aman dipakai bersamaan.
type DatasetNormalizer struct {
	mu      sync.Mutex
	method  NormalizationMethod
	textOps []TextNormalization
	stats   map[string]columnStat
	fields  []string
}

// NewDatasetNormalizer membentuk normalizer dengan metode dan operasi teks.
// Jika method adalah None, hanya operasi teks yang diterapkan.
func NewDatasetNormalizer(method NormalizationMethod, textOps []TextNormalization) (*DatasetNormalizer, error) {
	if !method.IsValid() {
		return nil, fmt.Errorf("%w: unknown normalization method %q", errs.ErrInvalidArgument, method)
	}
	for _, op := range textOps {
		if !op.IsValid() {
			return nil, fmt.Errorf("%w: unknown text normalization %q", errs.ErrInvalidArgument, op)
		}
	}
	ops := make([]TextNormalization, len(textOps))
	copy(ops, textOps)
	return &DatasetNormalizer{
		method:  method,
		textOps: ops,
		stats:   make(map[string]columnStat),
	}, nil
}

// NormalizeDataset menghitung statistik dari semua Sample dalam dataset dan
// mengembalikan slice Sample yang telah dinormalisasi. Kolom numerik
// dinormalisasi sesuai metode; kolom teks dinormalisasi sesuai textOps.
// Sampel asli tidak diubah. Context dibatalkan sebelum setiap pembacaan.
func (n *DatasetNormalizer) NormalizeDataset(ctx context.Context, dataset Dataset) ([]Sample, error) {
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	if n == nil {
		return nil, fmt.Errorf("%w: nil normalizer", errs.ErrInvalidState)
	}
	if dataset == nil {
		return nil, fmt.Errorf("%w: nil dataset", errs.ErrInvalidState)
	}

	n.mu.Lock()
	defer n.mu.Unlock()

	samples := make([]Sample, 0, datasetCapHint(dataset))
	for i := int64(0); i < dataset.Len(); i++ {
		if err := checkContext(ctx); err != nil {
			return nil, err
		}
		sample, err := dataset.At(ctx, i)
		if err != nil {
			return nil, fmt.Errorf("%w: dataset index %d", err, i)
		}
		samples = append(samples, sample)
	}

	n.collectStats(samples)
	return n.apply(ctx, samples)
}

// collectStats menghitung statistik untuk setiap kolom numerik yang muncul
// dalam sampel.
func (n *DatasetNormalizer) collectStats(samples []Sample) {
	n.stats = make(map[string]columnStat)
	n.fields = nil
	fieldSet := make(map[string]bool)

	for _, sample := range samples {
		for _, name := range sample.Names() {
			if fieldSet[name] {
				continue
			}
			fieldSet[name] = true
			n.fields = append(n.fields, name)
		}
	}
	sort.Strings(n.fields)

	// Kumpulkan nilai numerik per kolom.
	numericValues := make(map[string][]float64)
	for _, sample := range samples {
		for _, name := range n.fields {
			value, ok := sample.Value(name)
			if !ok || value == nil {
				continue
			}
			if f, ok := toFloat(value); ok {
				numericValues[name] = append(numericValues[name], f)
			}
		}
	}

	for name, values := range numericValues {
		if len(values) == 0 {
			continue
		}
		stat := computeStat(name, values)
		n.stats[name] = stat
	}
}

// apply menerapkan normalisasi pada semua sampel.
func (n *DatasetNormalizer) apply(ctx context.Context, samples []Sample) ([]Sample, error) {
	out := make([]Sample, 0, len(samples))
	for i, sample := range samples {
		if err := checkContext(ctx); err != nil {
			return nil, err
		}
		normalized, err := n.normalizeSample(sample)
		if err != nil {
			return nil, fmt.Errorf("%w: sample %d", err, i)
		}
		out = append(out, normalized)
	}
	return out, nil
}

// normalizeSample menormalisasi satu Sample.
func (n *DatasetNormalizer) normalizeSample(sample Sample) (Sample, error) {
	fields := make(map[string]any, len(sample.Names()))
	for _, name := range sample.Names() {
		value, ok := sample.Value(name)
		if !ok || value == nil {
			continue
		}

		switch {
		case n.isNumericalField(name):
			// Kolom numerik.
			stat := n.stats[name]
			f, ok := toFloat(value)
			if !ok {
				fields[name] = value
				continue
			}
			fields[name] = n.normalizeValue(stat, f)
		case n.isTextField(name):
			// Kolom teks.
			s, ok := value.(string)
			if !ok {
				fields[name] = value
				continue
			}
			fields[name] = n.normalizeText(s)
		default:
			fields[name] = value
		}
	}
	return NewSample(fields)
}

// isNumericalField melaporkan apakah nama kolom adalah kolom numerik.
func (n *DatasetNormalizer) isNumericalField(name string) bool {
	_, exists := n.stats[name]
	return exists
}

// isTextField melaporkan apakah nama kolom adalah kolom teks (tidak numerik).
func (n *DatasetNormalizer) isTextField(name string) bool {
	return !n.isNumericalField(name)
}

// normalizeValue menerapkan normalisasi numerik pada satu nilai.
func (n *DatasetNormalizer) normalizeValue(stat columnStat, value float64) float64 {
	switch n.method {
	case MinMax:
		if stat.max == stat.min {
			return 0.0
		}
		return (value - stat.min) / (stat.max - stat.min)
	case ZScore:
		if stat.std == 0 {
			return 0.0
		}
		return (value - stat.mean) / stat.std
	case None:
		return value
	default:
		return value
	}
}

// normalizeText menerapkan operasi normalisasi teks secara berurutan.
func (n *DatasetNormalizer) normalizeText(text string) string {
	result := text
	for _, op := range n.textOps {
		switch op {
		case LowerCase:
			result = strings.ToLower(result)
		case TrimSpaces:
			result = strings.TrimSpace(result)
		case CollapseWhitespace:
			result = strings.Join(strings.Fields(result), " ")
		}
	}
	return result
}

// computeStat menghitung statistik untuk satu kolom numerik.
func computeStat(name string, values []float64) columnStat {
	stat := columnStat{name: name, count: len(values)}
	stat.min = values[0]
	stat.max = values[0]
	var sum float64
	for _, v := range values {
		sum += v
		if v < stat.min {
			stat.min = v
		}
		if v > stat.max {
			stat.max = v
		}
	}
	stat.mean = sum / float64(len(values))

	var sqSum float64
	for _, v := range values {
		diff := v - stat.mean
		sqSum += diff * diff
	}
	stat.std = math.Sqrt(sqSum / float64(len(values)))
	return stat
}

// toFloat mengubah nilai any menjadi float64. Mendukung int, int64, float32,
// float64, dan string yang dapat diuraikan sebagai angka.
func toFloat(value any) (float64, bool) {
	switch v := value.(type) {
	case int:
		return float64(v), true
	case int64:
		return float64(v), true
	case float32:
		return float64(v), true
	case float64:
		return v, true
	case string:
		var f float64
		_, err := fmt.Sscanf(v, "%f", &f)
		if err != nil {
			return 0, false
		}
		return f, true
	default:
		return 0, false
	}
}

// Stats mengembalikan salinan statistik untuk semua kolom numerik.
func (n *DatasetNormalizer) Stats() map[string]columnStat {
	if n == nil {
		return nil
	}
	n.mu.Lock()
	defer n.mu.Unlock()
	out := make(map[string]columnStat, len(n.stats))
	for name, stat := range n.stats {
		out[name] = stat
	}
	return out
}

// Fields mengembalikan salinan nama kolom yang terdeteksi.
func (n *DatasetNormalizer) Fields() []string {
	if n == nil {
		return nil
	}
	n.mu.Lock()
	defer n.mu.Unlock()
	return append([]string(nil), n.fields...)
}

// Method mengembalikan metode normalisasi yang digunakan.
func (n *DatasetNormalizer) Method() NormalizationMethod {
	if n == nil {
		return None
	}
	return n.method
}

// TextOps mengembalikan salinan operasi normalisasi teks.
func (n *DatasetNormalizer) TextOps() []TextNormalization {
	if n == nil {
		return nil
	}
	return append([]TextNormalization(nil), n.textOps...)
}
