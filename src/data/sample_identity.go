package data

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// SampleIDField adalah nama field konvensional untuk identitas sampel yang
// stabil. Nilai boleh string atau int64; field ini hanya kontrak data:
// transform yang meng-clone sampel mempertahankannya karena cloning adalah
// per-field-map, dan Batch.Indices tetap membawa posisi sumber asli.
const SampleIDField = "sample_id"

// WithSampleID mengembalikan salinan sampel dengan field identitas terpasang
// (menimpa nilai sebelumnya). Sampel masukan tidak diubah.
func WithSampleID(sample Sample, id string) (Sample, error) {
	if strings.TrimSpace(id) == "" {
		return Sample{}, fmt.Errorf("%w: sample id must not be empty", errs.ErrInvalidArgument)
	}
	fields := make(map[string]any, len(sample.Names())+1)
	for _, name := range sample.Names() {
		value, _ := sample.Value(name)
		fields[name] = value
	}
	fields[SampleIDField] = id
	return NewSample(fields)
}

// SampleID membaca field identitas sampel. Mengembalikan ("", false) bila
// field absen, nil, string kosong, atau bertipe selain string/int64/int.
func SampleID(sample Sample) (string, bool) {
	value, ok := sample.Value(SampleIDField)
	if !ok || value == nil {
		return "", false
	}
	switch typed := value.(type) {
	case string:
		if typed == "" {
			return "", false
		}
		return typed, true
	case int64:
		return strconv.FormatInt(typed, 10), true
	case int:
		return strconv.Itoa(typed), true
	default:
		return "", false
	}
}
