// Package data menyediakan utilitas formatting dan normalisasi dataset untuk P6.
// Semua konstruktor memvalidasi masukan dan tidak pernah panic.
// Komentar dalam bahasa Indonesia; string error dalam bahasa Inggris.
package data

import (
	"context"
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// DatasetFormatter mengubah Sample mentah menjadi format terstruktur yang
// siap digunakan oleh pipeline pelatihan. Formatter tidak memiliki state
// yang bisa diubah setelah konstruksi dan aman dipakai bersamaan.
type DatasetFormatter struct {
	mu         sync.RWMutex
	fields     []string        // urutan field yang dipertahankan
	required   []string        // field yang wajib ada
	textFields map[string]bool // field yang dianggap teks untuk normalisasi
	numFields  map[string]bool // field yang dianggap numerik untuk normalisasi
}

// NewDatasetFormatter membentuk formatter dengan urutan field dan daftar
// field wajib. Field yang tidak dalam daftar fields akan diabaikan saat
// format dipanggil. Semua slice masukan disalin defensif.
func NewDatasetFormatter(fields []string, required []string) (*DatasetFormatter, error) {
	if len(fields) == 0 {
		return nil, fmt.Errorf("%w: fields must not be empty", errs.ErrInvalidArgument)
	}
	fieldSet := make(map[string]bool, len(fields))
	for _, f := range fields {
		if f == "" {
			return nil, fmt.Errorf("%w: empty field name", errs.ErrInvalidArgument)
		}
		fieldSet[f] = true
	}
	for _, r := range required {
		if r == "" {
			return nil, fmt.Errorf("%w: empty required field name", errs.ErrInvalidArgument)
		}
		if !fieldSet[r] {
			return nil, fmt.Errorf("%w: required field %q not in fields", errs.ErrInvalidArgument, r)
		}
	}
	return &DatasetFormatter{
		fields:     append([]string(nil), fields...),
		required:   append([]string(nil), required...),
		textFields: make(map[string]bool),
		numFields:  make(map[string]bool),
	}, nil
}

// Format mengubah Sample menjadi Sample baru yang hanya berisi field yang
// didefinisikan dalam formatter, dalam urutan yang ditentukan. Nilai yang
// hilang untuk field wajib menghasilkan error. Nilai yang hilang untuk field
// opsional diabaikan.
func (f *DatasetFormatter) Format(ctx context.Context, sample Sample) (*Sample, error) {
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	if f == nil {
		return nil, fmt.Errorf("%w: nil formatter", errs.ErrInvalidState)
	}

	out := make(map[string]any, len(f.fields))
	for _, field := range f.fields {
		value, ok := sample.Value(field)
		if !ok || value == nil {
			if isRequired(field, f.required) {
				return nil, fmt.Errorf("%w: missing required field %q", errs.ErrInvalidArgument, field)
			}
			continue
		}
		out[field] = value
	}
	formatted, err := NewSample(out)
	if err != nil {
		return nil, err
	}
	return &formatted, nil
}

// Fields mengembalikan salinan urutan field yang dipertahankan.
func (f *DatasetFormatter) Fields() []string {
	if f == nil {
		return nil
	}
	return append([]string(nil), f.fields...)
}

// Required mengembalikan salinan daftar field wajib.
func (f *DatasetFormatter) Required() []string {
	if f == nil {
		return nil
	}
	return append([]string(nil), f.required...)
}

// RegisterTextField menandai field sebagai teks untuk normalisasi teks.
func (f *DatasetFormatter) RegisterTextField(field string) error {
	if f == nil {
		return fmt.Errorf("%w: nil formatter", errs.ErrInvalidState)
	}
	if field == "" {
		return fmt.Errorf("%w: empty field name", errs.ErrInvalidArgument)
	}
	if !isRequired(field, f.fields) {
		return fmt.Errorf("%w: field %q not in formatter fields", errs.ErrInvalidArgument, field)
	}
	f.mu.Lock()
	f.textFields[field] = true
	f.mu.Unlock()
	return nil
}

// RegisterNumericField menandai field sebagai numerik untuk normalisasi numerik.
func (f *DatasetFormatter) RegisterNumericField(field string) error {
	if f == nil {
		return fmt.Errorf("%w: nil formatter", errs.ErrInvalidState)
	}
	if field == "" {
		return fmt.Errorf("%w: empty field name", errs.ErrInvalidArgument)
	}
	if !isRequired(field, f.fields) {
		return fmt.Errorf("%w: field %q not in formatter fields", errs.ErrInvalidArgument, field)
	}
	f.mu.Lock()
	f.numFields[field] = true
	f.mu.Unlock()
	return nil
}

// isRequired melaporkan apakah nama ada dalam daftar.
func isRequired(name string, list []string) bool {
	for _, item := range list {
		if item == name {
			return true
		}
	}
	return false
}

// datasetCapHint membatasi hint kapasitas slice dari Len() dataset:
// dataset virtual dapat melaporkan Len astronomis tanpa backing memory,
// dan make dengan cap sebesar itu panic sebelum elemen pertama dibaca.
func datasetCapHint(dataset Dataset) int {
	n := dataset.Len()
	if n < 0 {
		return 0
	}
	if n > 4096 {
		return 4096
	}
	return int(n)
}

// FormatDataset mengubah semua Sample dalam Dataset menjadi format yang
// ditentukan formatter. Sampel yang gagal diformat menghentikan proses dengan
// error. Context dibatalkan sebelum setiap pembacaan.
func FormatDataset(ctx context.Context, dataset Dataset, formatter *DatasetFormatter) ([]Sample, error) {
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	if dataset == nil {
		return nil, fmt.Errorf("%w: nil dataset", errs.ErrInvalidState)
	}
	if formatter == nil {
		return nil, fmt.Errorf("%w: nil formatter", errs.ErrInvalidState)
	}

	out := make([]Sample, 0, datasetCapHint(dataset))
	for i := int64(0); i < dataset.Len(); i++ {
		if err := checkContext(ctx); err != nil {
			return nil, err
		}
		sample, err := dataset.At(ctx, i)
		if err != nil {
			return nil, fmt.Errorf("%w: dataset index %d", err, i)
		}
		formatted, err := formatter.Format(ctx, sample)
		if err != nil {
			return nil, fmt.Errorf("%w: sample %d", err, i)
		}
		out = append(out, *formatted)
	}
	return out, nil
}
