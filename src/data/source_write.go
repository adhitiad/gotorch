package data

import (
	"bytes"
	"encoding/csv"
	"encoding/json"
	"fmt"
	"io"
	"strconv"

	"github.com/adhitiad/gotorch/src/errs"
)

// WriteJSONL menulis sampel sebagai baris JSON (satu objek per baris,
// kunci terurut deterministik oleh encoding/json) dan mengembalikan jumlah
// sampel tertulis. Nilai field harus dapat di-marshal JSON; field dengan
// nama kosong atau nilai nil yang sudah divalidasi NewSample tidak muncul
// di sini, tetapi sampel zero-value menulis objek kosong {}.
func WriteJSONL(w io.Writer, samples []Sample) (int64, error) {
	if isNil(w) {
		return 0, fmt.Errorf("%w: nil writer", errs.ErrInvalidArgument)
	}
	var written int64
	for index, sample := range samples {
		fields := make(map[string]any, len(sample.Names()))
		for _, name := range sample.Names() {
			value, _ := sample.Value(name)
			fields[name] = value
		}
		line, err := json.Marshal(fields)
		if err != nil {
			return written, fmt.Errorf("%w: marshal sample %d: %w", errs.ErrInvalidArgument, index, err)
		}
		if len(line) > maxJSONLLineBytes {
			return written, fmt.Errorf("%w: sample %d exceeds JSONL line limit %d bytes", errs.ErrInvalidArgument, index, maxJSONLLineBytes)
		}
		if _, err := w.Write(append(line, '\n')); err != nil {
			return written, fmt.Errorf("write jsonl sample %d: %w", index, err)
		}
		written++
	}
	return written, nil
}

// WriteCSV menulis header fields lalu satu baris per sampel dengan kolom
// sesuai urutan fields. Field hilang menjadi kolom kosong (simetris dengan
// CSVSource membaca kolom hilang sebagai ""). Nilai diformat dengan
// formatCSVValue. Mengembalikan jumlah sampel tertulis (tidak termasuk
// header).
func WriteCSV(w io.Writer, fields []string, samples []Sample) (int64, error) {
	if isNil(w) {
		return 0, fmt.Errorf("%w: nil writer", errs.ErrInvalidArgument)
	}
	if len(fields) == 0 {
		return 0, fmt.Errorf("%w: csv writer requires at least one field", errs.ErrInvalidArgument)
	}
	seen := make(map[string]bool, len(fields))
	for _, field := range fields {
		if field == "" {
			return 0, fmt.Errorf("%w: csv writer field name must not be empty", errs.ErrInvalidArgument)
		}
		if seen[field] {
			return 0, fmt.Errorf("%w: csv writer duplicate field %q", errs.ErrInvalidArgument, field)
		}
		seen[field] = true
	}
	writer := csv.NewWriter(w)
	if err := writer.Write(fields); err != nil {
		return 0, fmt.Errorf("write csv header: %w", err)
	}
	var written int64
	for _, sample := range samples {
		record := make([]string, len(fields))
		for i, field := range fields {
			value, ok := sample.Value(field)
			if !ok || value == nil {
				record[i] = ""
				continue
			}
			record[i] = formatCSVValue(value)
		}
		if err := writer.Write(record); err != nil {
			return written, fmt.Errorf("write csv sample: %w", err)
		}
		written++
	}
	writer.Flush()
	if err := writer.Error(); err != nil {
		return written, fmt.Errorf("flush csv writer: %w", err)
	}
	return written, nil
}

func formatCSVValue(value any) string {
	switch typed := value.(type) {
	case string:
		return typed
	case []byte:
		return string(typed)
	case float64:
		return strconv.FormatFloat(typed, 'g', -1, 64)
	case float32:
		return strconv.FormatFloat(float64(typed), 'g', -1, 32)
	case int64:
		return strconv.FormatInt(typed, 10)
	case int:
		return strconv.Itoa(typed)
	case bool:
		return strconv.FormatBool(typed)
	case nil:
		return ""
	default:
		var buf bytes.Buffer
		_ = json.NewEncoder(&buf).Encode(typed)
		return buf.String()
	}
}
