// Package data menyediakan adaptor sumber streaming JSONL/NDJSON dan CSV untuk P6.
// Kedua sumber mengimplementasikan antarmuka Source: pembacaan berurutan dengan
// dukungan pembatalan konteks dan penutupan file yang aman.
package data

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

const (
	maxJSONLLineBytes  = 1024 * 1024
	maxJSONLFields     = 4096
	maxJSONLFieldBytes = 256 * 1024
)

// JSONLSource membaca rekaman JSON yang dipisahkan baris (JSONL/NDJSON) dari
// berkas atau pembaca. Setiap baris harus berupa objek JSON; kunci menjadi nama
// field Sample. Sumber ini milik satu konsumen dan tidak aman untuk pemakaian
// bersamaan tanpa kunci eksternal.
type JSONLSource struct {
	reader  io.Reader
	scanner *bufio.Scanner
	file    *os.File
	closed  bool
	lineNo  int
}

// NewJSONLSource membuka berkas JSONL dan membentuk sumber. Berkas ditutup saat
// Close dipanggil.
func NewJSONLSource(path string) (*JSONLSource, error) {
	if path == "" {
		return nil, fmt.Errorf("%w: empty jsonl path", errs.ErrInvalidArgument)
	}
	file, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("%w: cannot open jsonl %q: %w", errs.ErrInvalidArgument, path, err)
	}
	return newJSONLSourceFromReader(file, file), nil
}

// NewJSONLSourceFromReader membentuk sumber dari pembaca io.Reader. Jika pembaca
// adalah *os.File, ia akan ditutup saat Close dipanggil.
func NewJSONLSourceFromReader(r io.Reader) *JSONLSource {
	return newJSONLSourceFromReader(r, nil)
}

func newJSONLSourceFromReader(r io.Reader, file *os.File) *JSONLSource {
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 64*1024), maxJSONLLineBytes) // 64 KB awal, batas 1 MB per baris
	return &JSONLSource{
		reader:  r,
		scanner: scanner,
		file:    file,
	}
}

// Next mengembalikan sampel berikutnya dari baris JSON, atau io.EOF di akhir
// berkas. Context dibatalkan, sumber nil, dan sumber yang sudah ditutup
// mengembalikan error. Baris kosong diabaikan.
func (s *JSONLSource) Next(ctx context.Context) (Sample, error) {
	if err := checkContext(ctx); err != nil {
		return Sample{}, err
	}
	if s == nil {
		return Sample{}, fmt.Errorf("%w: nil jsonl source", errs.ErrInvalidState)
	}
	if s.closed {
		return Sample{}, fmt.Errorf("%w: jsonl source closed", errs.ErrInvalidState)
	}

	for {
		if !s.scanner.Scan() {
			if err := s.scanner.Err(); err != nil {
				return Sample{}, fmt.Errorf("%w: jsonl scan error: %w", errs.ErrInvalidArgument, err)
			}
			return Sample{}, io.EOF
		}
		s.lineNo++
		line := strings.TrimSpace(s.scanner.Text())
		if line == "" {
			continue
		}

		var raw map[string]any
		if err := json.Unmarshal([]byte(line), &raw); err != nil {
			return Sample{}, fmt.Errorf("%w: jsonl line %d: %w", errs.ErrInvalidArgument, s.lineNo, err)
		}
		if len(raw) > maxJSONLFields {
			return Sample{}, fmt.Errorf("%w: jsonl line %d exceeds field limit %d", errs.ErrInvalidArgument, s.lineNo, maxJSONLFields)
		}
		for k, v := range raw {
			if len(k) > maxJSONLFieldBytes {
				return Sample{}, fmt.Errorf("%w: jsonl line %d field name exceeds limit", errs.ErrInvalidArgument, s.lineNo)
			}
			if str, ok := v.(string); ok && len(str) > maxJSONLFieldBytes {
				return Sample{}, fmt.Errorf("%w: jsonl line %d field %q exceeds string limit", errs.ErrInvalidArgument, s.lineNo, k)
			}
		}
		return NewSample(raw)
	}
}

// Close menutup sumber dan file yang dibuka (jika ada). Idempoten.
func (s *JSONLSource) Close() error {
	if s == nil {
		return fmt.Errorf("%w: nil jsonl source", errs.ErrInvalidState)
	}
	if s.closed {
		return nil
	}
	s.closed = true
	if s.file != nil {
		return s.file.Close()
	}
	return nil
}
