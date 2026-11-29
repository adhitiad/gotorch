// Package data menyediakan adaptor sumber streaming JSONL/NDJSON dan CSV untuk P6.
// Kedua sumber mengimplementasikan antarmuka Source: pembacaan berurutan dengan
// dukungan pembatalan konteks dan penutupan file yang aman.
package data

import (
	"context"
	"encoding/csv"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// CSVSource membaca berkas CSV dari baris pertama sebagai header (nama field)
// dan baris berikutnya sebagai nilai field Sample. Sumber ini milik satu
// konsumen dan tidak aman untuk pemakaian bersamaan tanpa kunci eksternal.
type CSVSource struct {
	reader *csv.Reader
	file   *os.File
	closed bool
	header []string
	lineNo int
}

// NewCSVSource membuka berkas CSV dan membentuk sumber. Baris pertama diperlaku
// sebagai header. Berkas ditutup saat Close dipanggil.
func NewCSVSource(path string) (*CSVSource, error) {
	if path == "" {
		return nil, fmt.Errorf("%w: empty csv path", errs.ErrInvalidArgument)
	}
	file, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("%w: cannot open csv %q: %w", errs.ErrInvalidArgument, path, err)
	}
	return newCSVSourceFromReader(file, file)
}

// NewCSVSourceFromReader membentuk sumber dari pembaca io.Reader. Jika pembaca
// adalah *os.File, ia akan ditutup saat Close dipanggil.
func NewCSVSourceFromReader(r io.Reader) (*CSVSource, error) {
	src, err := newCSVSourceFromReader(r, nil)
	if err != nil {
		return nil, err
	}
	return src, nil
}

func newCSVSourceFromReader(r io.Reader, file *os.File) (*CSVSource, error) {
	reader := csv.NewReader(r)
	reader.FieldsPerRecord = -1 // izinkan jumlah bervariasi per baris
	reader.LazyQuotes = true    // terima tanda petik longgar

	src := &CSVSource{
		reader: reader,
		file:   file,
	}

	header, err := reader.Read()
	if err != nil {
		if err == io.EOF {
			return src, nil // berkas kosong, sumber tidak menghasilkan apa-apa
		}
		if file != nil {
			file.Close()
		}
		return nil, fmt.Errorf("%w: cannot read csv header: %w", errs.ErrInvalidArgument, err)
	}
	for i, h := range header {
		header[i] = strings.TrimSpace(h)
		if header[i] == "" {
			if file != nil {
				file.Close()
			}
			return nil, fmt.Errorf("%w: empty csv header at column %d", errs.ErrInvalidArgument, i)
		}
	}
	src.header = header
	return src, nil
}

// Next mengembalikan sampel berikutnya dari baris CSV, atau io.EOF di akhir
// berkas. Context dibatalkan, sumber nil, dan sumber yang sudah ditutup
// mengembalikan error.
func (s *CSVSource) Next(ctx context.Context) (Sample, error) {
	if err := checkContext(ctx); err != nil {
		return Sample{}, err
	}
	if s == nil {
		return Sample{}, fmt.Errorf("%w: nil csv source", errs.ErrInvalidState)
	}
	if s.closed {
		return Sample{}, fmt.Errorf("%w: csv source closed", errs.ErrInvalidState)
	}

	record, err := s.reader.Read()
	if err != nil {
		if err == io.EOF {
			return Sample{}, io.EOF
		}
		return Sample{}, fmt.Errorf("%w: csv read error: %w", errs.ErrInvalidArgument, err)
	}
	s.lineNo++

	fields := make(map[string]any, len(s.header))
	for i, name := range s.header {
		if i < len(record) {
			fields[name] = record[i]
		} else {
			fields[name] = ""
		}
	}
	return NewSample(fields)
}

// Close menutup sumber dan file yang dibuka (jika ada). Idempoten.
func (s *CSVSource) Close() error {
	if s == nil {
		return fmt.Errorf("%w: nil csv source", errs.ErrInvalidState)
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
