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
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/errs"
)

const (
	maxJSONLLineBytes  = 1024 * 1024
	maxJSONLFields     = 4096
	maxJSONLFieldBytes = 256 * 1024
	maxJSONLDepth      = 32
	maxJSONLNodes      = 16384
)

// JSONLSource membaca rekaman JSON yang dipisahkan baris (JSONL/NDJSON) dari
// berkas atau pembaca. Setiap baris harus berupa objek JSON; kunci menjadi nama
// field Sample. Sumber ini milik satu konsumen dan tidak aman untuk pemakaian
// bersamaan tanpa kunci eksternal.
//
// Sumber berbasis berkas (NewJSONLSource) dapat di-seek ke offset byte
// rekaman berikutnya lewat Seek/ByteOffset sehingga resume streaming dapat
// dilanjutkan dari offset yang dicatat pemanggil. Sumber berbasis io.Reader
// tidak mendukung Seek.
type JSONLSource struct {
	reader   *bufio.Reader
	closer   io.Closer
	seekFile *os.File
	closed   bool
	lineNo   int
	offset   int64
	emitted  int64
}

var _ SeekableSource = (*JSONLSource)(nil)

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
	return newJSONLSourceFromReader(file, file, file), nil
}

// NewJSONLSourceFromReader membentuk sumber dari pembaca io.Reader. Pembaca
// tidak ditutup oleh Close; kepemilikan tetap di pemanggil. Sumber ini tidak
// mendukung Seek.
func NewJSONLSourceFromReader(r io.Reader) *JSONLSource {
	return newJSONLSourceFromReader(r, nil, nil)
}

func newJSONLSourceFromReader(r io.Reader, closer io.Closer, seekFile *os.File) *JSONLSource {
	return &JSONLSource{
		reader:   bufio.NewReaderSize(r, 64*1024),
		closer:   closer,
		seekFile: seekFile,
	}
}

// readLine membaca satu baris (termasuk newline bila ada) dengan batas
// maxJSONLLineBytes. Baris terakhir tanpa newline tetap dikembalikan.
func (s *JSONLSource) readLine() (string, error) {
	var buf []byte
	for {
		chunk, err := s.reader.ReadSlice('\n')
		buf = append(buf, chunk...)
		if len(buf) > maxJSONLLineBytes {
			return "", fmt.Errorf("%w: line exceeds %d bytes", errs.ErrInvalidArgument, maxJSONLLineBytes)
		}
		if err == bufio.ErrBufferFull {
			continue
		}
		if err == io.EOF {
			if len(buf) == 0 {
				return "", io.EOF
			}
			return string(buf), nil
		}
		if err != nil {
			return "", err
		}
		return string(buf), nil
	}
}

func validateJSONLValue(value any, depth int, nodes *int) error {
	*nodes--
	if *nodes < 0 {
		return fmt.Errorf("%w: record exceeds %d nodes", errs.ErrInvalidArgument, maxJSONLNodes)
	}
	switch typed := value.(type) {
	case map[string]any:
		if depth > maxJSONLDepth {
			return fmt.Errorf("%w: record nesting exceeds depth %d", errs.ErrInvalidArgument, maxJSONLDepth)
		}
		for key, item := range typed {
			if len(key) > maxJSONLFieldBytes || !utf8.ValidString(key) {
				return fmt.Errorf("%w: field name exceeds size limit or is not valid UTF-8", errs.ErrInvalidArgument)
			}
			if err := validateJSONLValue(item, depth+1, nodes); err != nil {
				return err
			}
		}
	case []any:
		if depth > maxJSONLDepth {
			return fmt.Errorf("%w: record nesting exceeds depth %d", errs.ErrInvalidArgument, maxJSONLDepth)
		}
		for _, item := range typed {
			if err := validateJSONLValue(item, depth+1, nodes); err != nil {
				return err
			}
		}
	case string:
		if len(typed) > maxJSONLFieldBytes {
			return fmt.Errorf("%w: string field exceeds %d bytes", errs.ErrInvalidArgument, maxJSONLFieldBytes)
		}
		if !utf8.ValidString(typed) {
			return fmt.Errorf("%w: string field is not valid UTF-8", errs.ErrInvalidArgument)
		}
	case float64, bool, nil:
		// Nilai skalar JSON selalu valid.
	default:
		return fmt.Errorf("%w: unsupported JSON value type %T", errs.ErrInvalidArgument, value)
	}
	return nil
}

// Next mengembalikan sampel berikutnya dari baris JSON, atau io.EOF di akhir
// berkas. Context dibatalkan, sumber nil, dan sumber yang sudah ditutup
// mengembalikan error. Baris kosong diabaikan. Setiap baris divalidasi
// batasnya (ukuran baris, jumlah field, kedalaman/ukuran nesting, UTF-8)
// sebelum menjadi Sample.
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
		if err := checkContext(ctx); err != nil {
			return Sample{}, err
		}
		line, err := s.readLine()
		if err == io.EOF {
			return Sample{}, io.EOF
		}
		if err != nil {
			return Sample{}, fmt.Errorf("%w: jsonl line %d: %w", errs.ErrInvalidArgument, s.lineNo+1, err)
		}
		s.lineNo++
		s.offset += int64(len(line))
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			continue
		}
		if !utf8.ValidString(trimmed) {
			return Sample{}, fmt.Errorf("%w: jsonl line %d is not valid UTF-8", errs.ErrInvalidArgument, s.lineNo)
		}

		var raw map[string]any
		if err := json.Unmarshal([]byte(trimmed), &raw); err != nil {
			return Sample{}, fmt.Errorf("%w: jsonl line %d: %w", errs.ErrInvalidArgument, s.lineNo, err)
		}
		if len(raw) > maxJSONLFields {
			return Sample{}, fmt.Errorf("%w: jsonl line %d exceeds field limit %d", errs.ErrInvalidArgument, s.lineNo, maxJSONLFields)
		}
		nodes := maxJSONLNodes
		for key, value := range raw {
			if len(key) > maxJSONLFieldBytes || !utf8.ValidString(key) {
				return Sample{}, fmt.Errorf("%w: jsonl line %d field name exceeds limit or is not valid UTF-8", errs.ErrInvalidArgument, s.lineNo)
			}
			if err := validateJSONLValue(value, 1, &nodes); err != nil {
				return Sample{}, fmt.Errorf("%w: jsonl line %d field %q: %w", errs.ErrInvalidArgument, s.lineNo, key, err)
			}
		}
		sample, err := NewSample(raw)
		if err == nil {
			s.emitted++
		}
		return sample, err
	}
}

// ByteOffset mengembalikan offset byte baris berikutnya (batas rekaman yang
// sudah dikonsumsi, termasuk newline dan baris kosong yang dilewati).
func (s *JSONLSource) ByteOffset() int64 {
	if s == nil {
		return 0
	}
	return s.offset
}

// StreamPosition mengembalikan snapshot posisi baca saat ini untuk resume
// at-least-once: Offset untuk SeekableSource.Seek, RecordsEmitted untuk
// SkipSamples pada sumber non-seekable. Setelah Seek, RecordsEmitted
// bernilai -1 (tidak diketahui dari posisi seek saja).
func (s *JSONLSource) StreamPosition() StreamPosition {
	if s == nil {
		return StreamPosition{}
	}
	return StreamPosition{Offset: s.offset, RecordsEmitted: s.emitted}
}

// Seek memindahkan pembacaan ke offset byte tertentu. Hanya sumber berbasis
// berkas (NewJSONLSource) yang mendukung Seek; sumber berbasis io.Reader
// mengembalikan ErrUnsupportedOperation. Nomor baris dihitung ulang dari
// titik seek.
func (s *JSONLSource) Seek(ctx context.Context, offset int64) error {
	if err := checkContext(ctx); err != nil {
		return err
	}
	if s == nil {
		return fmt.Errorf("%w: nil jsonl source", errs.ErrInvalidState)
	}
	if s.closed {
		return fmt.Errorf("%w: jsonl source closed", errs.ErrInvalidState)
	}
	if offset < 0 {
		return fmt.Errorf("%w: negative seek offset %d", errs.ErrInvalidArgument, offset)
	}
	if s.seekFile == nil {
		return fmt.Errorf("%w: seek requires a file-backed JSONL source", errs.ErrUnsupportedOperation)
	}
	if _, err := s.seekFile.Seek(offset, io.SeekStart); err != nil {
		return fmt.Errorf("%w: seek jsonl to %d: %w", errs.ErrInvalidArgument, offset, err)
	}
	s.reader.Reset(s.seekFile)
	s.offset = offset
	s.lineNo = 0
	s.emitted = -1
	return nil
}

// Close menutup sumber dan closer yang dimiliki (berkas/object/compressed
// yang dipasang lewat konstruktor pemilik). Idempoten.
func (s *JSONLSource) Close() error {
	if s == nil {
		return fmt.Errorf("%w: nil jsonl source", errs.ErrInvalidState)
	}
	if s.closed {
		return nil
	}
	s.closed = true
	if s.closer != nil {
		return s.closer.Close()
	}
	return nil
}
