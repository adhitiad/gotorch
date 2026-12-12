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
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/errs"
)

const (
	maxCSVColumns     = 4096
	maxCSVFieldBytes  = 1024 * 1024
	maxCSVRecordBytes = 4 * 1024 * 1024
)

var errCSVRecordTooLarge = fmt.Errorf("%w: csv record limit %d bytes exceeded", errs.ErrInvalidArgument, maxCSVRecordBytes)

// csvLimitedReader membatasi jumlah byte yang dapat diserap csv.Reader
// untuk satu rekaman logis (di luar quote) sebelum pemeriksaan
// pasca-baca sempat materialisasi field raksasa. State quote dilacak
// dari byte yang dialirkan: quote membuka hanya di awal field, dan
// "" di dalam quote adalah escape. Byte sesudah limit disampaikan
// pada panggilan ini (terbatas satu chunk bufio), panggilan berikut
// mengembalikan errCSVRecordTooLarge.
type csvLimitedReader struct {
	r          io.Reader
	lineBytes  int64
	inQuotes   bool
	fieldStart bool
	// pendingQuote berarti byte terakhir chunk sebelumnya adalah '"'
	// di dalam quotes yang belum dapat diputuskan: ia adalah separuh
	// pertama escape "" bila byte berikutnya juga '"', atau quote
	// penutup bila bukan. Tanpa state ini, escape yang terbelah antar
	// chunk membuat pelacak kehilangan sinkronisasi (mengira quote
	// penutup) dan newline tertanam berikutnya me-reset budget,
	// membiarkan record raksasa teralokasi penuh lolos limiter.
	pendingQuote bool
	exceeded     bool
}

func (l *csvLimitedReader) Read(p []byte) (int, error) {
	if l.exceeded {
		return 0, errCSVRecordTooLarge
	}
	// Batasi satu panggilan bacaan agar tidak melampaui limit lebih
	// dari satu byte yang diizinkan untuk deteksi.
	allowance := maxCSVRecordBytes - l.lineBytes + 1
	if allowance < 1 {
		l.exceeded = true
		return 0, errCSVRecordTooLarge
	}
	if int64(len(p)) > allowance {
		p = p[:allowance]
	}
	n, err := l.r.Read(p)
	for i := 0; i < n; i++ {
		b := p[i]
		if l.pendingQuote {
			l.pendingQuote = false
			if b == '"' {
				// Separuh kedua escape "" yang terbelah antar-chunk:
				// tetap di dalam quotes.
				l.lineBytes++
				l.fieldStart = false
				continue
			}
			// Quote sebelumnya adalah penutup; byte ini diproses
			// sebagai byte luar-quote di bawah.
			l.inQuotes = false
		}
		if l.inQuotes {
			if b == '"' {
				if i+1 < n {
					if p[i+1] == '"' {
						i++
						l.lineBytes += 2
					} else {
						l.inQuotes = false
						l.lineBytes++
					}
				} else {
					// Byte terakhir chunk: tunda keputusan sampai
					// byte pertama chunk berikut (pendingQuote).
					l.pendingQuote = true
					l.lineBytes++
				}
			} else {
				l.lineBytes++
			}
			l.fieldStart = false
			continue
		}
		if b == '"' && l.fieldStart {
			l.inQuotes = true
			l.lineBytes++
			l.fieldStart = false
			continue
		}
		if b == '\n' {
			l.lineBytes = 0
			l.fieldStart = true
			continue
		}
		l.lineBytes++
		l.fieldStart = b == ','
	}
	if l.lineBytes > maxCSVRecordBytes {
		l.exceeded = true
	}
	return n, err
}

// CSVSource membaca berkas CSV dari baris pertama sebagai header (nama field)
// dan baris berikutnya sebagai nilai field Sample. Sumber ini milik satu
// konsumen dan tidak aman untuk pemakaian bersamaan tanpa kunci eksternal.
//
// CSVSource tidak mengimplementasikan SeekableSource: offset byte yang
// stabil tidak tersedia lewat csv.Reader yang meng-buffer di depan, dan
// resume harus membaca ulang header dari awal. Lihat JSONLSource untuk
// resume berbasis offset.
type CSVSource struct {
	reader *csv.Reader
	file   *os.File
	closer io.Closer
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
	return newCSVSourceFromReader(file, file, file)
}

// NewCSVSourceFromReader membentuk sumber dari pembaca io.Reader. Pembaca
// tidak ditutup oleh Close; kepemilikan tetap di pemanggil.
func NewCSVSourceFromReader(r io.Reader) (*CSVSource, error) {
	return newCSVSourceFromReader(r, nil, nil)
}

func (s *CSVSource) closeOwned() {
	if s.closer != nil {
		_ = s.closer.Close()
	} else if s.file != nil {
		_ = s.file.Close()
	}
}

func newCSVSourceFromReader(r io.Reader, closer io.Closer, file *os.File) (*CSVSource, error) {
	reader := csv.NewReader(&csvLimitedReader{r: r, fieldStart: true})
	reader.FieldsPerRecord = -1 // izinkan jumlah bervariasi per baris
	reader.LazyQuotes = true    // terima tanda petik longgar

	src := &CSVSource{
		reader: reader,
		file:   file,
		closer: closer,
	}

	header, err := reader.Read()
	if err != nil {
		if err == io.EOF {
			return src, nil // berkas kosong, sumber tidak menghasilkan apa-apa
		}
		src.closeOwned()
		return nil, fmt.Errorf("%w: cannot read csv header: %w", errs.ErrInvalidArgument, err)
	}
	if len(header) > maxCSVColumns {
		src.closeOwned()
		return nil, fmt.Errorf("%w: csv header exceeds column limit %d", errs.ErrInvalidArgument, maxCSVColumns)
	}
	seenHeaders := make(map[string]bool, len(header))
	for i, h := range header {
		header[i] = strings.TrimSpace(h)
		if header[i] == "" {
			src.closeOwned()
			return nil, fmt.Errorf("%w: empty csv header at column %d", errs.ErrInvalidArgument, i)
		}
		if len(header[i]) > maxCSVFieldBytes || !utf8.ValidString(header[i]) {
			src.closeOwned()
			return nil, fmt.Errorf("%w: csv header column %d exceeds size limit or is not valid UTF-8", errs.ErrInvalidArgument, i)
		}
		// Nama duplikat (setelah trim) akan saling menimpa di peta
		// field baris (bug-hunt C6); tolak di konstruksi.
		if seenHeaders[header[i]] {
			src.closeOwned()
			return nil, fmt.Errorf("%w: duplicate csv header %q at column %d", errs.ErrInvalidArgument, header[i], i)
		}
		seenHeaders[header[i]] = true
	}
	src.header = header
	return src, nil
}

// Next mengembalikan sampel berikutnya dari baris CSV, atau io.EOF di akhir
// berkas. Context dibatalkan, sumber nil, dan sumber yang sudah ditutup
// mengembalikan error. Setiap field divalidasi UTF-8 dan ukurannya, dan
// total byte satu rekaman dibatasi maxCSVRecordBytes.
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
	if len(record) > maxCSVColumns {
		return Sample{}, fmt.Errorf("%w: csv line %d exceeds column limit %d", errs.ErrInvalidArgument, s.lineNo, maxCSVColumns)
	}

	fields := make(map[string]any, len(s.header))
	var totalBytes int64
	for i, name := range s.header {
		value := ""
		if i < len(record) {
			value = record[i]
		}
		if len(value) > maxCSVFieldBytes || !utf8.ValidString(value) {
			return Sample{}, fmt.Errorf("%w: csv line %d field %q exceeds size limit or is not valid UTF-8", errs.ErrInvalidArgument, s.lineNo, name)
		}
		totalBytes += int64(len(value))
		if totalBytes > maxCSVRecordBytes {
			return Sample{}, fmt.Errorf("%w: csv line %d exceeds record limit %d bytes", errs.ErrInvalidArgument, s.lineNo, maxCSVRecordBytes)
		}
		fields[name] = value
	}
	return NewSample(fields)
}

// Close menutup sumber dan closer yang dimiliki (berkas/object yang dipasang
// lewat konstruktor pemilik). Idempoten.
func (s *CSVSource) Close() error {
	if s == nil {
		return fmt.Errorf("%w: nil csv source", errs.ErrInvalidState)
	}
	if s.closed {
		return nil
	}
	s.closed = true
	if s.closer != nil {
		return s.closer.Close()
	}
	if s.file != nil {
		return s.file.Close()
	}
	return nil
}
