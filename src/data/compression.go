package data

import (
	"compress/gzip"
	"fmt"
	"io"

	"github.com/adhitiad/gotorch/src/errs"
)

// CompressionFormat adalah format kompresi yang didukung oleh
// NewCompressedReader. Hanya format dari pustaka standar yang didukung.
type CompressionFormat string

const (
	// CompressionNone tidak mengompresi; reader tetap dibatasi total byte.
	CompressionNone CompressionFormat = "none"
	// CompressionGzip membaca aliran gzip (compress/gzip).
	CompressionGzip CompressionFormat = "gzip"
)

// IsValid melaporkan apakah format dikenal (termasuk none).
func (f CompressionFormat) IsValid() bool {
	switch f {
	case CompressionNone, CompressionGzip:
		return true
	default:
		return false
	}
}

// DefaultMaxDecompressedBytes adalah batas total byte terbaca default untuk
// NewCompressedReader bila MaxDecompressedBytes nol (1 GiB). Batas ini
// adalah pertahanan expansion-bomb: data terkompresi kecil tidak dapat
// mengembang tanpa batas menjadi memori.
const DefaultMaxDecompressedBytes int64 = 1 << 30

// CompressedReaderOptions mengonfigurasi NewCompressedReader.
type CompressedReaderOptions struct {
	// Format adalah format kompresi; kosong tidak valid kecuali
	// CompressionNone/CompressionGzip eksplisit. Gunakan CompressionNone
	// untuk hanya batas total byte.
	Format CompressionFormat
	// MaxDecompressedBytes membatasi total byte hasil baca; nol berarti
	// DefaultMaxDecompressedBytes. Negatif tidak valid.
	MaxDecompressedBytes int64
}

// limitedReadCloser membatasi total byte yang dibaca dan menutup seluruh
// rantai closer di belakangnya.
type limitedReadCloser struct {
	reader   io.Reader
	closers  []io.Closer
	maxBytes int64
	total    int64
	exceeded bool
}

func (l *limitedReadCloser) Read(p []byte) (int, error) {
	if l.exceeded {
		return 0, fmt.Errorf("%w: decompressed size exceeds limit %d bytes", errs.ErrInvalidArgument, l.maxBytes)
	}
	if len(p) == 0 {
		return 0, nil
	}
	// Baca paling banyak sisa anggaran + 1 byte agar pelanggaran terdeteksi
	// pada read yang sama tanpa membaca jauh melampaui batas.
	remaining := l.maxBytes - l.total
	want := int64(len(p))
	if want > remaining+1 {
		want = remaining + 1
	}
	if want <= 0 {
		want = 1
	}
	n, err := l.reader.Read(p[:want])
	l.total += int64(n)
	if l.total > l.maxBytes {
		l.exceeded = true
		// Byte yang melampaui anggaran tidak diserahkan ke pemanggil.
		return 0, fmt.Errorf("%w: decompressed size exceeds limit %d bytes", errs.ErrInvalidArgument, l.maxBytes)
	}
	return n, err
}

func (l *limitedReadCloser) Close() error {
	var combined error
	for _, closer := range l.closers {
		if err := closer.Close(); err != nil && combined == nil {
			combined = err
		}
	}
	return combined
}

// NewCompressedReader membungkus r dengan dekoder format yang diminta dan
// batas total byte terbaca. Penutupan hasil menutup gzip reader (bila ada)
// dan r bila r adalah io.Closer. Format tidak dikenal, batas negatif, dan
// header gzip yang rusak ditolak dengan ErrInvalidArgument.
func NewCompressedReader(r io.Reader, opts CompressedReaderOptions) (io.ReadCloser, error) {
	if isNil(r) {
		return nil, fmt.Errorf("%w: nil reader", errs.ErrInvalidArgument)
	}
	if !opts.Format.IsValid() {
		return nil, fmt.Errorf("%w: unknown compression format %q", errs.ErrInvalidArgument, opts.Format)
	}
	if opts.MaxDecompressedBytes < 0 {
		return nil, fmt.Errorf("%w: negative max decompressed bytes %d", errs.ErrInvalidArgument, opts.MaxDecompressedBytes)
	}
	maxBytes := opts.MaxDecompressedBytes
	if maxBytes == 0 {
		maxBytes = DefaultMaxDecompressedBytes
	}
	var base io.Reader = r
	var closers []io.Closer
	if opts.Format == CompressionGzip {
		gz, err := gzip.NewReader(r)
		if err != nil {
			return nil, fmt.Errorf("%w: invalid gzip stream: %w", errs.ErrInvalidArgument, err)
		}
		base = gz
		closers = append(closers, gz)
	}
	if closer, ok := r.(io.Closer); ok {
		closers = append(closers, closer)
	}
	return &limitedReadCloser{reader: base, closers: closers, maxBytes: maxBytes}, nil
}
