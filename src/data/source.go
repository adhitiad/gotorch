package data

import (
	"context"
	"errors"
	"fmt"
	"io"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// Source membaca sampel secara berurutan tanpa akses acak. Next mengembalikan
// io.EOF setelah sampel terakhir. Source bukan pengganti Dataset: pemakaian
// bersamaan harus diatur oleh adapter yang memiliki batasnya sendiri.
type Source interface {
	Next(ctx context.Context) (Sample, error)
	Close() error
}

// SeekableSource adalah Source yang pembacaan berikutnya dapat dilanjutkan
// dari offset byte tertentu (resume). Offset adalah posisi byte rekaman
// berikutnya dalam representasi di belakang sumber. Implementasi hanya
// boleh mendukung Seek bila sumbernya memiliki offset stabil; selain itu
// Seek harus mengembalikan ErrUnsupportedOperation.
type SeekableSource interface {
	Source
	Seek(ctx context.Context, offset int64) error
	ByteOffset() int64
}

// StreamPosition adalah snapshot posisi baca streaming untuk resume.
// Offset adalah posisi byte rekaman berikutnya untuk sumber seekable.
// RecordsEmitted adalah jumlah sampel yang sudah dikembalikan Next sejak
// awal sumber, atau -1 bila tidak diketahui (mis. setelah Seek).
//
// Semantik pengantaran: resume dari StreamPosition yang diambil setelah
// suatu sampel diproses menghasilkan at-least-once — rekaman yang diproses
// setelah snapshot terakhir dapat muncul lagi. Exactly-once hanya dapat
// dijanjikan bila pemanggil membuat kemajuan offset atomik dengan hasil
// pemrosesan (mis. offset dicatat dalam checkpoint yang sama dengan
// output); pustaka menyediakan snapshot di batas rekaman tetapi tidak
// dapat menegakkan atomisitas sink eksternal.
type StreamPosition struct {
	Offset         int64
	RecordsEmitted int64
}

// SkipSamples membuang count sampel berikutnya dari source (untuk resume
// at-least-once pada sumber non-seekable: buka ulang dari awal lalu lewati
// sebanyak posisi yang sudah di-commit). Mengembalikan io.EOF bila sumber
// berakhir sebelum count habis.
func SkipSamples(ctx context.Context, source Source, count int64) error {
	if err := checkContext(ctx); err != nil {
		return err
	}
	if isNil(source) {
		return fmt.Errorf("%w: nil source", errs.ErrInvalidArgument)
	}
	if count < 0 {
		return fmt.Errorf("%w: negative skip count %d", errs.ErrInvalidArgument, count)
	}
	for skipped := int64(0); skipped < count; skipped++ {
		if err := checkContext(ctx); err != nil {
			return err
		}
		if _, err := source.Next(ctx); err != nil {
			return err
		}
	}
	return nil
}

// SliceSource membaca sampel dari slice yang disalin saat konstruksi. SliceSource
// menyimpan posisi sehingga Next hanya boleh dipanggil oleh satu konsumen.
type SliceSource struct {
	samples  []Sample
	position int
	closed   bool
}

var _ Source = (*SliceSource)(nil)

// NewSliceSource membentuk source di atas salinan slice sampel.
func NewSliceSource(samples []Sample) *SliceSource {
	return &SliceSource{samples: append([]Sample(nil), samples...)}
}

// KnownLength melaporkan sisa sampel yang belum dibaca; SliceSource selalu
// mengetahuinya. Source nil melaporkan (0, false).
func (s *SliceSource) KnownLength() (int64, bool) {
	if s == nil {
		return 0, false
	}
	return s.Len(), true
}

// Len mengembalikan jumlah sampel yang belum dibaca. Source nil memiliki panjang nol.
func (s *SliceSource) Len() int64 {
	if s == nil {
		return 0
	}
	return int64(len(s.samples) - s.position)
}

// Next mengembalikan sampel berikutnya atau io.EOF. Context dibatalkan, source
// nil, dan source yang sudah ditutup mengembalikan error.
func (s *SliceSource) Next(ctx context.Context) (Sample, error) {
	if err := checkContext(ctx); err != nil {
		return Sample{}, err
	}
	if s == nil {
		return Sample{}, fmt.Errorf("%w: nil source", errs.ErrInvalidState)
	}
	if s.closed {
		return Sample{}, fmt.Errorf("%w: source closed", errs.ErrInvalidState)
	}
	if s.position >= len(s.samples) {
		return Sample{}, io.EOF
	}
	sample := s.samples[s.position].Clone()
	s.position++
	return sample, nil
}

// Close menandai source sebagai selesai. Pemanggilan berulang tidak melakukan apa-apa.
func (s *SliceSource) Close() error {
	if s == nil {
		return fmt.Errorf("%w: nil source", errs.ErrInvalidState)
	}
	s.closed = true
	return nil
}

type boundedDataset struct {
	mu      sync.RWMutex
	samples []Sample
	closed  bool
}

var _ Dataset = (*boundedDataset)(nil)

func (d *boundedDataset) Len() int64 {
	if d == nil {
		return 0
	}
	d.mu.RLock()
	defer d.mu.RUnlock()
	return int64(len(d.samples))
}

func (d *boundedDataset) At(ctx context.Context, index int64) (Sample, error) {
	if err := checkContext(ctx); err != nil {
		return Sample{}, err
	}
	if d == nil {
		return Sample{}, fmt.Errorf("%w: nil dataset", errs.ErrInvalidState)
	}
	d.mu.RLock()
	defer d.mu.RUnlock()
	if d.closed {
		return Sample{}, fmt.Errorf("%w: dataset closed", errs.ErrInvalidState)
	}
	if err := checkPosition(int64(len(d.samples)), index, "dataset index"); err != nil {
		return Sample{}, err
	}
	return d.samples[index].Clone(), nil
}

func (d *boundedDataset) Close() error {
	if d == nil {
		return fmt.Errorf("%w: nil dataset", errs.ErrInvalidState)
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	d.closed = true
	return nil
}

// NewSourceDataset membaca paling banyak maxSamples sampel dari source menjadi
// Dataset berbatas memori yang dapat dipakai Batcher dan DataLoader. Batas harus
// positif dan harus masuk ke dalam jangkauan int. Sisa sampel yang tidak dibaca
// tetap berada di source; pemanggil memiliki source dan tidak ditutup oleh fungsi
// ini. Pembatalan konteks diambil alih oleh Source.Next.
func NewSourceDataset(ctx context.Context, source Source, maxSamples int64) (Dataset, error) {
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	if isNil(source) {
		return nil, fmt.Errorf("%w: nil source", errs.ErrInvalidArgument)
	}
	if maxSamples <= 0 {
		return nil, fmt.Errorf("%w: non-positive sample limit %d", errs.ErrInvalidArgument, maxSamples)
	}
	if maxSamples > int64(^uint(0)>>1) {
		return nil, fmt.Errorf("%w: sample limit %d exceeds int range", errs.ErrShapeOverflow, maxSamples)
	}
	initial := int(maxSamples)
	if initial > 1024 {
		initial = 1024
	}
	samples := make([]Sample, 0, initial)
	for index := int64(0); index < maxSamples; index++ {
		if err := checkContext(ctx); err != nil {
			return nil, err
		}
		sample, err := source.Next(ctx)
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, fmt.Errorf("%w: source sample %d", err, index)
		}
		samples = append(samples, sample.Clone())
	}
	return &boundedDataset{samples: samples}, nil
}
