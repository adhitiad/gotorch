package data

import (
	"context"
	"fmt"
	"image"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// DefaultMaxVideoFrames membatasi jumlah frame yang dimuat dari satu
// direktori frame sequence bila opsi tidak mengaturnya.
const DefaultMaxVideoFrames = 1024

// Frame adalah satu frame terdekode dari frame sequence beserta
// timestamp milidetiknya dalam sequence.
type Frame struct {
	TimestampMillis int64
	Image           image.Image
}

// FrameSequenceOptions mengonfigurasi LoadFrameSequence.
type FrameSequenceOptions struct {
	// FPS dipakai untuk menghitung timestamp; nol berarti timestamp
	// adalah indeks frame dikali 1000 ms.
	FPS float64
	// MaxFrames membatasi jumlah file frame; nol berarti
	// DefaultMaxVideoFrames. Melebihi batas adalah error (tidak dipotong
	// diam-diam).
	MaxFrames int
	// Decode membatasi setiap file gambar per frame.
	Decode ImageDecodeOptions
}

func (o FrameSequenceOptions) validate() (int, error) {
	maxFrames := o.MaxFrames
	if maxFrames == 0 {
		maxFrames = DefaultMaxVideoFrames
	}
	if maxFrames < 0 {
		return 0, fmt.Errorf("%w: negative max video frames %d", errs.ErrInvalidArgument, o.MaxFrames)
	}
	if o.FPS < 0 || math.IsNaN(o.FPS) || math.IsInf(o.FPS, 0) {
		return 0, fmt.Errorf("%w: invalid video FPS %v", errs.ErrInvalidArgument, o.FPS)
	}
	if err := o.Decode.Validate(); err != nil {
		return 0, err
	}
	return maxFrames, nil
}

func isImageFilename(name string) bool {
	switch strings.ToLower(filepath.Ext(name)) {
	case ".png", ".jpg", ".jpeg", ".gif":
		return true
	default:
		return false
	}
}

// LoadFrameSequence membaca direktori berisi file gambar berurutan
// (png/jpg/jpeg/gif) sebagai frame sequence: nama file terurut menentukan
// urutan frame, timestamp dihitung dari FPS (atau indeks * 1000 ms).
// Codec video terkompresi (H.264 dsb.) tidak didukung — tidak ada decoder
// seperti itu di dependensi yang diizinkan; input video yang sah adalah
// frame sequences. Jumlah file melebihi MaxFrames ditolak.
func LoadFrameSequence(ctx context.Context, dir string, opts FrameSequenceOptions) ([]Frame, error) {
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	maxFrames, err := opts.validate()
	if err != nil {
		return nil, err
	}
	if strings.TrimSpace(dir) == "" {
		return nil, fmt.Errorf("%w: empty frame sequence directory", errs.ErrInvalidArgument)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("%w: read frame directory %q: %w", errs.ErrInvalidArgument, dir, err)
	}
	var names []string
	for _, entry := range entries {
		if entry.IsDir() || entry.Type()&os.ModeSymlink != 0 || !isImageFilename(entry.Name()) {
			continue
		}
		names = append(names, entry.Name())
	}
	// os.ReadDir mengurutkan berdasarkan nama file; urutan itu adalah
	// urutan frame yang deterministik.
	if len(names) > maxFrames {
		return nil, fmt.Errorf("%w: frame count %d exceeds limit %d", errs.ErrInvalidArgument, len(names), maxFrames)
	}
	frames := make([]Frame, 0, len(names))
	for index, name := range names {
		if err := checkContext(ctx); err != nil {
			return nil, err
		}
		file, err := os.Open(filepath.Join(dir, name))
		if err != nil {
			return nil, fmt.Errorf("%w: open frame %q: %w", errs.ErrInvalidArgument, name, err)
		}
		img, err := DecodeImage(file, opts.Decode)
		_ = file.Close()
		if err != nil {
			return nil, fmt.Errorf("%w: frame %q: %w", errs.ErrInvalidArgument, name, err)
		}
		var timestamp int64
		if opts.FPS > 0 {
			timestamp = int64(math.Round(float64(index) * 1000.0 / opts.FPS))
		} else {
			timestamp = int64(index) * 1000
		}
		frames = append(frames, Frame{TimestampMillis: timestamp, Image: img})
	}
	return frames, nil
}

// SampleFrames mengambil setiap frame ke-stride mulai dari frame pertama,
// dan membatasi jumlah hasil ke maxFrames bila positif. Timestamp asli
// dipertahankan pada setiap frame yang dipilih.
func SampleFrames(frames []Frame, stride, maxFrames int) ([]Frame, error) {
	if stride < 1 {
		return nil, fmt.Errorf("%w: frame stride must be positive, got %d", errs.ErrInvalidArgument, stride)
	}
	if maxFrames < 0 {
		return nil, fmt.Errorf("%w: negative max sampled frames %d", errs.ErrInvalidArgument, maxFrames)
	}
	out := make([]Frame, 0, len(frames))
	for index := 0; index < len(frames); index += stride {
		out = append(out, frames[index])
		if maxFrames > 0 && len(out) >= maxFrames {
			break
		}
	}
	return out, nil
}

// FrameToSample mempraproses satu frame dan menambahkan metadata
// frame_index/timestamp_ms yang dipertahankan.
func FrameToSample(ctx context.Context, frame Frame, index int64, opts ImagePreprocessOptions) (Sample, error) {
	base, err := PreprocessImage(ctx, frame.Image, opts)
	if err != nil {
		return Sample{}, err
	}
	fields := make(map[string]any, len(base.Names())+2)
	for _, name := range base.Names() {
		value, _ := base.Value(name)
		fields[name] = value
	}
	fields["frame_index"] = index
	fields["timestamp_ms"] = frame.TimestampMillis
	return NewSample(fields)
}

// FramesToSamples mempraproses seluruh frame sequence secara berurutan.
func FramesToSamples(ctx context.Context, frames []Frame, opts ImagePreprocessOptions) ([]Sample, error) {
	out := make([]Sample, 0, len(frames))
	for index, frame := range frames {
		if err := checkContext(ctx); err != nil {
			return nil, err
		}
		sample, err := FrameToSample(ctx, frame, int64(index), opts)
		if err != nil {
			return nil, fmt.Errorf("frame %d: %w", index, err)
		}
		out = append(out, sample)
	}
	return out, nil
}
