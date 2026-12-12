package audio

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Kontrak tensor audio pada paket ini: waveform mono float32 [samples]
// atau [batch, samples] untuk bentuk batch. Semua fungsi adalah murni
// (tidak memutasi masukan) dan memiliki tensor hasil oleh pemanggil.

func readWaveValues(t *tensor.Tensor) ([]float64, []int64, error) {
	if t == nil {
		return nil, nil, fmt.Errorf("%w: nil waveform tensor", errs.ErrInvalidArgument)
	}
	meta, err := t.Metadata()
	if err != nil {
		return nil, nil, err
	}
	dims := append([]int64(nil), meta.Shape().Dims()...)
	if len(dims) != 1 && len(dims) != 2 {
		return nil, nil, fmt.Errorf("%w: waveform rank %d, want 1 [samples] or 2 [batch, samples]", errs.ErrInvalidShape, len(dims))
	}
	switch meta.DType() {
	case dtype.Float32:
		values, err := tensor.Read[float32](t)
		if err != nil {
			return nil, nil, err
		}
		out := make([]float64, len(values))
		for i, v := range values {
			out[i] = float64(v)
		}
		return out, dims, nil
	case dtype.Float64:
		values, err := tensor.Read[float64](t)
		return values, dims, err
	default:
		return nil, nil, fmt.Errorf("%w: waveform dtype %s (float32/float64 only)", errs.ErrUnsupportedDType, meta.DType())
	}
}

func writeWaveValues(elementType dtype.DType, dims []int64, values []float64) (*tensor.Tensor, error) {
	out, err := tensor.NewTensor(elementType, dims...)
	if err != nil {
		return nil, err
	}
	if elementType == dtype.Float32 {
		converted := make([]float32, len(values))
		for i, v := range values {
			converted[i] = float32(v)
		}
		err = tensor.Write(out, converted)
	} else {
		err = tensor.Write(out, values)
	}
	if err != nil {
		_ = out.Close()
		return nil, err
	}
	return out, nil
}

func waveDType(t *tensor.Tensor) (dtype.DType, error) {
	meta, err := t.Metadata()
	if err != nil {
		return dtype.Invalid, err
	}
	return meta.DType(), nil
}

// ResampleLinear mengubah laju sampel waveform dengan interpolasi linear.
// Ini adalah resampler sederhana yang terdokumentasi apa adanya (bukan
// sinc/anti-aliasing): untuk downsampling berat, aliasing dapat terdengar
// dan pembaca bertanggung jawab melakukan lowpass sebelum memanggilnya.
// Laju harus positif; panjang keluaran adalah round(n * to/from) minimum 1.
func ResampleLinear(wave *tensor.Tensor, fromRate, toRate int64) (*tensor.Tensor, error) {
	if fromRate <= 0 || toRate <= 0 {
		return nil, fmt.Errorf("%w: sample rates must be positive (%d -> %d)", errs.ErrInvalidArgument, fromRate, toRate)
	}
	elementType, err := waveDType(wave)
	if err != nil {
		return nil, err
	}
	values, dims, err := readWaveValues(wave)
	if err != nil {
		return nil, err
	}
	var batch, samples int64 = 1, dims[0]
	if len(dims) == 2 {
		batch, samples = dims[0], dims[1]
	}
	if samples == 0 {
		return nil, fmt.Errorf("%w: empty waveform cannot be resampled", errs.ErrInvalidShape)
	}
	// Penjaga overflow eksplisit (audit menyeluruh 2026-12-10): perkalian
	// samples*toRate dan batch*outSamples harus tetap dalam int64 dan
	// muat dalam int sebelum alokasi, alih-alih membungkus diam-diam.
	const maxInt64 = int64(^uint64(0) >> 1)
	if samples > 0 && toRate > maxInt64/samples {
		return nil, fmt.Errorf("%w: resampled length overflow for %d samples at rate %d", errs.ErrInvalidShape, samples, toRate)
	}
	numerator := samples*toRate + fromRate/2
	if numerator < 0 {
		return nil, fmt.Errorf("%w: resampled length overflow for %d samples at rate %d", errs.ErrInvalidShape, samples, toRate)
	}
	outSamples := numerator / fromRate
	if outSamples < 1 {
		outSamples = 1
	}
	if batch > 0 && outSamples > maxInt64/batch {
		return nil, fmt.Errorf("%w: resampled output size overflow", errs.ErrInvalidShape)
	}
	maxInt := int64(^uint(0) >> 1)
	totalOut := batch * outSamples
	if totalOut > maxInt {
		return nil, fmt.Errorf("%w: resampled output size %d exceeds addressable memory", errs.ErrInvalidShape, totalOut)
	}
	out := make([]float64, int(totalOut))
	ratio := float64(fromRate) / float64(toRate)
	for b := int64(0); b < batch; b++ {
		row := values[b*samples : (b+1)*samples]
		for i := int64(0); i < outSamples; i++ {
			pos := float64(i) * ratio
			lo := int64(math.Floor(pos))
			hi := lo + 1
			if hi >= samples {
				hi = samples - 1
			}
			if lo >= samples {
				lo = samples - 1
			}
			frac := pos - float64(lo)
			if hi == lo {
				frac = 0
			}
			out[b*outSamples+i] = row[lo]*(1-frac) + row[hi]*frac
		}
	}
	if len(dims) == 1 {
		return writeWaveValues(elementType, []int64{outSamples}, out)
	}
	return writeWaveValues(elementType, []int64{batch, outSamples}, out)
}

// HannWindow menghasilkan jendela Hann periodik atau simetris sepanjang n.
func HannWindow(n int64, periodic bool) ([]float64, error) {
	if n <= 0 {
		return nil, fmt.Errorf("%w: window size must be positive, got %d", errs.ErrInvalidArgument, n)
	}
	if n > storage.MaxAllocationBytes/8 {
		return nil, fmt.Errorf("%w: window size %d exceeds allocation limit", errs.ErrResourceExhausted, n)
	}
	out := make([]float64, n)
	if n == 1 {
		out[0] = 1
		return out, nil
	}
	denom := float64(n)
	if !periodic {
		denom = float64(n - 1)
	}
	for i := int64(0); i < n; i++ {
		out[i] = 0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/denom)
	}
	return out, nil
}

// checkedMulInt64 mengalikan dua int64 positif dengan deteksi overflow.
func checkedMulInt64(a, b int64) (int64, bool) {
	if a < 0 || b < 0 {
		return 0, false
	}
	if a != 0 && b > math.MaxInt64/a {
		return 0, false
	}
	return a * b, true
}

// FrameWaveform memotong waveform menjadi frame [batch, frames, frameSize]
// dengan hopSize dan padding nol di kanan bila pad=true. Tanpa padding,
// frame terakhir yang tidak lengkap dibuang. FrameSize dan hop wajib positif.
func FrameWaveform(wave *tensor.Tensor, frameSize, hopSize int64, pad bool) (*tensor.Tensor, error) {
	if frameSize <= 0 || hopSize <= 0 {
		return nil, fmt.Errorf("%w: frame/hop sizes must be positive (%d/%d)", errs.ErrInvalidArgument, frameSize, hopSize)
	}
	elementType, err := waveDType(wave)
	if err != nil {
		return nil, err
	}
	values, dims, err := readWaveValues(wave)
	if err != nil {
		return nil, err
	}
	var batch, samples int64 = 1, dims[0]
	if len(dims) == 2 {
		batch, samples = dims[0], dims[1]
	}
	var frames int64
	if pad {
		if samples == 0 {
			frames = 0
		} else {
			frames = 1 + (samples-frameSize+hopSize-1)/hopSize
			if frames < 1 {
				frames = 1
			}
		}
	} else {
		if samples < frameSize {
			frames = 0
		} else {
			frames = (samples-frameSize)/hopSize + 1
		}
	}
	if frames == 0 {
		return nil, fmt.Errorf("%w: waveform of %d samples yields no frames of %d", errs.ErrInvalidShape, samples, frameSize)
	}

	// Produk ukuran output harus diperiksa sebelum alokasi (overflow
	// int64 membungkus menjadi panjang negatif dan panic makeslice).
	total, ok := checkedMulInt64(batch, frames)
	if ok {
		total, ok = checkedMulInt64(total, frameSize)
	}
	if !ok || total > (1<<48)/8 {
		return nil, fmt.Errorf("%w: framed output %dx%dx%d overflows allocation", errs.ErrShapeOverflow, batch, frames, frameSize)
	}
	out := make([]float64, int(total))
	for b := int64(0); b < batch; b++ {
		row := values[b*samples : (b+1)*samples]
		for f := int64(0); f < frames; f++ {
			start := f * hopSize
			for i := int64(0); i < frameSize; i++ {
				if start+i < samples {
					out[(b*frames+f)*frameSize+i] = row[start+i]
				}
			}
		}
	}
	return writeWaveValues(elementType, []int64{batch, frames, frameSize}, out)
}

// ApplyWindow mengalikan setiap frame [batch, frames, frameSize] dengan
// jendela sepanjang frameSize (broadcast atas batch dan frames).
func ApplyWindow(frames *tensor.Tensor, window []float64) (*tensor.Tensor, error) {
	if frames == nil {
		return nil, fmt.Errorf("%w: nil frames tensor", errs.ErrInvalidArgument)
	}
	meta, err := frames.Metadata()
	if err != nil {
		return nil, err
	}
	dims := meta.Shape().Dims()
	if len(dims) != 3 {
		return nil, fmt.Errorf("%w: frames rank %d, want 3 [batch, frames, frameSize]", errs.ErrInvalidShape, len(dims))
	}
	if int64(len(window)) != dims[2] {
		return nil, fmt.Errorf("%w: window length %d != frame size %d", errs.ErrInvalidArgument, len(window), dims[2])
	}
	return applyWindow3D(frames, window)
}

func applyWindow3D(frames *tensor.Tensor, window []float64) (*tensor.Tensor, error) {
	meta, err := frames.Metadata()
	if err != nil {
		return nil, err
	}
	dims := meta.Shape().Dims()
	elementType := meta.DType()
	if elementType != dtype.Float32 && elementType != dtype.Float64 {
		return nil, fmt.Errorf("%w: frames dtype %s (float32/float64 only)", errs.ErrUnsupportedDType, elementType)
	}
	values, err := readFlatFloats(frames)
	if err != nil {
		return nil, err
	}
	frameSize := dims[2]
	for i := range values {
		values[i] *= window[int64(i)%frameSize]
	}
	return writeWaveValues(elementType, dims, values)
}

func readFlatFloats(t *tensor.Tensor) ([]float64, error) {
	meta, err := t.Metadata()
	if err != nil {
		return nil, err
	}
	switch meta.DType() {
	case dtype.Float32:
		values, err := tensor.Read[float32](t)
		if err != nil {
			return nil, err
		}
		out := make([]float64, len(values))
		for i, v := range values {
			out[i] = float64(v)
		}
		return out, nil
	case dtype.Float64:
		return tensor.Read[float64](t)
	default:
		return nil, fmt.Errorf("%w: dtype %s (float32/float64 only)", errs.ErrUnsupportedDType, meta.DType())
	}
}
