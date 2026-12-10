package audio

import (
	"fmt"
	"math"
	"math/cmplx"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func nextPow2(n int64) int64 {
	p := int64(1)
	for p < n {
		if p > math.MaxInt64/2 {
			return -1
		}
		p <<= 1
	}
	return p
}

func isPow2(n int64) bool { return n > 0 && n&(n-1) == 0 }

// fftInPlace menghitung DFT radix-2 iteratif in-place; len(x) harus pangkat dua.
func fftInPlace(x []complex128) {
	n := len(x)
	for i, j := 1, 0; i < n; i++ {
		bit := n >> 1
		for ; j&bit != 0; bit >>= 1 {
			j &^= bit
		}
		j |= bit
		if i < j {
			x[i], x[j] = x[j], x[i]
		}
	}
	for length := 2; length <= n; length <<= 1 {
		angle := -2 * math.Pi / float64(length)
		wlen := complex(math.Cos(angle), math.Sin(angle))
		for i := 0; i < n; i += length {
			w := complex(1, 0)
			half := length / 2
			for k := 0; k < half; k++ {
				u := x[i+k]
				v := x[i+k+half] * w
				x[i+k] = u + v
				x[i+k+half] = u - v
				w *= wlen
			}
		}
	}
}

// magnitudeRows menghitung spektrogram magnitudo untuk baris-baris frame
// datar: values disusun [batch, frames, frameSize], keluaran
// [batch, frames, fftSize/2+1] sebagai float64 datar.
func magnitudeRows(values []float64, batch, frames, frameSize, fftSize int64) []float64 {
	bins := fftSize/2 + 1
	out := make([]float64, int(batch*frames*bins))
	buffer := make([]complex128, int(fftSize))
	for b := int64(0); b < batch; b++ {
		for f := int64(0); f < frames; f++ {
			base := (b*frames + f) * frameSize
			for i := range buffer {
				buffer[i] = 0
			}
			for i := int64(0); i < frameSize; i++ {
				buffer[i] = complex(values[base+i], 0)
			}
			fftInPlace(buffer)
			outBase := (b*frames + f) * bins
			for k := int64(0); k < bins; k++ {
				out[outBase+k] = cmplx.Abs(buffer[k])
			}
		}
	}
	return out
}

// MagnitudeSpectrogram menghitung spektrogram magnitudo dari frame tensor
// rank-2 [frames, frameSize]. fftSize harus pangkat dua (0 berarti
// pangkat dua terkecil >= frameSize); frame yang lebih panjang dari
// fftSize eksplisit ditolak. Keluaran rank-2 [frames, fftSize/2+1] dalam
// dtype yang sama dengan masukan (float32/float64).
func MagnitudeSpectrogram(frames *tensor.Tensor, fftSize int64) (*tensor.Tensor, error) {
	if frames == nil {
		return nil, fmt.Errorf("%w: nil frames tensor", errs.ErrInvalidArgument)
	}
	meta, err := frames.Metadata()
	if err != nil {
		return nil, err
	}
	dims := meta.Shape().Dims()
	if len(dims) != 2 {
		return nil, fmt.Errorf("%w: frames rank %d, want 2 [frames, frameSize]", errs.ErrInvalidShape, len(dims))
	}
	numFrames, frameSize := dims[0], dims[1]
	if frameSize <= 0 {
		return nil, fmt.Errorf("%w: frame size must be positive", errs.ErrInvalidShape)
	}
	resolvedFFT := fftSize
	if resolvedFFT == 0 {
		if frameSize > int64(1)<<62 {
			return nil, fmt.Errorf("%w: frame size %d overflows FFT size computation", errs.ErrShapeOverflow, frameSize)
		}
		resolvedFFT = nextPow2(frameSize)
	}
	if resolvedFFT > 0 && numFrames > 0 {
		bins := resolvedFFT/2 + 1
		if bins > 0 && numFrames > math.MaxInt64/bins {
			return nil, fmt.Errorf("%w: spectrogram output %d x %d overflows", errs.ErrShapeOverflow, numFrames, bins)
		}
	}
	if !isPow2(resolvedFFT) {
		return nil, fmt.Errorf("%w: FFT size %d must be a power of two", errs.ErrInvalidArgument, resolvedFFT)
	}
	if frameSize > resolvedFFT {
		return nil, fmt.Errorf("%w: frame size %d exceeds FFT size %d", errs.ErrInvalidArgument, frameSize, resolvedFFT)
	}
	// Buffer FFT complex128 tidak boleh melampaui batas alokasi
	// runtime (makeslice panic untuk fftSize absurd).
	if resolvedFFT > (1<<48)/16 {
		return nil, fmt.Errorf("%w: FFT size %d exceeds allocation limit", errs.ErrShapeOverflow, resolvedFFT)
	}
	elementType := meta.DType()
	if elementType != dtype.Float32 && elementType != dtype.Float64 {
		return nil, fmt.Errorf("%w: frames dtype %s (float32/float64 only)", errs.ErrUnsupportedDType, elementType)
	}
	values, err := readFlatFloats(frames)
	if err != nil {
		return nil, err
	}
	mags := magnitudeRows(values, 1, numFrames, frameSize, resolvedFFT)
	return writeWaveValues(elementType, []int64{numFrames, resolvedFFT/2 + 1}, mags)
}

func hzToMel(f float64) float64 { return 2595 * math.Log10(1+f/700) }
func melToHz(m float64) float64 { return 700 * (math.Pow(10, m/2595) - 1) }

// MelFilterbank membangun bank filter mel segitiga HTK: keluaran
// [numMels, fftSize/2+1] berlaku pada spektrogram magnitudo (atau
// dayanya). fmax 0 berarti Nyquist.
func MelFilterbank(sampleRate, fftSize, numMels int64, fmin, fmax float64) (*tensor.Tensor, error) {
	if sampleRate <= 0 {
		return nil, fmt.Errorf("%w: sample rate must be positive, got %d", errs.ErrInvalidArgument, sampleRate)
	}
	if !isPow2(fftSize) || fftSize < 2 {
		return nil, fmt.Errorf("%w: FFT size %d must be a power of two >= 2", errs.ErrInvalidArgument, fftSize)
	}
	if numMels <= 0 {
		return nil, fmt.Errorf("%w: num mels must be positive, got %d", errs.ErrInvalidArgument, numMels)
	}
	nyquist := float64(sampleRate) / 2
	if fmax == 0 {
		fmax = nyquist
	}
	if fmin < 0 || fmin >= fmax || fmax > nyquist {
		return nil, fmt.Errorf("%w: invalid mel range [%v,%v] for sample rate %d", errs.ErrInvalidArgument, fmin, fmax, sampleRate)
	}
	bins := fftSize/2 + 1
	if total, ok := checkedMulInt64(numMels, bins); !ok || total > (1<<48)/8 {
		return nil, fmt.Errorf("%w: mel filterbank %d x %d overflows allocation", errs.ErrShapeOverflow, numMels, bins)
	}
	points := make([]float64, numMels+2)
	melMin, melMax := hzToMel(fmin), hzToMel(fmax)
	for i := range points {
		points[i] = melToHz(melMin + (melMax-melMin)*float64(i)/float64(numMels+1))
	}
	filter := make([]float64, int(numMels*bins))
	for m := int64(0); m < numMels; m++ {
		left, center, right := points[m], points[m+1], points[m+2]
		for k := int64(0); k < bins; k++ {
			freq := float64(k) * float64(sampleRate) / float64(fftSize)
			var weight float64
			switch {
			case freq < left || freq > right:
				weight = 0
			case freq <= center:
				if center > left {
					weight = (freq - left) / (center - left)
				}
			default:
				if right > center {
					weight = (right - freq) / (right - center)
				}
			}
			filter[m*bins+k] = weight
		}
	}
	return writeWaveValues(dtype.Float32, []int64{numMels, bins}, filter)
}

// MelOptions mengonfigurasi MelSpectrogram.
type MelOptions struct {
	FrameSize int64
	HopSize   int64
	FFTSize   int64 // 0 = pangkat dua berikutnya >= FrameSize
	NumMels   int64
	Fmin      float64
	Fmax      float64 // 0 = Nyquist
	Window    string  // "hann" (default), "none", atau "" (= hann)
}

// Validate memeriksa opsi mel.
func (o MelOptions) Validate(sampleRate int64) error {
	if sampleRate <= 0 {
		return fmt.Errorf("%w: sample rate must be positive, got %d", errs.ErrInvalidArgument, sampleRate)
	}
	if o.FrameSize <= 0 || o.HopSize <= 0 {
		return fmt.Errorf("%w: frame/hop sizes must be positive (%d/%d)", errs.ErrInvalidArgument, o.FrameSize, o.HopSize)
	}
	if o.NumMels <= 0 {
		return fmt.Errorf("%w: num mels must be positive, got %d", errs.ErrInvalidArgument, o.NumMels)
	}
	if o.FFTSize != 0 && !isPow2(o.FFTSize) {
		return fmt.Errorf("%w: FFT size %d must be a power of two", errs.ErrInvalidArgument, o.FFTSize)
	}
	if o.FFTSize > 0 && o.FrameSize > o.FFTSize {
		return fmt.Errorf("%w: frame size %d exceeds FFT size %d", errs.ErrInvalidArgument, o.FrameSize, o.FFTSize)
	}
	switch o.Window {
	case "", "hann", "none":
	default:
		return fmt.Errorf("%w: unknown window %q (want hann or none)", errs.ErrInvalidArgument, o.Window)
	}
	nyquist := float64(sampleRate) / 2
	fmax := o.Fmax
	if fmax == 0 {
		fmax = nyquist
	}
	if o.Fmin < 0 || o.Fmin >= fmax || fmax > nyquist {
		return fmt.Errorf("%w: invalid mel range [%v,%v] for sample rate %d", errs.ErrInvalidArgument, o.Fmin, fmax, sampleRate)
	}
	return nil
}

// MelSpectrogram menjalankan pipeline lengkap waveform -> framing ->
// jendela -> FFT magnitudo -> daya mel. Masukan waveform rank-1
// [samples] atau rank-2 [batch, samples]; keluaran daya mel
// [batch, frames, numMels] dalam dtype yang sama dengan masukan.
func MelSpectrogram(wave *tensor.Tensor, sampleRate int64, opts MelOptions) (*tensor.Tensor, error) {
	if err := opts.Validate(sampleRate); err != nil {
		return nil, err
	}
	elementType, err := waveDType(wave)
	if err != nil {
		return nil, err
	}
	framed, err := FrameWaveform(wave, opts.FrameSize, opts.HopSize, true)
	if err != nil {
		return nil, err
	}
	defer framed.Close()
	if opts.Window != "none" {
		window, werr := HannWindow(opts.FrameSize, true)
		if werr != nil {
			return nil, werr
		}
		windowed, werr := ApplyWindow(framed, window)
		if werr != nil {
			return nil, werr
		}
		framed.Close()
		framed = windowed
		defer framed.Close()
	}
	meta, err := framed.Metadata()
	if err != nil {
		return nil, err
	}
	dims := meta.Shape().Dims()
	batch, numFrames, frameSize := dims[0], dims[1], dims[2]
	fftSize := opts.FFTSize
	if fftSize == 0 {
		fftSize = nextPow2(frameSize)
	}
	if fftSize > (1<<48)/16 {
		return nil, fmt.Errorf("%w: FFT size %d exceeds allocation limit", errs.ErrShapeOverflow, fftSize)
	}
	values, err := readFlatFloats(framed)
	if err != nil {
		return nil, err
	}
	mags := magnitudeRows(values, batch, numFrames, frameSize, fftSize)
	filterTensor, err := MelFilterbank(sampleRate, fftSize, opts.NumMels, opts.Fmin, opts.Fmax)
	if err != nil {
		return nil, err
	}
	defer filterTensor.Close()
	filterValues, err := readFlatFloats(filterTensor)
	if err != nil {
		return nil, err
	}
	bins := fftSize/2 + 1
	total, ok := checkedMulInt64(batch, numFrames)
	if ok {
		total, ok = checkedMulInt64(total, opts.NumMels)
	}
	if !ok || total > (1<<48)/8 {
		return nil, fmt.Errorf("%w: mel spectrogram %dx%dx%d overflows allocation", errs.ErrShapeOverflow, batch, numFrames, opts.NumMels)
	}
	out := make([]float64, int(total))
	for b := int64(0); b < batch; b++ {
		for f := int64(0); f < numFrames; f++ {
			magBase := (b*numFrames + f) * bins
			outBase := (b*numFrames + f) * opts.NumMels
			for m := int64(0); m < opts.NumMels; m++ {
				sum := 0.0
				for k := int64(0); k < bins; k++ {
					power := mags[magBase+k] * mags[magBase+k]
					sum += filterValues[m*bins+k] * power
				}
				out[outBase+m] = sum
			}
		}
	}
	return writeWaveValues(elementType, []int64{batch, numFrames, opts.NumMels}, out)
}
