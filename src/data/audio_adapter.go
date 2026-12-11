package data

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
)

// Batas decode audio default. Byte dibatasi saat read; frame dibatasi
// setelah header terbaca, sehingga file raksasa ditolak sebelum konversi.
const (
	DefaultMaxAudioBytes  int64 = 64 << 20
	DefaultMaxAudioFrames int64 = 1 << 24
)

// AudioDecodeOptions membatasi decode WAV. Nol berarti default; negatif
// tidak valid.
type AudioDecodeOptions struct {
	MaxBytes  int64
	MaxFrames int64
}

// Validate memeriksa opsi decode audio.
func (o AudioDecodeOptions) Validate() error {
	if o.MaxBytes < 0 || o.MaxFrames < 0 {
		return fmt.Errorf("%w: negative audio decode limit in %+v", errs.ErrInvalidArgument, o)
	}
	return nil
}

// AudioData adalah sinyal terdekode: sampel float terinterleave per frame
// dalam rentang nominal [-1, 1] untuk format integer PCM.
type AudioData struct {
	SampleRate int
	Channels   int
	Samples    []float32
}

// Frames mengembalikan jumlah frame per kanal.
func (a AudioData) Frames() int64 {
	if a.Channels <= 0 {
		return 0
	}
	return int64(len(a.Samples) / a.Channels)
}

func (a AudioData) validate() error {
	if a.SampleRate <= 0 {
		return fmt.Errorf("%w: audio sample rate %d invalid", errs.ErrInvalidArgument, a.SampleRate)
	}
	if a.Channels <= 0 {
		return fmt.Errorf("%w: audio channels %d invalid", errs.ErrInvalidArgument, a.Channels)
	}
	if len(a.Samples)%a.Channels != 0 {
		return fmt.Errorf("%w: interleaved samples %d not divisible by channels %d", errs.ErrInvalidArgument, len(a.Samples), a.Channels)
	}
	return nil
}

// DecodeWAV membaca WAV PCM (format 1: 8/16/24/32-bit integer; format 3:
// 32-bit float) dari r dengan batas byte dan frame. Chunk fmt/data dicari
// di antara chunk lain; padding chunk ganjil dihormati. Format lain
// mengembalikan ErrUnsupportedOperation, struktur rusak
// ErrInvalidArgument. Konversi: int16/32768, uint8 (v-128)/128, int24
// /8388608, int32 /2^31, float32 apa adanya yang dijepit ke [-1,1].
func DecodeWAV(r io.Reader, opts AudioDecodeOptions) (AudioData, error) {
	if err := opts.Validate(); err != nil {
		return AudioData{}, err
	}
	if isNil(r) {
		return AudioData{}, fmt.Errorf("%w: nil audio reader", errs.ErrInvalidArgument)
	}
	maxBytes := opts.MaxBytes
	if maxBytes == 0 {
		maxBytes = DefaultMaxAudioBytes
	}
	maxFrames := opts.MaxFrames
	if maxFrames == 0 {
		maxFrames = DefaultMaxAudioFrames
	}
	data, err := io.ReadAll(io.LimitReader(r, maxBytes+1))
	if err != nil {
		return AudioData{}, fmt.Errorf("read wav: %w", err)
	}
	if int64(len(data)) > maxBytes {
		return AudioData{}, fmt.Errorf("%w: wav exceeds %d bytes", errs.ErrInvalidArgument, maxBytes)
	}
	if len(data) < 12 || string(data[0:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		return AudioData{}, fmt.Errorf("%w: not a RIFF/WAVE stream", errs.ErrInvalidArgument)
	}
	var (
		audioFormat   int
		channels      int
		sampleRate    int
		bitsPerSample int
		rawData       []byte
		haveFmt       bool
		haveData      bool
	)
	for offset := 12; offset+8 <= len(data); {
		chunkID := string(data[offset : offset+4])
		chunkSize := int(binary.LittleEndian.Uint32(data[offset+4 : offset+8]))
		bodyStart := offset + 8
		if chunkSize < 0 || bodyStart+chunkSize > len(data) {
			return AudioData{}, fmt.Errorf("%w: truncated wav chunk %q", errs.ErrInvalidArgument, chunkID)
		}
		body := data[bodyStart : bodyStart+chunkSize]
		switch chunkID {
		case "fmt ":
			if len(body) < 16 {
				return AudioData{}, fmt.Errorf("%w: wav fmt chunk too small", errs.ErrInvalidArgument)
			}
			audioFormat = int(binary.LittleEndian.Uint16(body[0:2]))
			channels = int(binary.LittleEndian.Uint16(body[2:4]))
			sampleRate = int(binary.LittleEndian.Uint32(body[4:8]))
			bitsPerSample = int(binary.LittleEndian.Uint16(body[14:16]))
			haveFmt = true
		case "data":
			rawData = body
			haveData = true
		}
		offset = bodyStart + chunkSize + (chunkSize & 1)
	}
	if !haveFmt {
		return AudioData{}, fmt.Errorf("%w: wav missing fmt chunk", errs.ErrInvalidArgument)
	}
	if !haveData {
		return AudioData{}, fmt.Errorf("%w: wav missing data chunk", errs.ErrInvalidArgument)
	}
	supported := (audioFormat == 1 && (bitsPerSample == 8 || bitsPerSample == 16 || bitsPerSample == 24 || bitsPerSample == 32)) ||
		(audioFormat == 3 && bitsPerSample == 32)
	if !supported {
		return AudioData{}, fmt.Errorf("%w: unsupported wav format %d with %d bits per sample", errs.ErrUnsupportedOperation, audioFormat, bitsPerSample)
	}
	if channels <= 0 {
		return AudioData{}, fmt.Errorf("%w: wav channels %d invalid", errs.ErrInvalidArgument, channels)
	}
	if channels > 8 {
		return AudioData{}, fmt.Errorf("%w: wav channels %d exceeds supported maximum 8", errs.ErrUnsupportedOperation, channels)
	}
	if sampleRate <= 0 {
		return AudioData{}, fmt.Errorf("%w: wav sample rate %d invalid", errs.ErrInvalidArgument, sampleRate)
	}
	bytesPerSample := bitsPerSample / 8
	frameSize := channels * bytesPerSample
	if frameSize <= 0 || len(rawData)%frameSize != 0 {
		return AudioData{}, fmt.Errorf("%w: wav data size %d is not a whole number of frames", errs.ErrInvalidArgument, len(rawData))
	}
	frames := int64(len(rawData) / frameSize)
	if frames > maxFrames {
		return AudioData{}, fmt.Errorf("%w: wav frames %d exceeds limit %d", errs.ErrInvalidArgument, frames, maxFrames)
	}
	samples := make([]float32, 0, len(rawData)/bytesPerSample)
	switch {
	case audioFormat == 3: // float32
		for offset := 0; offset+4 <= len(rawData); offset += 4 {
			value := math.Float32frombits(binary.LittleEndian.Uint32(rawData[offset : offset+4]))
			samples = append(samples, clampUnit(value))
		}
	case bitsPerSample == 8:
		for _, b := range rawData {
			samples = append(samples, float32(int(b)-128)/128.0)
		}
	case bitsPerSample == 16:
		for offset := 0; offset+2 <= len(rawData); offset += 2 {
			value := int16(binary.LittleEndian.Uint16(rawData[offset : offset+2]))
			samples = append(samples, float32(value)/32768.0)
		}
	case bitsPerSample == 24:
		for offset := 0; offset+3 <= len(rawData); offset += 3 {
			value := int32(rawData[offset]) | int32(rawData[offset+1])<<8 | int32(rawData[offset+2])<<16
			if value&0x800000 != 0 {
				value |= -16777216 // sign-extend 24-bit
			}
			samples = append(samples, float32(value)/8388608.0)
		}
	default: // 32-bit integer PCM
		for offset := 0; offset+4 <= len(rawData); offset += 4 {
			value := int32(binary.LittleEndian.Uint32(rawData[offset : offset+4]))
			samples = append(samples, float32(value)/2147483648.0)
		}
	}
	return AudioData{SampleRate: sampleRate, Channels: channels, Samples: samples}, nil
}

func clampUnit(value float32) float32 {
	if value > 1 {
		return 1
	}
	if value < -1 {
		return -1
	}
	return value
}

// ResampleAudio mengubah laju sampel dengan interpolasi linear deterministik
// per kanal. Target sama dengan sumber menghasilkan salinan.
func ResampleAudio(data AudioData, targetRate int) (AudioData, error) {
	if err := data.validate(); err != nil {
		return AudioData{}, err
	}
	if targetRate <= 0 {
		return AudioData{}, fmt.Errorf("%w: target sample rate %d invalid", errs.ErrInvalidArgument, targetRate)
	}
	if targetRate == data.SampleRate {
		return AudioData{SampleRate: data.SampleRate, Channels: data.Channels, Samples: append([]float32(nil), data.Samples...)}, nil
	}
	framesIn := data.Frames()
	if framesIn < 0 || framesIn > math.MaxInt64/int64(targetRate) {
		return AudioData{}, fmt.Errorf("%w: resampled frame count overflows int64", errs.ErrInvalidArgument)
	}
	outFrames := (framesIn*int64(targetRate) + int64(data.SampleRate)/2) / int64(data.SampleRate)
	if outFrames < 0 || outFrames > int64(math.MaxInt)/int64(data.Channels) {
		return AudioData{}, fmt.Errorf("%w: resampled sample count overflows int", errs.ErrInvalidArgument)
	}
	out := make([]float32, int(outFrames)*data.Channels)
	for outIndex := int64(0); outIndex < outFrames; outIndex++ {
		pos := float64(outIndex) * float64(data.SampleRate) / float64(targetRate)
		base := int64(pos)
		frac := float32(pos - float64(base))
		next := base + 1
		if next > framesIn-1 {
			next = framesIn - 1
		}
		if base > framesIn-1 {
			base = framesIn - 1
			frac = 0
		}
		for ch := 0; ch < data.Channels; ch++ {
			a := data.Samples[base*int64(data.Channels)+int64(ch)]
			b := a
			if framesIn > 0 {
				b = data.Samples[next*int64(data.Channels)+int64(ch)]
			}
			out[outIndex*int64(data.Channels)+int64(ch)] = a*(1-frac) + b*frac
		}
	}
	return AudioData{SampleRate: targetRate, Channels: data.Channels, Samples: out}, nil
}

// AudioSegment adalah satu potongan sinyal dengan posisi absolutnya.
type AudioSegment struct {
	StartFrame int64
	SampleRate int
	Channels   int
	Samples    []float32 // terinterleave per frame
}

// Frames mengembalikan jumlah frame dalam segmen ini.
func (s AudioSegment) Frames() int64 {
	if s.Channels <= 0 {
		return 0
	}
	return int64(len(s.Samples) / s.Channels)
}

// SegmentAudio memotong sinyal menjadi segmen-segmen sepanjang
// segmentFrames dengan hop hopFrames (nol berarti hop = segmentFrames).
// Segmen parsial terakhir dibuang kecuali padFinal menol-nolkan diam.
func SegmentAudio(data AudioData, segmentFrames, hopFrames int, padFinal bool) ([]AudioSegment, error) {
	if err := data.validate(); err != nil {
		return nil, err
	}
	if segmentFrames <= 0 {
		return nil, fmt.Errorf("%w: segment frames must be positive, got %d", errs.ErrInvalidArgument, segmentFrames)
	}
	if hopFrames < 0 {
		return nil, fmt.Errorf("%w: hop frames must not be negative, got %d", errs.ErrInvalidArgument, hopFrames)
	}
	if hopFrames == 0 {
		hopFrames = segmentFrames
	}
	frames := data.Frames()
	segments := make([]AudioSegment, 0)
	for start := int64(0); start < frames; start += int64(hopFrames) {
		end := start + int64(segmentFrames)
		if end > frames {
			if !padFinal {
				break
			}
			if int64(segmentFrames) > int64(math.MaxInt)/int64(data.Channels) {
				return nil, fmt.Errorf("%w: audio segment sample count overflows int", errs.ErrInvalidArgument)
			}
			seg := make([]float32, segmentFrames*data.Channels)
			copy(seg, data.Samples[start*int64(data.Channels):])
			segments = append(segments, AudioSegment{StartFrame: start, SampleRate: data.SampleRate, Channels: data.Channels, Samples: seg})
			break
		}
		samples := append([]float32(nil), data.Samples[start*int64(data.Channels):end*int64(data.Channels)]...)
		segments = append(segments, AudioSegment{StartFrame: start, SampleRate: data.SampleRate, Channels: data.Channels, Samples: samples})
	}
	return segments, nil
}

// AudioSegmentSample mengubah segmen menjadi Sample dengan metadata
// waktu absolut (start_time_seconds, duration_seconds) untuk pairing.
func AudioSegmentSample(seg AudioSegment) (Sample, error) {
	if seg.SampleRate <= 0 {
		return Sample{}, fmt.Errorf("%w: segment sample rate %d invalid", errs.ErrInvalidArgument, seg.SampleRate)
	}
	if seg.Channels <= 0 {
		return Sample{}, fmt.Errorf("%w: segment channels %d invalid", errs.ErrInvalidArgument, seg.Channels)
	}
	frames := seg.Frames()
	return NewSample(map[string]any{
		"samples":            append([]float32(nil), seg.Samples...),
		"sample_rate":        int64(seg.SampleRate),
		"channels":           int64(seg.Channels),
		"frames":             frames,
		"start_frame":        seg.StartFrame,
		"start_time_seconds": float64(seg.StartFrame) / float64(seg.SampleRate),
		"duration_seconds":   float64(frames) / float64(seg.SampleRate),
	})
}

// AudioFeatures mengubah segmen menjadi Sample fitur deterministik:
// sampel mono hasil mixdown rata-rata per frame tidak disertakan; yang
// disertakan adalah sampel asli plus rms, peak, dan zero_crossing_rate
// (dihitung atas mixdown mono per frame).
func AudioFeatures(seg AudioSegment) (Sample, error) {
	base, err := AudioSegmentSample(seg)
	if err != nil {
		return Sample{}, err
	}
	fields := make(map[string]any, len(base.Names())+3)
	for _, name := range base.Names() {
		value, _ := base.Value(name)
		fields[name] = value
	}
	var sumSquares float64
	var peak float32
	for _, value := range seg.Samples {
		sumSquares += float64(value) * float64(value)
		magnitude := value
		if magnitude < 0 {
			magnitude = -magnitude
		}
		if magnitude > peak {
			peak = magnitude
		}
	}
	var rms float64
	if len(seg.Samples) > 0 {
		rms = math.Sqrt(sumSquares / float64(len(seg.Samples)))
	}
	fields["rms"] = rms
	fields["peak"] = float64(peak)
	fields["zero_crossing_rate"] = monoZeroCrossingRate(seg)
	return NewSample(fields)
}

func monoZeroCrossingRate(seg AudioSegment) float64 {
	frames := seg.Frames()
	if frames <= 1 || seg.Channels <= 0 {
		return 0
	}
	previous := monoFrame(seg, 0)
	crossings := 0
	for frame := int64(1); frame < frames; frame++ {
		current := monoFrame(seg, frame)
		if (previous < 0 && current >= 0) || (previous >= 0 && current < 0) {
			crossings++
		}
		previous = current
	}
	return float64(crossings) / float64(frames-1)
}

func monoFrame(seg AudioSegment, frame int64) float32 {
	var sum float32
	base := frame * int64(seg.Channels)
	for ch := 0; ch < seg.Channels; ch++ {
		sum += seg.Samples[base+int64(ch)]
	}
	return sum / float32(seg.Channels)
}

// AudioToSample mengubah AudioData utuh menjadi Sample (sampel
// terinterleave apa adanya plus metadata rate/kanal/frame).
func AudioToSample(data AudioData) (Sample, error) {
	if err := data.validate(); err != nil {
		return Sample{}, err
	}
	return NewSample(map[string]any{
		"samples":     append([]float32(nil), data.Samples...),
		"sample_rate": int64(data.SampleRate),
		"channels":    int64(data.Channels),
		"frames":      data.Frames(),
	})
}
