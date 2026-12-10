// Package audio menyediakan decode WAV terbatas, praproses waveform,
// spektrogram/mel, dan encoder audio untuk GoTorch. Semua berkas media
// diperlakukan sebagai input tidak tepercaya dengan batas sumber daya
// eksplisit.
package audio

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// WavLimits membatasi decode WAV. Bidang nol berarti default.
type WavLimits struct {
	MaxBytes   int64
	MaxSamples int64
}

// DefaultWavLimits mengembalikan batas decode WAV bawaan.
func DefaultWavLimits() WavLimits {
	return WavLimits{MaxBytes: 64 << 20, MaxSamples: 1 << 26}
}

// Validate memeriksa batas yang diberikan eksplisit.
func (l WavLimits) Validate() error {
	if l.MaxBytes < 0 || l.MaxSamples < 0 {
		return fmt.Errorf("%w: WAV limits must not be negative", errs.ErrInvalidArgument)
	}
	return nil
}

func (l WavLimits) withDefaults() WavLimits {
	def := DefaultWavLimits()
	if l.MaxBytes <= 0 {
		l.MaxBytes = def.MaxBytes
	}
	if l.MaxSamples <= 0 {
		l.MaxSamples = def.MaxSamples
	}
	return l
}

// WavInfo mendeskripsikan waveform terdekode.
type WavInfo struct {
	SampleRate int64
	Channels   int64
	NumSamples int64
}

// DecodeWAV mendekode WAV PCM 8/16-bit mono atau stereo yang dibatasi
// limits. Stereo diturunkan ke mono dengan rata-rata saluran. Format
// lain (float, ADPCM, >2 kanal, 24/32-bit) ditolak eksplisit. Hasilnya
// tensor float32 [samples] dengan nilai ternormalisasi pada [-1,1)
// untuk PCM16 dan [0,1] untuk PCM8 (offset biner standar WAV).
func DecodeWAV(r io.Reader, limits WavLimits) (*tensor.Tensor, WavInfo, error) {
	if r == nil {
		return nil, WavInfo{}, fmt.Errorf("%w: nil WAV reader", errs.ErrInvalidArgument)
	}
	if err := limits.Validate(); err != nil {
		return nil, WavInfo{}, err
	}
	lim := limits.withDefaults()
	// +1 dihindari overflow pada MaxBytes=math.MaxInt64 (LimitReader
	// dengan batas negatif membaca nol byte).
	readLimit := lim.MaxBytes
	if readLimit < math.MaxInt64 {
		readLimit++
	}
	data, err := io.ReadAll(io.LimitReader(r, readLimit))
	if err != nil {
		return nil, WavInfo{}, err
	}
	if int64(len(data)) > lim.MaxBytes {
		return nil, WavInfo{}, fmt.Errorf("%w: WAV exceeds %d bytes", errs.ErrInvalidArgument, lim.MaxBytes)
	}
	return decodeWAVBytes(data, lim)
}

// DecodeWAVBytes adalah DecodeWAV untuk byte di memori.
func DecodeWAVBytes(data []byte, limits WavLimits) (*tensor.Tensor, WavInfo, error) {
	if err := limits.Validate(); err != nil {
		return nil, WavInfo{}, err
	}
	lim := limits.withDefaults()
	if int64(len(data)) > lim.MaxBytes {
		return nil, WavInfo{}, fmt.Errorf("%w: WAV exceeds %d bytes", errs.ErrInvalidArgument, lim.MaxBytes)
	}
	return decodeWAVBytes(data, lim)
}

func decodeWAVBytes(data []byte, lim WavLimits) (*tensor.Tensor, WavInfo, error) {
	if len(data) < 44 || string(data[0:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		return nil, WavInfo{}, fmt.Errorf("%w: not a RIFF/WAVE file", errs.ErrInvalidSerialization)
	}
	var (
		formatID, channels, sampleRate, bitsPerSample int64 = -1, 0, 0, 0
		dataChunk                                     []byte
		haveFmt, haveData                             bool
	)
	pos := 12
	for pos+8 <= len(data) {
		chunkID := string(data[pos : pos+4])
		chunkSize := int64(binary.LittleEndian.Uint32(data[pos+4 : pos+8]))
		if chunkSize < 0 {
			return nil, WavInfo{}, fmt.Errorf("%w: chunk %q has invalid size", errs.ErrInvalidSerialization, chunkID)
		}
		bodyStart := pos + 8
		bodyEnd := bodyStart + int(chunkSize)
		if bodyEnd > len(data) {
			return nil, WavInfo{}, fmt.Errorf("%w: chunk %q truncated", errs.ErrInvalidSerialization, chunkID)
		}
		body := data[bodyStart:bodyEnd]
		switch chunkID {
		case "fmt ":
			if len(body) < 16 {
				return nil, WavInfo{}, fmt.Errorf("%w: fmt chunk too small (%d bytes)", errs.ErrInvalidSerialization, len(body))
			}
			formatID = int64(binary.LittleEndian.Uint16(body[0:2]))
			channels = int64(binary.LittleEndian.Uint16(body[2:4]))
			sampleRate = int64(binary.LittleEndian.Uint32(body[4:8]))
			bitsPerSample = int64(binary.LittleEndian.Uint16(body[14:16]))
			haveFmt = true
		case "data":
			dataChunk = body
			haveData = true
		}
		pos = bodyEnd
		if chunkSize%2 == 1 {
			pos++ // padding byte untuk chunk ganjil
		}
		if chunkID == "data" {
			break
		}
	}
	if !haveFmt {
		return nil, WavInfo{}, fmt.Errorf("%w: WAV missing fmt chunk", errs.ErrInvalidSerialization)
	}
	if !haveData {
		return nil, WavInfo{}, fmt.Errorf("%w: WAV missing data chunk", errs.ErrInvalidSerialization)
	}
	if formatID != 1 {
		return nil, WavInfo{}, fmt.Errorf("%w: WAV format %d is not PCM", errs.ErrUnsupportedOperation, formatID)
	}
	if channels != 1 && channels != 2 {
		return nil, WavInfo{}, fmt.Errorf("%w: WAV channels %d (mono/stereo only)", errs.ErrUnsupportedOperation, channels)
	}
	if sampleRate <= 0 {
		return nil, WavInfo{}, fmt.Errorf("%w: WAV sample rate %d must be positive", errs.ErrInvalidArgument, sampleRate)
	}
	if bitsPerSample != 8 && bitsPerSample != 16 {
		return nil, WavInfo{}, fmt.Errorf("%w: WAV bits per sample %d (8/16 only)", errs.ErrUnsupportedOperation, bitsPerSample)
	}
	bytesPerSample := bitsPerSample / 8
	if int64(len(dataChunk))%(bytesPerSample*channels) != 0 {
		return nil, WavInfo{}, fmt.Errorf("%w: WAV data size %d not aligned to frame size", errs.ErrInvalidSerialization, len(dataChunk))
	}
	numSamples := int64(len(dataChunk)) / (bytesPerSample * channels)
	if numSamples > lim.MaxSamples {
		return nil, WavInfo{}, fmt.Errorf("%w: WAV samples %d exceed limit %d", errs.ErrInvalidArgument, numSamples, lim.MaxSamples)
	}
	values := make([]float32, numSamples)
	for i := int64(0); i < numSamples; i++ {
		sum := 0.0
		for ch := int64(0); ch < channels; ch++ {
			offset := int((i*channels + ch) * bytesPerSample)
			var sample float64
			if bitsPerSample == 16 {
				sample = float64(int16(binary.LittleEndian.Uint16(dataChunk[offset:offset+2]))) / 32768.0
			} else {
				sample = (float64(dataChunk[offset]) - 128.0) / 128.0
			}
			sum += sample
		}
		values[i] = float32(sum / float64(channels))
	}
	out, err := tensor.From(values, numSamples)
	if err != nil {
		return nil, WavInfo{}, err
	}
	return out, WavInfo{SampleRate: sampleRate, Channels: channels, NumSamples: numSamples}, nil
}
