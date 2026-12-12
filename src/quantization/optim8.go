// Package quantization menyediakan skema kuantisasi, metadata skala/titik-nol,
// dan kebijakan pembulatan untuk representasi bobot dan aktivasi dalam presisi
// rendah. Semua konversi bersifat eksplisit: tidak ada konversi tipe diam-diam.
package quantization

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
)

// Optim8StateFormat mengidentifikasi representasi state optimizer 8-bit.
type Optim8StateFormat uint8

const (
	// Optim8StateNone berarti state optimizer disimpan dalam presisi penuh (float32).
	Optim8StateNone Optim8StateFormat = iota
	// Optim8StateAbsmax menggunakan skala absmax per tensor untuk state 8-bit.
	Optim8StateAbsmax
	// Optim8StateBlockwise menggunakan skala absmax per block untuk state 8-bit.
	Optim8StateBlockwise
)

// String mengembalikan nama kanonik format state.
func (f Optim8StateFormat) String() string {
	switch f {
	case Optim8StateNone:
		return "none"
	case Optim8StateAbsmax:
		return "absmax"
	case Optim8StateBlockwise:
		return "blockwise"
	default:
		return fmt.Sprintf("optim8(%d)", f)
	}
}

// Valid melaporkan apakah f adalah format yang terdefinisi.
func (f Optim8StateFormat) Valid() bool {
	switch f {
	case Optim8StateNone, Optim8StateAbsmax, Optim8StateBlockwise:
		return true
	}
	return false
}

// Optim8State menyimpan representasi 8-bit dari satu state optimizer (misal
// momentum atau second moment dari Adam). Nilai asli direkonstruksi melalui
// q * (absmax / 127).
type Optim8State struct {
	// Format adalah skema kuantisasi state.
	Format Optim8StateFormat
	// Absmax adalah skala global untuk format absmax.
	Absmax float32
	// BlockAbsmaxes adalah skala per block untuk format blockwise.
	BlockAbsmaxes []float32
	// BlockSize adalah ukuran block untuk format blockwise.
	BlockSize int64
	// Values menyimpan nilai state terkuantisasi (int8).
	Values []int8
}

// NumBlocks mengembalikan jumlah block untuk format blockwise.
func (s *Optim8State) NumBlocks(numel int64) int64 {
	if s.Format != Optim8StateBlockwise || s.BlockSize <= 0 {
		return 0
	}
	return blockedCeilBlocks(numel, s.BlockSize)
}

// Validate memastikan state valid.
func (s *Optim8State) Validate(numel int64) error {
	if s == nil {
		return errs.ErrInvalidArgument
	}
	if !s.Format.Valid() {
		return fmt.Errorf("%w: invalid optim8 state format %q", errs.ErrInvalidArgument, s.Format)
	}
	if int64(len(s.Values)) != numel {
		return fmt.Errorf("%w: values length %d != numel %d", errs.ErrInvalidArgument, len(s.Values), numel)
	}
	switch s.Format {
	case Optim8StateAbsmax:
		if !(s.Absmax > 0) || math.IsInf(float64(s.Absmax), 1) {
			return fmt.Errorf("%w: absmax must be positive and finite, got %g", errs.ErrInvalidArgument, s.Absmax)
		}
	case Optim8StateBlockwise:
		if s.BlockSize <= 0 {
			return fmt.Errorf("%w: block size must be positive, got %d", errs.ErrInvalidArgument, s.BlockSize)
		}
		expectedBlocks := blockedCeilBlocks(numel, s.BlockSize)
		if int64(len(s.BlockAbsmaxes)) != expectedBlocks {
			return fmt.Errorf("%w: block absmaxes length %d != expected blocks %d", errs.ErrInvalidArgument, len(s.BlockAbsmaxes), expectedBlocks)
		}
		for _, a := range s.BlockAbsmaxes {
			if !(a > 0) || math.IsInf(float64(a), 1) {
				return fmt.Errorf("%w: block absmax must be positive and finite, got %g", errs.ErrInvalidArgument, a)
			}
		}
	}
	return nil
}

// Dequantize mengembalikan state ke representasi float32.
func (s *Optim8State) Dequantize(numel int64) ([]float32, error) {
	if s == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := s.Validate(numel); err != nil {
		return nil, err
	}
	values := make([]float32, numel)
	switch s.Format {
	case Optim8StateNone:
		// Values disimpan sebagai int8 tapi merepresentasikan float32 mentah
		// (tidak disarankan untuk state sebenarnya). Kembalikan sebagai-is.
		for i := range s.Values {
			values[i] = float32(s.Values[i])
		}
	case Optim8StateAbsmax:
		// Skala dalam float64: absmax subnormal dibagi 127 underflow
		// ke 0 pada float32 dan menelan seluruh state (regresi B10).
		scale := float64(s.Absmax) / 127.0
		for i := range s.Values {
			values[i] = float32(float64(s.Values[i]) * scale)
		}
	case Optim8StateBlockwise:
		for b := int64(0); b < s.NumBlocks(numel); b++ {
			start := b * s.BlockSize
			end := start + s.BlockSize
			if end > numel {
				end = numel
			}
			scale := float64(s.BlockAbsmaxes[b]) / 127.0
			for i := start; i < end; i++ {
				values[i] = float32(float64(s.Values[i]) * scale)
			}
		}
	}
	return values, nil
}

// QuantizeState mengonversi state float32 ke representasi Optim8State.
func QuantizeState(values []float32, format Optim8StateFormat, blockSize int64) (*Optim8State, error) {
	if values == nil {
		return nil, errs.ErrInvalidArgument
	}
	if !format.Valid() {
		return nil, fmt.Errorf("%w: invalid optim8 state format %q", errs.ErrInvalidArgument, format)
	}
	numel := int64(len(values))
	state := &Optim8State{Format: format, Values: make([]int8, numel)}

	switch format {
	case Optim8StateNone:
		for i, v := range values {
			state.Values[i] = int8(v)
		}
	case Optim8StateAbsmax:
		absmax := float32(0)
		for _, v := range values {
			if a := math_abs32(v); a > absmax {
				absmax = a
			}
		}
		if absmax == 0 {
			absmax = 1
		}
		state.Absmax = absmax
		scale := float64(absmax) / 127.0
		for i, v := range values {
			q := saturateRoundToInt64(float64(v) / scale)
			if q < Int8Min {
				q = Int8Min
			}
			if q > Int8Max {
				q = Int8Max
			}
			state.Values[i] = int8(q)
		}
	case Optim8StateBlockwise:
		if blockSize <= 0 {
			return nil, fmt.Errorf("%w: block size must be positive for blockwise format, got %d", errs.ErrInvalidArgument, blockSize)
		}
		state.BlockSize = blockSize
		numBlocks := blockedCeilBlocks(numel, blockSize)
		state.BlockAbsmaxes = make([]float32, numBlocks)
		for b := int64(0); b < numBlocks; b++ {
			start := b * blockSize
			end := start + blockSize
			if end > numel {
				end = numel
			}
			absmax := float32(0)
			for i := start; i < end; i++ {
				if a := math_abs32(values[i]); a > absmax {
					absmax = a
				}
			}
			if absmax == 0 {
				absmax = 1
			}
			state.BlockAbsmaxes[b] = absmax
			scale := float64(absmax) / 127.0
			for i := start; i < end; i++ {
				q := saturateRoundToInt64(float64(values[i]) / scale)
				if q < Int8Min {
					q = Int8Min
				}
				if q > Int8Max {
					q = Int8Max
				}
				state.Values[i] = int8(q)
			}
		}
	}
	return state, nil
}

// Optim8UpdateRule mengidentifikasi aturan pembaruan optimizer 8-bit.
type Optim8UpdateRule uint8

const (
	// Optim8UpdateSGD adalah pembaruan SGD sederhana: w -= lr * g.
	Optim8UpdateSGD Optim8UpdateRule = iota
	// Optim8UpdateAdam8bit adalah pembaruan Adam dengan state 8-bit (momentum
	// dan second moment).
	Optim8UpdateAdam8bit
)

// String mengembalikan nama kanonik aturan pembaruan.
func (r Optim8UpdateRule) String() string {
	switch r {
	case Optim8UpdateSGD:
		return "sgd"
	case Optim8UpdateAdam8bit:
		return "adam8bit"
	default:
		return fmt.Sprintf("optim8update(%d)", r)
	}
}

// Valid melaporkan apakah r adalah aturan yang terdefinisi.
func (r Optim8UpdateRule) Valid() bool {
	switch r {
	case Optim8UpdateSGD, Optim8UpdateAdam8bit:
		return true
	}
	return false
}

// Optim8Config mengonfigurasi optimizer 8-bit.
type Optim8Config struct {
	// UpdateRule adalah aturan pembaruan yang digunakan.
	UpdateRule Optim8UpdateRule
	// StateFormat adalah format kuantisasi untuk state optimizer.
	StateFormat Optim8StateFormat
	// BlockSize adalah ukuran block untuk state blockwise.
	BlockSize int64
	// LearningRate adalah tingkat pembelajaran.
	LearningRate float64
	// Beta1, Beta2 adalah parameter Adam (hanya untuk Adam8bit).
	Beta1 float64
	// Beta2 adalah parameter Adam (hanya untuk Adam8bit).
	Beta2 float64
	// Epsilon adalah stabilizer numerik Adam.
	Epsilon float64
}

// DefaultOptim8Config mengembalikan konfigurasi default: SGD, state float32
// (tanpa kuantisasi), lr=0.01.
func DefaultOptim8Config() Optim8Config {
	return Optim8Config{
		UpdateRule:   Optim8UpdateSGD,
		StateFormat:  Optim8StateNone,
		BlockSize:    256,
		LearningRate: 0.01,
		Beta1:        0.9,
		Beta2:        0.999,
		Epsilon:      1e-8,
	}
}

// Validate memastikan konfigurasi valid.
func (c Optim8Config) Validate() error {
	if !c.UpdateRule.Valid() {
		return fmt.Errorf("%w: invalid update rule %q", errs.ErrInvalidArgument, c.UpdateRule)
	}
	if !c.StateFormat.Valid() {
		return fmt.Errorf("%w: invalid state format %q", errs.ErrInvalidArgument, c.StateFormat)
	}
	if c.LearningRate <= 0 {
		return fmt.Errorf("%w: learning rate must be positive, got %g", errs.ErrInvalidArgument, c.LearningRate)
	}
	if c.StateFormat == Optim8StateBlockwise && c.BlockSize <= 0 {
		return fmt.Errorf("%w: block size must be positive for blockwise state", errs.ErrInvalidArgument)
	}
	if c.UpdateRule == Optim8UpdateAdam8bit {
		if c.Beta1 <= 0 || c.Beta1 >= 1 {
			return fmt.Errorf("%w: beta1 must be in (0,1), got %g", errs.ErrInvalidArgument, c.Beta1)
		}
		if c.Beta2 <= 0 || c.Beta2 >= 1 {
			return fmt.Errorf("%w: beta2 must be in (0,1), got %g", errs.ErrInvalidArgument, c.Beta2)
		}
		if c.Epsilon <= 0 {
			return fmt.Errorf("%w: epsilon must be positive, got %g", errs.ErrInvalidArgument, c.Epsilon)
		}
	}
	return nil
}
