package quantization

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
)

// Scheme mengidentifikasi skema kuantisasi yang diterapkan pada satu tensor.
type Scheme uint8

const (
	// SchemeNone berarti tidak ada kuantisasi (presisi penuh).
	SchemeNone Scheme = iota
	// SchemePerTensor kuantisasi seluruh tensor dengan satu skala dan titik-nol.
	SchemePerTensor
	// SchemePerChannel kuantisasi setiap saluran (dimensi axis) dengan skala
	// dan titik-nol masing-masing.
	SchemePerChannel
	// SchemePerBlock kuantisasi setiap blok seukuran blockSize dengan skala dan
	// titik-nol masing-masing.
	SchemePerBlock
)

// String mengembalikan nama kanonik skema.
func (s Scheme) String() string {
	switch s {
	case SchemeNone:
		return "none"
	case SchemePerTensor:
		return "per_tensor"
	case SchemePerChannel:
		return "per_channel"
	case SchemePerBlock:
		return "per_block"
	default:
		return fmt.Sprintf("scheme(%d)", s)
	}
}

// Valid melaporkan apakah s adalah skema yang terdefinisi.
func (s Scheme) Valid() bool {
	switch s {
	case SchemeNone, SchemePerTensor, SchemePerChannel, SchemePerBlock:
		return true
	}
	return false
}

// Granularity adalah alias kontrak untuk granularitas affine quantization.
type Granularity = Scheme

const (
	GranularityNone       = SchemeNone
	GranularityPerTensor  = SchemePerTensor
	GranularityPerChannel = SchemePerChannel
	GranularityPerBlock   = SchemePerBlock
)

// Signedness menyatakan domain integer hasil kuantisasi affine.
type Signedness uint8

const (
	// SignednessSigned berarti domain integer bertanda (default).
	SignednessSigned Signedness = iota
	// SignednessUnsigned berarti domain integer tak bertanda.
	SignednessUnsigned
)

func (s Signedness) String() string {
	switch s {
	case SignednessSigned:
		return "signed"
	case SignednessUnsigned:
		return "unsigned"
	default:
		return fmt.Sprintf("signedness(%d)", s)
	}
}

func (s Signedness) Valid() bool {
	switch s {
	case SignednessSigned, SignednessUnsigned:
		return true
	}
	return false
}

// RoundingPolicy mengidentifikasi kebijakan pembulatan saat mengubah float
// ke representasi integer terkuantisasi.
type RoundingPolicy uint8

const (
	// RoundingNearest membulatkan ke nilai terdekat (default).
	RoundingNearest RoundingPolicy = iota
	// RoundingStochastic membulatkan secara stokastik berdasarkan fraksi.
	// Saat ini QuantizeInt8/QuantizeInt4 menolak kebijakan ini secara
	// eksplisit (ErrUnsupportedOperation) karena QuantParams tidak
	// membawa RNG; mendukungnya membutuhkan injeksi sumber acak yang
	// eksplisit pada API, bukan keadaan global tersembunyi.
	RoundingStochastic
	// RoundingFloor membulatkan ke bawah.
	RoundingFloor
	// RoundingCeil membulatkan ke atas.
	RoundingCeil
)

// String mengembalikan nama kanonik kebijakan pembulatan.
func (r RoundingPolicy) String() string {
	switch r {
	case RoundingNearest:
		return "nearest"
	case RoundingStochastic:
		return "stochastic"
	case RoundingFloor:
		return "floor"
	case RoundingCeil:
		return "ceil"
	default:
		return fmt.Sprintf("rounding(%d)", r)
	}
}

// Valid melaporkan apakah r adalah kebijakan yang terdefinisi.
func (r RoundingPolicy) Valid() bool {
	switch r {
	case RoundingNearest, RoundingStochastic, RoundingFloor, RoundingCeil:
		return true
	}
	return false
}

// ScaleZeroPoint adalah metadata kuantisasi untuk satu blok/saluran/tensor:
// skala (float) dan titik-nol (int) yang memetakan nilai float ke integer
// terkuantisasi melalui q = round(x / scale + zero_point).
type ScaleZeroPoint struct {
	// Skala positif yang mengubah rentang float ke rentang integer.
	Scale float64
	// Titik-nol dalam domain integer terkuantisasi.
	ZeroPoint int64
}

// Valid memastikan skala positif dan titik-nol dalam rentang yang wajar.
func (s ScaleZeroPoint) Valid() error {
	if !(s.Scale > 0) || math.IsInf(s.Scale, 1) {
		return fmt.Errorf("%w: scale must be positive and finite, got %g", errs.ErrInvalidArgument, s.Scale)
	}
	return nil
}

// QuantParams mengumpulkan parameter kuantisasi affine lengkap untuk satu tensor:
// skema/granularitas, metadata skala/titik-nol per grup, dimensi axis (untuk per_channel),
// ukuran blok (untuk per_block), signedness, dan kebijakan pembulatan.
type QuantParams struct {
	// Scheme adalah skema/granularitas kuantisasi yang digunakan.
	Scheme Scheme
	// Scales berisi skala per grup (saluran atau blok). Kosong berarti satu
	// skala untuk seluruh tensor (per_tensor) atau tidak ada (none).
	Scales []float64
	// ZeroPoints berisi titik-nol per grup, selaras dengan Scales.
	ZeroPoints []int64
	// Axis adalah dimensi yang dikuantisasi per saluran (hanya SchemePerChannel).
	Axis int64
	// BlockSize adalah ukuran blok (hanya SchemePerBlock).
	BlockSize int64
	// Signedness menyatakan domain integer bertanda/tak bertanda.
	Signedness Signedness
	// Rounding adalah kebijakan pembulatan. Nilai nol berarti nearest.
	Rounding RoundingPolicy
}

// Validate memastikan parameter kuantisasi konsisten dan valid.
func (p QuantParams) Validate() error {
	if !p.Scheme.Valid() {
		return fmt.Errorf("%w: invalid quantization scheme %q", errs.ErrInvalidArgument, p.Scheme)
	}
	if !p.Rounding.Valid() {
		return fmt.Errorf("%w: invalid rounding policy %q", errs.ErrInvalidArgument, p.Rounding)
	}
	if !p.Signedness.Valid() {
		return fmt.Errorf("%w: invalid signedness %q", errs.ErrInvalidArgument, p.Signedness)
	}
	switch p.Scheme {
	case SchemeNone:
		if len(p.Scales) != 0 || len(p.ZeroPoints) != 0 {
			return fmt.Errorf("%w: scheme none must not have scales or zero points", errs.ErrInvalidArgument)
		}
	case SchemePerTensor:
		if len(p.Scales) != 1 || len(p.ZeroPoints) != 1 {
			return fmt.Errorf("%w: per_tensor requires exactly one scale and zero point, got %d scales and %d zero points",
				errs.ErrInvalidArgument, len(p.Scales), len(p.ZeroPoints))
		}
		szp := ScaleZeroPoint{Scale: p.Scales[0], ZeroPoint: p.ZeroPoints[0]}
		if err := szp.Valid(); err != nil {
			return err
		}
	case SchemePerChannel:
		if len(p.Scales) == 0 || len(p.Scales) != len(p.ZeroPoints) {
			return fmt.Errorf("%w: per_channel requires equal non-empty scales and zero points, got %d and %d",
				errs.ErrInvalidArgument, len(p.Scales), len(p.ZeroPoints))
		}
		if p.Axis < 0 {
			return fmt.Errorf("%w: per_channel axis must be non-negative, got %d", errs.ErrInvalidArgument, p.Axis)
		}
		for _, scale := range p.Scales {
			if !(scale > 0) || math.IsInf(scale, 1) {
				return fmt.Errorf("%w: per_channel scale must be positive, got %g", errs.ErrInvalidArgument, scale)
			}
		}
	case SchemePerBlock:
		if p.BlockSize <= 0 {
			return fmt.Errorf("%w: per_block block size must be positive, got %d", errs.ErrInvalidArgument, p.BlockSize)
		}
		if len(p.Scales) == 0 || len(p.Scales) != len(p.ZeroPoints) {
			return fmt.Errorf("%w: per_block requires equal non-empty scales and zero points, got %d and %d",
				errs.ErrInvalidArgument, len(p.Scales), len(p.ZeroPoints))
		}
		for _, scale := range p.Scales {
			if !(scale > 0) || math.IsInf(scale, 1) {
				return fmt.Errorf("%w: per_block scale must be positive, got %g", errs.ErrInvalidArgument, scale)
			}
		}
	}
	return nil
}

// GroupCount mengembalikan jumlah grup kuantisasi untuk tensor dengan jumlah
// elemen total numElements. Untuk per_tensor/nilai none, mengembalikan
// 1 (jika scheme bukan none) atau 0 (jika none).
func (p QuantParams) GroupCount(numElements int64) int64 {
	switch p.Scheme {
	case SchemeNone:
		return 0
	case SchemePerTensor:
		return 1
	case SchemePerChannel:
		return int64(len(p.Scales))
	case SchemePerBlock:
		if p.BlockSize <= 0 || numElements <= 0 {
			return 0
		}
		return blockedCeilBlocks(numElements, p.BlockSize)
	}
	return 0
}

// EffectiveGranularity mengembalikan granularitas affine (alias dari Scheme).
func (p QuantParams) EffectiveGranularity() Granularity { return p.Scheme }
