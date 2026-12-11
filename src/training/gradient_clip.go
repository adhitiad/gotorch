package training

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// GradientClipConfig mengonfigurasi GradientClipper. Nilai nol atau negatif
// pada masing-masing batas menonaktifkan batas tersebut.
type GradientClipConfig struct {
	// MaxNorm adalah norma L2 global maksimum gradien.
	MaxNorm float64
	// MaxValue adalah nilai absolut maksimum satu elemen gradien.
	MaxValue float64
}

// Validate memastikan kedua batas clipping berupa nilai finite. Nilai nol
// atau negatif menonaktifkan batas terkait dan tetap valid.
func (c GradientClipConfig) Validate() error {
	if math.IsNaN(c.MaxNorm) || math.IsInf(c.MaxNorm, 0) {
		return fmt.Errorf("%w: max norm %g is not finite", errs.ErrInvalidArgument, c.MaxNorm)
	}
	if math.IsNaN(c.MaxValue) || math.IsInf(c.MaxValue, 0) {
		return fmt.Errorf("%w: max value %g is not finite", errs.ErrInvalidArgument, c.MaxValue)
	}
	return nil
}

// GradientClipper membatasi gradien untuk mencegah meledaknya gradien.
// Urutan penerapannya tetap: pemeriksaan finite, lalu clipping norma
// global, lalu clipping nilai per elemen.
type GradientClipper struct {
	maxNorm  float64
	maxValue float64
}

// NewGradientClipper membentuk GradientClipper dengan norma maksimum.
// Nilai maxNorm nol atau negatif berarti tidak ada clipping.
func NewGradientClipper(maxNorm float64) *GradientClipper {
	return &GradientClipper{maxNorm: maxNorm}
}

// NewGradientClipperWithConfig membentuk GradientClipper dari konfigurasi.
func NewGradientClipperWithConfig(config GradientClipConfig) *GradientClipper {
	return &GradientClipper{maxNorm: config.MaxNorm, maxValue: config.MaxValue}
}

// Config mengembalikan konfigurasi clipper.
func (c *GradientClipper) Config() GradientClipConfig {
	if c == nil {
		return GradientClipConfig{}
	}
	return GradientClipConfig{MaxNorm: c.maxNorm, MaxValue: c.maxValue}
}

// Clip membaca gradien dari semua variabel, memvalidasinya, lalu menerapkan
// clipping norma dan nilai sesuai konfigurasi. Bila nilai tak hingga atau
// NaN ditemukan, Clip tidak menulis gradien apa pun dan mengembalikan error
// yang membungkus errs.ErrNonFiniteGradient. Mengembalikan norma global
// sebelum clipping (0 bila pemeriksaan finite gagal) dan faktor skala norma
// yang diterapkan (1 bila clipping norma tidak aktif atau tidak diperlukan).
func (c *GradientClipper) Clip(ctx *nn.Context, parameters []optim.Param) (globalNorm float64, scale float64, err error) {
	if c == nil {
		return 0, 1, nil
	}
	// Konfigurasi non-finite ditolak di sini: konstruktor tidak
	// mengembalikan error, dan perbandingan <=0 pada NaN akan
	// melewatkan deteksi lalu menonaktifkan clipping diam-diam.
	if err := c.Config().Validate(); err != nil {
		return 0, 0, err
	}
	if c.maxNorm <= 0 && c.maxValue <= 0 {
		return 0, 1, nil
	}
	if ctx == nil {
		return 0, 0, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}

	// Norma L2 berskala (gaya BLAS dnrm2) agar gradien finite sangat
	// besar tidak overflow menjadi +Inf pada kuadrat antara.
	scaleMax := 0.0
	ssq := 1.0
	var maxAbs float64
	scanErr := forEachGradient(ctx, parameters, func(values []float64) error {
		for _, v := range values {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return fmt.Errorf("%w: value %g", errs.ErrNonFiniteGradient, v)
			}
			if a := math.Abs(v); a > maxAbs {
				maxAbs = a
			}
			if ax := math.Abs(v); ax != 0 {
				if scaleMax < ax {
					ssq = 1 + ssq*(scaleMax/ax)*(scaleMax/ax)
					scaleMax = ax
				} else {
					ssq += (ax / scaleMax) * (ax / scaleMax)
				}
			}
		}
		return nil
	})
	if scanErr != nil {
		return 0, 0, scanErr
	}

	if scaleMax == 0 {
		globalNorm = 0
	} else {
		globalNorm = scaleMax * math.Sqrt(ssq)
	}
	scale = 1.0
	needNorm := c.maxNorm > 0 && globalNorm > c.maxNorm
	if needNorm {
		scale = c.maxNorm / globalNorm
	}
	needValue := c.maxValue > 0 && maxAbs*scale > c.maxValue
	if !needNorm && !needValue {
		return globalNorm, 1, nil
	}

	err = transformGradients(ctx, parameters, func(values []float64) {
		for i, v := range values {
			v *= scale
			if c.maxValue > 0 {
				if v > c.maxValue {
					v = c.maxValue
				} else if v < -c.maxValue {
					v = -c.maxValue
				}
			}
			values[i] = v
		}
	})
	if err != nil {
		return globalNorm, scale, err
	}
	return globalNorm, scale, nil
}

// forEachGradient membaca gradien setiap parameter yang memilikinya dan
// memanggil fn untuk nilai-nilainya. Fungsi ini tidak menulis gradien.
func forEachGradient(ctx *nn.Context, parameters []optim.Param, fn func(values []float64) error) error {
	for _, p := range parameters {
		variable, err := ctx.Variable(p.Parameter)
		if err != nil {
			return err
		}
		grad, err := variable.Grad()
		if err != nil {
			if err == errs.ErrNoGradient {
				continue
			}
			return err
		}
		values, err := readFloatValues(grad)
		grad.Close()
		if err != nil {
			return err
		}
		if err := fn(values); err != nil {
			return err
		}
	}
	return nil
}

// transformGradients membaca gradien setiap parameter, menerapkan fn pada
// salinan nilainya, lalu menulisnya kembali dengan dtype dan bentuk asli
// gradien. Parameter tanpa gradien dilewati.
//
// Transformasi bersifat dua fase: semua gradien dibaca dan dihitung
// lebih dulu tanpa mutasi; bila pembacaan/penghitungan gagal pada
// parameter mana pun, tidak ada gradien yang berubah. Fase penulisan
// memulihkan gradien asli (dari salinan nilai fase satu) bila SetGrad
// gagal di tengah, sehingga kegagalan tidak meninggalkan sebagian
// parameter setengah tertransformasi.
func transformGradients(ctx *nn.Context, parameters []optim.Param, fn func(values []float64)) error {
	type pendingGrad struct {
		variable *autograd.Variable
		original []float64
		dtype    dtype.DType
		dims     []int64
		scaled   *tensor.Tensor
	}
	pending := make([]pendingGrad, 0, len(parameters))
	closeUncommitted := func(from int) {
		for _, p := range pending[from:] {
			_ = p.scaled.Close()
		}
	}
	for _, p := range parameters {
		variable, err := ctx.Variable(p.Parameter)
		if err != nil {
			closeUncommitted(0)
			return err
		}
		grad, err := variable.Grad()
		if err != nil {
			if err == errs.ErrNoGradient {
				continue
			}
			closeUncommitted(0)
			return err
		}
		metadata, err := grad.Metadata()
		if err != nil {
			grad.Close()
			closeUncommitted(0)
			return err
		}
		values, err := readFloatValues(grad)
		grad.Close()
		if err != nil {
			closeUncommitted(0)
			return err
		}
		original := append([]float64(nil), values...)
		fn(values)
		scaled, err := tensorFromFloatValues(values, metadata.DType(), metadata.Shape().Dims())
		if err != nil {
			closeUncommitted(0)
			return err
		}
		pending = append(pending, pendingGrad{
			variable: variable, original: original,
			dtype: metadata.DType(), dims: append([]int64(nil), metadata.Shape().Dims()...),
			scaled: scaled,
		})
	}
	applied := 0
	for _, p := range pending {
		// SetGrad takes ownership of scaled; do not close it here.
		if err := p.variable.SetGrad(p.scaled); err != nil {
			p.scaled.Close()
			for _, done := range pending[:applied] {
				restored, rerr := tensorFromFloatValues(done.original, done.dtype, done.dims)
				if rerr != nil {
					continue
				}
				if serr := done.variable.SetGrad(restored); serr != nil {
					restored.Close()
				}
			}
			closeUncommitted(applied + 1)
			return err
		}
		applied++
	}
	return nil
}

// tensorFromFloatValues membentuk tensor dari nilai float64 datar dengan
// dtype dan bentuk tertentu. Hanya float32/float64 yang didukung.
func tensorFromFloatValues(values []float64, elementType dtype.DType, dims []int64) (*tensor.Tensor, error) {
	result, err := tensor.NewTensor(elementType, dims...)
	if err != nil {
		return nil, err
	}
	switch elementType {
	case dtype.Float32:
		converted := make([]float32, len(values))
		for i, value := range values {
			converted[i] = float32(value)
		}
		if err := tensor.Write(result, converted); err != nil {
			result.Close()
			return nil, err
		}
	case dtype.Float64:
		if err := tensor.Write(result, values); err != nil {
			result.Close()
			return nil, err
		}
	default:
		result.Close()
		return nil, errs.ErrUnsupportedDType
	}
	return result, nil
}

// ScaleGradients mengalikan seluruh gradien parameter dengan faktor.
// Pemakai gradient accumulation memakainya untuk menerapkan bobot yang
// eksak per micro-batch (misalnya tokens_i/totalTokens untuk weighting
// token, atau 1/jumlahMicro untuk weighting seragam). Faktor 1 adalah
// no-op cepat; faktor tak hingga/NaN ditolak. Parameter tanpa gradien
// dilewati.
func ScaleGradients(ctx *nn.Context, parameters []optim.Param, factor float64) error {
	if math.IsNaN(factor) || math.IsInf(factor, 0) {
		return fmt.Errorf("%w: gradient scale factor %g is invalid", errs.ErrInvalidArgument, factor)
	}
	if factor == 1 {
		return nil
	}
	if ctx == nil {
		return fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	return transformGradients(ctx, parameters, func(values []float64) {
		for i := range values {
			values[i] *= factor
		}
	})
}

// CheckFiniteGradients melaporkan apakah ada gradien tak hingga atau NaN
// di antara parameter. Parameter tanpa gradien dilewati.
func CheckFiniteGradients(ctx *nn.Context, parameters []optim.Param) (bool, error) {
	if ctx == nil {
		return false, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	found := false
	err := forEachGradient(ctx, parameters, func(values []float64) error {
		for _, v := range values {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				found = true
				return nil
			}
		}
		return nil
	})
	return found, err
}
