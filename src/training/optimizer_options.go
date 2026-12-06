package training

import (
	"context"

	"github.com/adhitiad/gotorch/src/nn"
)

// nnContextKey adalah kunci nilai context.Context yang membawa *nn.Context
// milik trainer untuk grup akumulasi saat ini.
type nnContextKey struct{}

// NNContextFromContext mengembalikan *nn.Context yang disiapkan trainer
// untuk langkah saat ini, atau nil bila konteks tidak membawanya. Langkah
// pelatihan yang membangun graf autograd pada tape yang sama harus memakai
// context ini (bukan membuat nn.Context sendiri) agar gradiennya terbaca
// oleh clipping dan optimizer milik trainer.
func NNContextFromContext(ctx context.Context) *nn.Context {
	if ctx == nil {
		return nil
	}
	value, _ := ctx.Value(nnContextKey{}).(*nn.Context)
	return value
}

// OptimizerTrainerOption menyesuaikan OptimizerTrainer pada konstruksi.
type OptimizerTrainerOption func(*OptimizerTrainer)

// WithGradientClipValue memasang clipping nilai per elemen pada clipper
// trainer (digabung dengan clipping norma dari parameter clipNorm).
// Nilai nol atau negatif menonaktifkan clipping nilai.
func WithGradientClipValue(maxValue float64) OptimizerTrainerOption {
	return func(t *OptimizerTrainer) {
		t.clipper = NewGradientClipperWithConfig(GradientClipConfig{
			MaxNorm:  t.clipper.maxNorm,
			MaxValue: maxValue,
		})
	}
}

// WithGradientAccumulationSteps mengatur jumlah micro-batch per langkah
// optimizer. Gradien setiap micro-batch diskalakan 1/jumlahMicro pada grup
// berjalan (grup parsial di akhir epok memakai jumlah aktualnya), sehingga
// langkah optimizer menerapkan gradien rata-rata grup secara eksak.
func WithGradientAccumulationSteps(steps int) OptimizerTrainerOption {
	return func(t *OptimizerTrainer) { t.accumSteps = steps }
}

// WithLossScaler memasang dynamic loss scaling: gradien di-unscale dan
// diperiksa finite sebelum optimizer melangkah; langkah dengan gradien
// tak hingga/NaN dilewati dan skala dikecilkan. Scaler nil diabaikan.
func WithLossScaler(scaler *LossScaler) OptimizerTrainerOption {
	return func(t *OptimizerTrainer) {
		if scaler != nil {
			t.scaler = scaler
		}
	}
}

// LossScaler mengembalikan loss scaler yang terpasang, atau nil.
func (t *OptimizerTrainer) LossScaler() *LossScaler {
	if t == nil {
		return nil
	}
	return t.scaler
}
