package training

import (
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// Config mengatur parameter pelatihan model. Semua bidang memiliki nilai nol
// yang valid; validasi dilakukan oleh NewConfig.
type Config struct {
	// Epochs adalah jumlah iterasi pelatihan penuh atas dataset. Harus positif.
	Epochs int
	// LearningRate adalah tingkat pembelajaran awal untuk optimizer.
	// Harus positif. Optimizer individu dapat menimpa nilai ini.
	LearningRate float64
	// GradientClipNorm membatasi norma L2 gradien global. Nilai nol atau
	// negatif berarti tidak ada clipping.
	GradientClipNorm float64
	// Seed untuk determinisme dalam inisialisasi dan pengacakan data.
	Seed int64
	// EpochTimeout waktu tunggu maksimum untuk satu epok sebelum dianggap gagal.
	// Nil berarti tidak ada batas waktu.
	EpochTimeout time.Duration
}

// NewConfig membentuk Config dengan nilai default yang divalidasi.
func NewConfig(epochs int, learningRate float64) (*Config, error) {
	if epochs <= 0 {
		return nil, fmt.Errorf("%w: epochs must be positive, got %d", errs.ErrInvalidArgument, epochs)
	}
	if learningRate <= 0 {
		return nil, fmt.Errorf("%w: learning rate must be positive, got %g", errs.ErrInvalidArgument, learningRate)
	}
	return &Config{
		Epochs:       epochs,
		LearningRate: learningRate,
		Seed:         42,
	}, nil
}

// Metrics menampung metrik agregasi dari satu pelatihan atau satu epok.
type Metrics struct {
	// Loss adalah nilai loss akhir (rata-rata atau terpisah terkonfigurasi).
	Loss float64
	// Epoch adalah nomor epok yang diukur (dimulai dari 1).
	Epoch int
	// BatchCount adalah jumlah batch yang diproses.
	BatchCount int64
	// Duration adalah waktu total pelatihan atau satu epok.
	Duration time.Duration
}

// EpochResult adalah hasil dari satu epok pelatihan.
type EpochResult struct {
	// Epoch adalah nomor epok (dimulai dari 1).
	Epoch int
	// Loss adalah rata-rata loss seluruh batch dalam epok ini.
	Loss float64
	// BatchCount adalah jumlah batch yang diproses.
	BatchCount int64
	// Duration adalah waktu eksekusi epok ini.
	Duration time.Duration
	// Error adalah error non-fatal yang terjadi selama epok (jika ada).
	Error error
}

// Validate memastikan config valid untuk penggunaan training.
func (c *Config) Validate() error {
	if c == nil {
		return fmt.Errorf("%w: nil config", errs.ErrInvalidArgument)
	}
	if c.Epochs <= 0 {
		return fmt.Errorf("%w: epochs must be positive, got %d", errs.ErrInvalidArgument, c.Epochs)
	}
	if c.LearningRate <= 0 {
		return fmt.Errorf("%w: learning rate must be positive, got %g", errs.ErrInvalidArgument, c.LearningRate)
	}
	return nil
}
