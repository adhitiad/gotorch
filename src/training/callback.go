package training

import (
	"context"
	"time"
)

// Callback adalah kait yang dipanggil pada titik-titik kunci siklus pelatihan.
// Implementasi harus aman untuk panggilan bersamaan dan tidak boleh memegang
// kunci lama saat memanggil metode Trainer.
//
// Semantik eksekusi callback (berlaku untuk Trainer, TrainLoop, dan
// OptimizerTrainer):
//   - Sinkron pada goroutine yang menjalankan Train/Run. Callback yang
//     memblokir akan memblokir pelatihan; tidak ada timeout per-kait,
//     gunakan konteks untuk batas waktu.
//   - Callback boleh memanggil State()/Progress() pada trainer yang sama
//     (aman konkurensi). Callback tidak boleh memanggil Train/Run, Reset,
//     atau Close pada trainer yang sama dari dalam kait: panggilan tersebut
//     ditolak dengan errs.ErrInvalidState selama run aktif.
//   - Error dari OnTrainStart menghentikan run sebelum langkah pertama dan
//     OnTrainEnd tidak dipanggil. Error dari kait lain menghentikan run
//     pada titik itu dan dikembalikan ke pemanggil; jalur error langkah
//     memanggil OnBatchEnd/OnEpochEnd dengan error sebagai laporan sebelum
//     OnTrainEnd dipanggil.
type Callback interface {
	// OnTrainStart dipanggil sekali sebelum pelatihan dimulai.
	OnTrainStart(ctx context.Context, config *Config) error
	// OnTrainEnd dipanggil sekali setelah pelatihan selesai (atau gagal).
	OnTrainEnd(ctx context.Context, result *TrainResult) error
	// OnEpochStart dipanggil sebelum setiap epok dimulai.
	OnEpochStart(ctx context.Context, epoch int) error
	// OnEpochEnd dipanggil setelah setiap epok selesai, baik sukses maupun gagal.
	OnEpochEnd(ctx context.Context, result *EpochResult) error
	// OnBatchStart dipanggil sebelum setiap batch diproses.
	OnBatchStart(ctx context.Context, epoch int, batchIndex int64) error
	// OnBatchEnd dipanggil setelah setiap batch selesai, baik sukses maupun gagal.
	OnBatchEnd(ctx context.Context, epoch int, batchIndex int64, loss float64, err error) error
}

// TrainResult adalah hasil akhir dari seluruh siklus pelatihan.
type TrainResult struct {
	// EpochsCompleted adalah jumlah epok yang berhasil diselesaikan.
	EpochsCompleted int
	// FinalLoss adalah loss dari epok terakhir yang berhasil.
	FinalLoss float64
	// Duration adalah waktu total pelatihan.
	Duration time.Duration
	// EpochResults adalah hasil setiap epok yang diselesaikan.
	EpochResults []EpochResult
	// Error adalah error yang menyebabkan pelatihan berhenti (jika ada).
	Error error
}

// CallbackFunc mengadaptasi fungsi tunggal menjadi Callback. Fungsi yang
// disediakan dipanggil untuk semua kait; kembalikan nil untuk melewati.
type CallbackFunc func(ctx context.Context, hook string, args ...any) error

// OnTrainStart implements Callback.
func (f CallbackFunc) OnTrainStart(ctx context.Context, config *Config) error {
	if f == nil {
		return nil
	}
	return f(ctx, "OnTrainStart", config)
}

// OnTrainEnd implements Callback.
func (f CallbackFunc) OnTrainEnd(ctx context.Context, result *TrainResult) error {
	if f == nil {
		return nil
	}
	return f(ctx, "OnTrainEnd", result)
}

// OnEpochStart implements Callback.
func (f CallbackFunc) OnEpochStart(ctx context.Context, epoch int) error {
	if f == nil {
		return nil
	}
	return f(ctx, "OnEpochStart", epoch)
}

// OnEpochEnd implements Callback.
func (f CallbackFunc) OnEpochEnd(ctx context.Context, result *EpochResult) error {
	if f == nil {
		return nil
	}
	return f(ctx, "OnEpochEnd", result)
}

// OnBatchStart implements Callback.
func (f CallbackFunc) OnBatchStart(ctx context.Context, epoch int, batchIndex int64) error {
	if f == nil {
		return nil
	}
	return f(ctx, "OnBatchStart", epoch, batchIndex)
}

// OnBatchEnd implements Callback.
func (f CallbackFunc) OnBatchEnd(ctx context.Context, epoch int, batchIndex int64, loss float64, err error) error {
	if f == nil {
		return nil
	}
	return f(ctx, "OnBatchEnd", epoch, batchIndex, loss, err)
}

// MultiCallback menggabungkan beberapa Callback menjadi satu. Panggilan diteruskan
// ke semua callback dalam urutan penambahan. Error dari callback pertama yang
// gagal akan dihentikan dan dikembalikan.
type MultiCallback []Callback

// OnTrainStart implements Callback.
func (m MultiCallback) OnTrainStart(ctx context.Context, config *Config) error {
	for _, cb := range m {
		if err := cb.OnTrainStart(ctx, config); err != nil {
			return err
		}
	}
	return nil
}

// OnTrainEnd implements Callback.
func (m MultiCallback) OnTrainEnd(ctx context.Context, result *TrainResult) error {
	var firstErr error
	for _, cb := range m {
		if err := cb.OnTrainEnd(ctx, result); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

// OnEpochStart implements Callback.
func (m MultiCallback) OnEpochStart(ctx context.Context, epoch int) error {
	for _, cb := range m {
		if err := cb.OnEpochStart(ctx, epoch); err != nil {
			return err
		}
	}
	return nil
}

// OnEpochEnd implements Callback.
func (m MultiCallback) OnEpochEnd(ctx context.Context, result *EpochResult) error {
	var firstErr error
	for _, cb := range m {
		if err := cb.OnEpochEnd(ctx, result); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

// OnBatchStart implements Callback.
func (m MultiCallback) OnBatchStart(ctx context.Context, epoch int, batchIndex int64) error {
	for _, cb := range m {
		if err := cb.OnBatchStart(ctx, epoch, batchIndex); err != nil {
			return err
		}
	}
	return nil
}

// OnBatchEnd implements Callback.
func (m MultiCallback) OnBatchEnd(ctx context.Context, epoch int, batchIndex int64, loss float64, err error) error {
	var firstErr error
	for _, cb := range m {
		if err := cb.OnBatchEnd(ctx, epoch, batchIndex, loss, err); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}
