package inference

import (
	"sync"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/nn"
)

// inferencePoolMaxCachedBytes membatasi buffer yang ditahan pool per langkah
// inferensi. Satu langkah decode hanya memakai ratusan KB; batas ini memberi
// ruang untuk variasi bentuk tanpa menahan memori berlebihan per Tape.
const inferencePoolMaxCachedBytes = int64(8) << 20

// inferenceStep adalah satu unit daur ulang inferensi: Tape (registrasi operasi
// sekali) plus memory.Pool sebagai allocator aktivasi langkah. Keduanya
// dikembalikan bersama ke pool setelah seluruh node dilepas, sehingga buffer
// tidak pernah dipakai ulang sebelum konsumen terakhir selesai.
type inferenceStep struct {
	tape *autograd.Tape
	pool *memory.Pool
}

// inferenceStepPool mendaur ulang inferenceStep antar langkah inferensi.
// Setiap step diambil eksklusif oleh satu pemanggil.
var inferenceStepPool sync.Pool

// acquireInferenceStep mengambil step inferensi siap pakai: operasi nn sudah
// terdaftar, mode output pinjaman aktif (Apply menyimpan retain output op,
// bukan salinan dalam), dan pool aktivasi siap dipakai sebagai allocator
// Tape/Context. Pemanggil wajib mengembalikannya lewat releaseInferenceStep
// setelah seluruh Variable dan tensor langkah tidak dipakai lagi.
func acquireInferenceStep() (*inferenceStep, error) {
	if pooled := inferenceStepPool.Get(); pooled != nil {
		step := pooled.(*inferenceStep)
		if err := step.tape.SetBorrowedOutputs(true); err != nil {
			_ = step.tape.Close()
			_ = step.pool.Close()
			return nil, err
		}
		return step, nil
	}
	tape := autograd.NewTape()
	if err := nn.RegisterOperations(tape); err != nil {
		_ = tape.Close()
		return nil, err
	}
	if err := tape.SetBorrowedOutputs(true); err != nil {
		_ = tape.Close()
		return nil, err
	}
	pool, err := memory.NewPool(memory.PoolConfig{MaxCachedBytes: inferencePoolMaxCachedBytes})
	if err != nil {
		_ = tape.Close()
		return nil, err
	}
	return &inferenceStep{tape: tape, pool: pool}, nil
}

// releaseInferenceStep melepas seluruh node langkah yang baru selesai
// (mengembalikan buffer ke pool) dan mendaur ulang step. Variable dari langkah
// itu menjadi basi: pemakaian berikutnya mengembalikan errs.ErrInvalidState.
// Step yang gagal di-Reset ditutup, bukan dipakai ulang.
func releaseInferenceStep(step *inferenceStep) {
	if step == nil {
		return
	}
	if err := step.tape.Reset(); err != nil {
		_ = step.tape.Close()
		_ = step.pool.Close()
		return
	}
	inferenceStepPool.Put(step)
}
