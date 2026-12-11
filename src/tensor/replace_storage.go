package tensor

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
)

// ReplaceStorage menukar backing storage tensor dengan storage baru yang
// bentuk logisnya sama persis (ukuran storage sekurang-kurangnya
// offset+RequiredBytes tensor, yaitu rentang strided penuh — bukan
// ukuran packed logis, yang lebih kecil untuk tensor non-contiguous).
// Storage baru di-retain oleh tensor ini;
// handle lama dilepas setelah penukaran berhasil; bila pelepasan handle
// lama gagal, penukaran tetap berlaku dan error pelepasan dikembalikan.
// Pointer tensor tetap sama,
// sehingga pemegang pointer lama (mis. parameter modul) melihat storage
// baru — nilai yang belum termaterialisasi pada storage lazy baru akan
// dimaterialisasi saat akses baca berikutnya.
//
// ReplaceStorage adalah operasi mutasi: tidak boleh dipanggil bersamaan
// dengan pembacaan tensor dari goroutine lain tanpa koordinasi pemanggil.
func (t *Tensor) ReplaceStorage(replacement storage.Storage) error {
	if t == nil || nilDependency(replacement) {
		return errs.ErrInvalidArgument
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.closed || nilDependency(t.storage) {
		return errs.ErrInvalidState
	}
	total, err := t.metadata.RequiredBytes()
	if err != nil {
		return err
	}
	const maxInt64 = int64(^uint64(0) >> 1)
	if total > maxInt64-t.offset {
		return fmt.Errorf("%w: tensor byte size overflow", errs.ErrShapeOverflow)
	}
	if replacement.Size() < t.offset+total {
		return fmt.Errorf("%w: replacement storage %d bytes, want at least %d", errs.ErrInvalidArgument, replacement.Size(), t.offset+total)
	}
	retained, err := replacement.Retain()
	if err != nil {
		return err
	}
	old := t.storage
	t.storage = retained
	if err := old.Release(); err != nil {
		// Penukaran tetap berlaku (tensor kini memakai storage baru);
		// kegagalan melepas handle lama dilaporkan, bukan ditelan, agar
		// kebocoran handle sumber daya tidak sunyi.
		return fmt.Errorf("tensor: release replaced storage: %w", err)
	}
	return nil
}
