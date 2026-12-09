package quota

import (
	"context"
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
)

// MemoryReservation adalah reservasi transaksional dua lapis:
// kuota tenant pada dimensi memory_bytes dan reservasi kategori di
// memory.Budget global (integrasi admission TASK_15). Release
// melepaskan keduanya; kegagalan lapis kedua menggulung lapis
// pertama sehingga tidak ada biaya tenant yang menggantung.
type MemoryReservation struct {
	quota *Reservation
	mem   *memory.Reservation
	once  sync.Once
}

// ReserveMemory membebankan bytes sebagai biaya DimensionMemoryBytes
// ke kuota tenant principal kontekstual, lalu mereservasi kategori
// yang sama di budget memori global. Bila budget global menolak,
// reservasi kuota digulung penuh.
func (m *Manager) ReserveMemory(ctx context.Context, budget *memory.Budget, category memory.MemoryCategory, bytes int64, opts ReserveOptions) (*MemoryReservation, error) {
	if budget == nil {
		return nil, fmt.Errorf("%w: memory budget is required", errs.ErrInvalidArgument)
	}
	if bytes <= 0 {
		return nil, fmt.Errorf("%w: memory reservation bytes must be positive", errs.ErrInvalidArgument)
	}
	quotaRes, err := m.Reserve(ctx, map[Dimension]int64{DimensionMemoryBytes: bytes}, opts)
	if err != nil {
		return nil, err
	}
	memRes, err := budget.Reserve(ctx, category, bytes)
	if err != nil {
		quotaRes.Release()
		return nil, err
	}
	return &MemoryReservation{quota: quotaRes, mem: memRes}, nil
}

// Release melepaskan reservasi memori global lalu biaya kuota
// tenant. Idempoten.
func (r *MemoryReservation) Release() {
	if r == nil {
		return
	}
	r.once.Do(func() {
		if r.mem != nil {
			_ = r.mem.Release()
		}
		if r.quota != nil {
			r.quota.Release()
		}
	})
}

// Bytes mengembalikan byte yang sedang diberikan lapis memori;
// nol setelah Release.
func (r *MemoryReservation) Bytes() int64 {
	if r == nil || r.mem == nil {
		return 0
	}
	return r.mem.Bytes()
}

// Done melaporkan kedua lapis sudah lepas atau kedaluwarsa.
func (r *MemoryReservation) Done() bool {
	if r == nil {
		return true
	}
	return r.quota.Done()
}
