package autograd

import (
	"errors"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// ZeroGrad clears all gradients when called without arguments, or only the
// specified Variables. It cannot run concurrently with graph execution.
func (t *Tape) ZeroGrad(variables ...*Variable) error {
	if t == nil {
		return errs.ErrInvalidArgument
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if err := t.mutableLocked(); err != nil {
		return err
	}
	ids := make(map[int]struct{}, len(variables))
	if len(variables) == 0 {
		for id := range t.nodes {
			ids[id] = struct{}{}
		}
	} else {
		for _, variable := range variables {
			if err := t.validateVariableLocked(variable); err != nil {
				return err
			}
			ids[variable.id] = struct{}{}
		}
	}
	var closeErr error
	for id := range ids {
		if gradient := t.nodes[id].grad; gradient != nil {
			closeErr = errors.Join(closeErr, gradient.Close())
			t.nodes[id].grad = nil
		}
	}
	return closeErr
}

// NodeCount reports the number of recorded graph nodes.
func (t *Tape) NodeCount() int {
	if t == nil {
		return 0
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.closed {
		return 0
	}
	return len(t.nodes)
}

// Close releases every graph value and gradient. It is idempotent. A Tape
// cannot be closed while Backward or JVP is executing.
func (t *Tape) Close() error {
	if t == nil {
		return errs.ErrInvalidArgument
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.closed {
		return nil
	}
	if t.busy {
		return errs.ErrInvalidState
	}
	var closeErr error
	for _, node := range t.nodes {
		closeErr = errors.Join(closeErr, node.value.Close())
		if node.grad != nil {
			closeErr = errors.Join(closeErr, node.grad.Close())
		}
	}
	t.nodes = nil
	t.operations = nil
	t.closed = true
	return closeErr
}

func (t *Tape) mutableLocked() error {
	if t == nil || t.closed || t.busy {
		return errs.ErrInvalidState
	}
	return nil
}

func (t *Tape) validateVariableLocked(variable *Variable) error {
	if t == nil || t.closed || variable == nil || variable.tape != t {
		return errs.ErrInvalidArgument
	}
	if variable.generation != t.generation {
		return errs.ErrInvalidState
	}
	if variable.id < 0 || variable.id >= len(t.nodes) {
		return errs.ErrInvalidState
	}
	return nil
}

// Reset melepaskan seluruh node dan gradien tercatat tetapi mempertahankan
// operasi terdaftar, sehingga Tape dapat merekam graf baru tanpa registrasi
// ulang (mis. daur ulang Tape antar langkah inferensi). Variable yang direkam
// sebelum Reset menjadi basi dan pemakaiannya mengembalikan
// errs.ErrInvalidState; id node yang dipakai ulang tidak pernah membuat
// Variable basi diam-diam membaca node baru. Reset idempoten pada tape kosong,
// menolak tape tertutup, dan tidak boleh berjalan saat Backward/JVP aktif.
// Buffer node lama dilepas (termasuk retain mode borrowed) sebelum kembali.
func (t *Tape) Reset() error {
	if t == nil {
		return errs.ErrInvalidArgument
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.closed || t.busy {
		return errs.ErrInvalidState
	}
	var closeErr error
	for i, node := range t.nodes {
		if node.value != nil {
			closeErr = errors.Join(closeErr, node.value.Close())
		}
		if node.grad != nil {
			closeErr = errors.Join(closeErr, node.grad.Close())
		}
		t.nodes[i] = nil
	}
	t.nodes = t.nodes[:0]
	t.generation++
	return closeErr
}

// SetBorrowedOutputs mengaktifkan (atau mematikan) mode output pinjaman:
// Apply menyimpan retain handle output op alih-alih salinan dalam. Hanya benar
// untuk jalur inferensi tanpa backward di mana pemanggil tidak memutasi tensor
// output setelah Apply (pola yang sama dengan NewVariableBorrowed untuk leaf);
// mutasi lewat handle pemanggil akan terlihat oleh node. Tape tetap memegang
// handle independen, jadi menutup handle pemanggil tidak membatalkan nilai
// node. Mode ini mengabaikan allocator tape karena tidak ada alokasi snapshot.
// Menolak tape tertutup atau sibuk; mode bertahan melewati Reset.
func (t *Tape) SetBorrowedOutputs(borrowed bool) error {
	if t == nil {
		return errs.ErrInvalidArgument
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if err := t.mutableLocked(); err != nil {
		return err
	}
	t.borrowedOutputs = borrowed
	return nil
}

// BorrowedOutputs melaporkan apakah mode output pinjaman aktif.
func (t *Tape) BorrowedOutputs() bool {
	if t == nil {
		return false
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.borrowedOutputs && !t.closed
}

func isDifferentiable(elementType dtype.DType) bool {
	return elementType == dtype.Float32 || elementType == dtype.Float64
}
