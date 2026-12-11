package nn

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// TestRegisterModuleRejectsSelfAndCycle mempin bug-hunt B3:
// mendaftarkan diri sendiri atau membentuk siklus antar modul
// harus ditolak tanpa deadlock (Name/Train di bawah lock modul
// yang sama) maupun rekursi tak berhingga.
func TestRegisterModuleRejectsSelfAndCycle(t *testing.T) {
	base, err := NewModule("base")
	if err != nil {
		t.Fatal(err)
	}
	defer base.Close()
	if err := base.RegisterModule(base); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("registrasi diri: %v, want ErrInvalidArgument", err)
	}

	a, err := NewModule("a")
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	b, err := NewModule("b")
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	if err := a.RegisterModule(b); err != nil {
		t.Fatalf("register b ke a: %v", err)
	}
	if err := b.RegisterModule(a); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("register siklus b->a: %v, want ErrInvalidArgument", err)
	}

	// Modul konkret yang meng-embed ModuleBase: registrasi diri
	// harus ditolak dengan cara yang sama.
	linear, err := NewLinear("lin", LinearConfig{
		In: 2, Out: 2, DType: dtype.Float32, Bias: false, RNG: NewRNG(1),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer linear.Close()
	if err := linear.RegisterModule(linear); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("registrasi diri linear: %v, want ErrInvalidArgument", err)
	}

	// Registrasi normal tetap bekerja dan mode train diteruskan.
	parent, err := NewModule("parent")
	if err != nil {
		t.Fatal(err)
	}
	defer parent.Close()
	parent.Train(false)
	child, err := NewModule("child")
	if err != nil {
		t.Fatal(err)
	}
	defer child.Close()
	if err := parent.RegisterModule(child); err != nil {
		t.Fatalf("register normal: %v", err)
	}
	if child.IsTraining() {
		t.Fatal("mode train induk tidak diteruskan ke anak baru")
	}
}
