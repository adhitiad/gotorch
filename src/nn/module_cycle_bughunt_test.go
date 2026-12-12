package nn

import (
	"testing"
	"time"
)

// wrapperFieldMod adalah modul kustom yang menyimpan *ModuleBase pada
// field bernama (bukan embed) dan mendelegasikan seluruh antarmuka.
type wrapperFieldMod struct {
	Base *ModuleBase
}

func (w *wrapperFieldMod) Name() string                 { return w.Base.Name() }
func (w *wrapperFieldMod) Parameters() []NamedParameter { return w.Base.Parameters() }
func (w *wrapperFieldMod) Buffers() []NamedBuffer {
	return w.Base.Buffers()
}
func (w *wrapperFieldMod) Train(enabled bool) { w.Base.Train(enabled) }
func (w *wrapperFieldMod) IsTraining() bool   { return w.Base.IsTraining() }
func (w *wrapperFieldMod) Close() error       { return w.Base.Close() }

// Regresi C4a: siklus yang terbentuk lewat modul kustom pemilik field
// *ModuleBase ter-ekspor harus ditolak saat registrasi.
func TestRegisterModuleRejectsCycleThroughExportedFieldWrapper(t *testing.T) {
	parent, err := NewModule("parent")
	if err != nil {
		t.Fatal(err)
	}
	childBase, err := NewModule("child")
	if err != nil {
		t.Fatal(err)
	}
	child := &wrapperFieldMod{Base: childBase}
	if err := parent.RegisterModule(child); err != nil {
		t.Fatalf("register wrapper child: %v", err)
	}
	// Membentuk siklus parent -> child -> parent harus ditolak.
	if err := childBase.RegisterModule(parent); err == nil {
		t.Fatal("cycle through exported-field wrapper was accepted, want rejection")
	}
}

// wrapperUnexportedMod menyimpan *ModuleBase pada field tak-terekspor;
// refleksi tidak dapat mengekstraknya, sehingga pencegahan siklus
// berada di penjaga kedalaman traversal.
type wrapperUnexportedMod struct {
	base *ModuleBase
}

func (w *wrapperUnexportedMod) Name() string                 { return w.base.Name() }
func (w *wrapperUnexportedMod) Parameters() []NamedParameter { return w.base.Parameters() }
func (w *wrapperUnexportedMod) Buffers() []NamedBuffer       { return w.base.Buffers() }
func (w *wrapperUnexportedMod) Train(enabled bool)           { w.base.Train(enabled) }
func (w *wrapperUnexportedMod) IsTraining() bool             { return w.base.IsTraining() }
func (w *wrapperUnexportedMod) Close() error                 { return w.base.Close() }

// Regresi C4b: siklus lewat modul kustom field tak-terekspor tidak
// boleh menyebabkan rekursi tak hingga fatal pada traversal;
// Parameters/Train harus berhenti (hasil terpotong) alih-alih stack
// overflow.
func TestCyclicCustomModuleTraversalTerminates(t *testing.T) {
	parent, err := NewModule("parent")
	if err != nil {
		t.Fatal(err)
	}
	childBase, err := NewModule("child")
	if err != nil {
		t.Fatal(err)
	}
	child := &wrapperUnexportedMod{base: childBase}
	if err := parent.RegisterModule(child); err != nil {
		t.Fatalf("register wrapper child: %v", err)
	}
	// Pembentukan siklus mungkin diterima (field tak-terekspor tidak
	// dapat diinspeksi); apa pun hasilnya, traversal wajib berhenti.
	_ = childBase.RegisterModule(parent)

	done := make(chan struct{})
	go func() {
		defer close(done)
		_ = parent.Parameters()
		_ = parent.Buffers()
		parent.Train(false)
	}()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("cyclic module traversal did not terminate within 5s")
	}
	_ = parent.Close()
}
