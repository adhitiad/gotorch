package workflow

import (
	"context"
	"testing"
)

// Regression sesi bug-hunt 2026-12-12 (C11): panic pada fn/handler tidak
// boleh meninggalkan entri inflight yang menggantung kunci selamanya.
func TestEffectRegistryDoPanicCleansInflight(t *testing.T) {
	r := NewEffectRegistry()
	func() {
		defer func() {
			if recover() == nil {
				t.Fatal("panic dari fn harus diteruskan")
			}
		}()
		_, _ = r.Do(context.Background(), "k1", func() error { panic("boom") })
	}()
	// Kunci yang sama harus dapat dieksekusi lagi sesudah panic.
	ran := false
	executed, err := r.Do(context.Background(), "k1", func() error { ran = true; return nil })
	if err != nil || !executed || !ran {
		t.Fatalf("Do retry executed=%v ran=%v err=%v, ingin eksekusi ulang bersih", executed, ran, err)
	}
}
