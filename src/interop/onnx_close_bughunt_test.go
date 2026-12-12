package interop

import (
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// Regresi A11: ONNXModel.Close menghapus map initializers tanpa
// sinkronisasi sementara Initializer/InitializerNames membaca map yang
// sama — fatal concurrent map access. Close konkuren dengan pembaca
// harus aman di bawah -race: pembaca menerima salinan atau error
// bersih, tidak pernah race/panic.
func TestONNXModelConcurrentCloseAndInitializerRead(t *testing.T) {
	model, err := NewONNXModel(8, 13, "close-race")
	if err != nil {
		t.Fatal(err)
	}
	weight, err := tensor.From([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer weight.Close()
	if err := model.SetInitializer("w", weight); err != nil {
		t.Fatal(err)
	}

	var wg sync.WaitGroup
	stop := make(chan struct{})
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				select {
				case <-stop:
					return
				default:
				}
				got, err := model.Initializer("w")
				if err == nil {
					_ = got.Close()
				}
				_ = model.InitializerNames()
				_, _ = model.ValueShape("w")
			}
		}()
	}
	closeErr := model.Close()
	close(stop)
	wg.Wait()
	if closeErr != nil {
		t.Fatalf("Close: %v", closeErr)
	}
	// Sesudah Close, pembacaan harus error bersih (bukan panic/race).
	if _, err := model.Initializer("w"); err == nil {
		t.Fatal("Initializer after Close must error cleanly")
	}
	if err := model.Close(); err != nil {
		t.Fatalf("second Close = %v, want nil", err)
	}
}
