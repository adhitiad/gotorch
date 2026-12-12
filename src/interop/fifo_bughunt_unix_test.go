//go:build unix

package interop

import (
	"path/filepath"
	"syscall"
	"testing"
	"time"
)

// Regresi A5: loader jalur-langsung wajib menolak berkas non-reguler
// (FIFO) lewat prestat SEBELUM Open; membuka FIFO tanpa penulis akan
// menggantung selamanya. Test ini hanya berjalan di platform unix
// (CI Linux); di Windows pembuatan FIFO tidak tersedia.
func TestLoadersRejectFIFOWithoutHanging(t *testing.T) {
	fifoPath := filepath.Join(t.TempDir(), "model.fifo")
	if err := syscall.Mkfifo(fifoPath, 0o600); err != nil {
		t.Skipf("Mkfifo tidak tersedia: %v", err)
	}
	cases := map[string]func() error{
		"ReadSafetensorsNames": func() error {
			_, err := ReadSafetensorsNames(fifoPath, DefaultSafetensorsLimits())
			return err
		},
		"ParseGGUFFile": func() error {
			_, err := ParseGGUFFile(fifoPath, DefaultGGUFLimits())
			return err
		},
		"ImportONNX": func() error {
			_, err := ImportONNX(fifoPath, DefaultONNXLimits())
			return err
		},
		"ReadSafetensorsIndexFile": func() error {
			_, err := ReadSafetensorsIndexFile(fifoPath, DefaultSafetensorsIndexLimits())
			return err
		},
		"ReadNativeFile": func() error {
			_, err := ReadNativeFile(fifoPath, DefaultNativeLimits())
			return err
		},
	}
	for name, call := range cases {
		t.Run(name, func(t *testing.T) {
			done := make(chan error, 1)
			go func() { done <- call() }()
			select {
			case err := <-done:
				if err == nil {
					t.Fatal("FIFO path must be rejected, got nil error")
				}
			case <-time.After(2 * time.Second):
				t.Fatalf("%s hung on FIFO path (prestat missing before Open)", name)
			}
		})
	}
}
