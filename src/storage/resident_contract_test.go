package storage

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

// TestResidentBytesPlatformContract mempin matriks platform R5 (T49.11):
// angka "measured" hanya dilaporkan bila platform benar-benar mengukurnya.
// Linux terukur (/proc/self/statm), Windows best-effort (boleh gagal, tetapi
// tidak boleh melaporkan angka non-positif tanpa error), platform lain harus
// mengembalikan error eksplisit - tidak pernah angka karangan.
func TestResidentBytesPlatformContract(t *testing.T) {
	value, err := ResidentBytes()
	switch runtime.GOOS {
	case "linux":
		if err != nil || value <= 0 {
			t.Fatalf("linux resident bytes = %d, %v; want positive measured value", value, err)
		}
	case "windows":
		if err != nil {
			t.Logf("windows resident bytes unavailable (best-effort, not presented as Linux-equivalent): %v", err)
			return
		}
		if value <= 0 {
			t.Fatalf("windows reported %d without error; must be positive or an explicit error", value)
		}
	default:
		if err == nil {
			t.Fatalf("%s reported resident bytes %d without an explicit unsupported error", runtime.GOOS, value)
		}
	}
}

// TestMappedStorageFallsBackToFileReader memastikan preferensi mmap tidak
// pernah gagal diam-diam: pada platform tanpa mmap, storage file ReadAt tetap
// dipakai dan isi berkas terbaca benar.
func TestMappedStorageFallsBackToFileReader(t *testing.T) {
	path := filepath.Join(t.TempDir(), "data.bin")
	want := []byte("residency-platform-matrix")
	if err := os.WriteFile(path, want, 0o600); err != nil {
		t.Fatal(err)
	}
	handle, err := OpenReadOnlyStorage(context.Background(), path, true)
	if err != nil {
		t.Fatalf("OpenReadOnlyStorage(preferMmap=true): %v", err)
	}
	defer func() {
		if err := handle.Release(); err != nil {
			t.Fatalf("Release: %v", err)
		}
	}()
	buf := make([]byte, len(want))
	n, err := handle.ReadAt(buf, 0)
	if err != nil || n != len(want) {
		t.Fatalf("ReadAt = %d, %v; want %d", n, err, len(want))
	}
	if string(buf) != string(want) {
		t.Fatalf("read %q, want %q", buf, want)
	}
}
