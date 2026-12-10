package hub

import (
	"crypto/sha256"
	"encoding/hex"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// Limit MaxInt64 tidak boleh membungkus LimitReader menjadi negatif
// (membaca nol byte); hash file kecil harus tetap benar.
func TestBughuntHashFileMaxInt64Limit(t *testing.T) {
	path := filepath.Join(t.TempDir(), "artifact.bin")
	if err := os.WriteFile(path, []byte("hello"), 0o600); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256([]byte("hello"))
	want := hex.EncodeToString(sum[:])
	got, size, err := hashFile(path, math.MaxInt64)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != want || size != 5 {
		t.Fatalf("hashFile MaxInt64: digest=%s size=%d, want %s/5", got, size, want)
	}
}
