package data

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

// TestDiskCacheGetBoundedRead mempin bug-hunt C3: entry yang
// diganti di disk dengan file raksasa berdigeat valid tidak boleh
// dibaca utuh oleh Get; entry yang melebihi batas baca cache
// diperlakukan sebagai miss dan dihapus.
func TestDiskCacheGetBoundedRead(t *testing.T) {
	root := t.TempDir()
	opts := CacheOptions{MaxEntries: 4, MaxBytes: 1024}
	cache, err := NewDiskCache[string](root, opts, stringCodec())
	if err != nil {
		t.Fatal(err)
	}
	defer cache.Close()
	if err := cache.Put(context.Background(), "k", "v"); err != nil {
		t.Fatal(err)
	}

	// Ganti file entry dengan payload 2 MiB yang digest-nya valid.
	payload := make([]byte, 2<<20)
	for i := range payload {
		payload[i] = 'a'
	}
	entryPath := filepath.Join(root, diskCacheEntryName("k"))
	header := make([]byte, diskCacheHeaderSize)
	copy(header[:8], diskCacheMagic)
	binary.LittleEndian.PutUint64(header[16:24], uint64(len(payload)))
	digest := sha256.Sum256(payload)
	copy(header[24:diskCacheHeaderSize], digest[:])
	blob := append(append([]byte{}, header...), payload...)
	if err := os.WriteFile(entryPath, blob, 0o600); err != nil {
		t.Fatal(err)
	}

	value, found, err := cache.Get(context.Background(), "k")
	if err != nil {
		t.Fatalf("Get entry raksasa: %v", err)
	}
	if found {
		t.Fatalf("entry melebihi batas baca harus miss, got %d bytes", len(value))
	}
	if _, statErr := os.Stat(entryPath); !os.IsNotExist(statErr) {
		t.Fatalf("entry raksasa harus dihapus cache, stat=%v", statErr)
	}
}
