package storage

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io"
	"os"
	"path/filepath"
	"testing"
)

func TestBoundedReaderAt(t *testing.T) {
	data := []byte("0123456789")
	r := BoundedReaderAt{R: bytes.NewReader(data), Offset: 2, Length: 5}
	got := make([]byte, 5)
	n, err := r.ReadAt(got, 0)
	if err != nil || n != 5 || string(got) != "23456" {
		t.Fatalf("ReadAt n=%d err=%v got=%q", n, err, got)
	}
	buf := make([]byte, 4)
	n, err = r.ReadAt(buf, 3)
	if n != 2 || !errors.Is(err, io.EOF) || string(buf[:2]) != "56" {
		t.Fatalf("tail n=%d err=%v got=%q", n, err, buf[:n])
	}
	if _, err := (BoundedReaderAt{R: bytes.NewReader(data), Offset: 0, Length: 2}).ReadAt(make([]byte, 1), 3); !errors.Is(err, io.EOF) {
		t.Fatalf("expected EOF, got %v", err)
	}
	if _, err := (BoundedReaderAt{}).ReadAt(make([]byte, 1), 0); err == nil {
		t.Fatal("expected error for nil reader")
	}
}

func TestShardManifestValidate(t *testing.T) {
	dir := t.TempDir()
	content := []byte("hello shard")
	name := "model-00001-of-00002.gguf"
	if err := os.WriteFile(filepath.Join(dir, name), content, 0o600); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(content)
	m := ShardManifest{Shards: []Shard{{Name: name, Size: int64(len(content)), SHA256: hex.EncodeToString(sum[:])}}}
	paths, err := m.Validate(dir)
	if err != nil {
		t.Fatalf("Validate: %v", err)
	}
	if len(paths) != 1 || filepath.Base(paths[0]) != name {
		t.Fatalf("paths=%v", paths)
	}

	bad := []ShardManifest{
		{},
		{Shards: []Shard{{Name: "../x", Size: 1}}},
		{Shards: []Shard{{Name: name, Size: 1}}},
		{Shards: []Shard{{Name: name, Size: int64(len(content)), SHA256: "deadbeef"}}},
	}
	for i, m := range bad {
		if _, err := m.Validate(dir); err == nil {
			t.Fatalf("case %d expected error", i)
		}
	}
}

func TestShardManifestRejectsSymlinkEscape(t *testing.T) {
	base := t.TempDir()
	outside := t.TempDir()
	target := filepath.Join(outside, "secret.bin")
	if err := os.WriteFile(target, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(base, "link.bin")
	if err := os.Symlink(target, link); err != nil {
		t.Skipf("symlink tidak tersedia di environment ini: %v", err)
	}
	m := ShardManifest{Shards: []Shard{{Name: "link.bin", Size: 1}}}
	if _, err := m.Validate(base); err == nil {
		t.Fatal("symlink yang menunjuk keluar base dir harus ditolak")
	}
}
