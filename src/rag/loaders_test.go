package rag

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestSplitTextSpans(t *testing.T) {
	text := strings.Repeat("The quick brown fox jumps. ", 20)
	limits := DefaultIngestionLimits()
	limits.MaxChunkBytes = 64
	limits.ChunkOverlapBytes = 16
	chunks, err := SplitText(text, limits)
	if err != nil {
		t.Fatal(err)
	}
	if len(chunks) < 3 {
		t.Fatalf("chunks=%d want >=3", len(chunks))
	}
	for i, chunk := range chunks {
		if chunk.Text != text[chunk.StartByte:chunk.EndByte] {
			t.Fatalf("chunk %d teks tidak sama dengan span", i)
		}
		if int64(len(chunk.Text)) > 64 {
			t.Fatalf("chunk %d bytes=%d melebihi 64", i, len(chunk.Text))
		}
	}
}

func TestLoadDirectoryDeterministicAndLimits(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	mustWrite := func(rel, content string) {
		t.Helper()
		path := filepath.Join(root, rel)
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	mustWrite("a.txt", "hello alpha")
	mustWrite("sub/b.md", "# Title\n\nbeta")
	mustWrite("c.pdf", "ignored")

	docs, err := LoadDirectory(ctx, root, LoaderLimits{})
	if err != nil {
		t.Fatalf("LoadDirectory: %v", err)
	}
	if len(docs) != 2 || docs[0].Path != "a.txt" || docs[1].Path != "sub/b.md" {
		t.Fatalf("docs=%+v want [a.txt sub/b.md]", docs)
	}
	if docs[0].MediaType != MediaTextPlain || docs[1].MediaType != MediaMarkdown {
		t.Fatalf("media types=%v/%v", docs[0].MediaType, docs[1].MediaType)
	}

	small := DefaultLoaderLimits()
	small.MaxFileBytes = 4
	if _, err := LoadDirectory(ctx, root, small); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("file oversize err=%v want ErrResourceExhausted", err)
	}
}

func TestLoadDirectoryRejectsSymlinkEscape(t *testing.T) {
	root := t.TempDir()
	outside := t.TempDir()
	target := filepath.Join(outside, "secret.txt")
	if err := os.WriteFile(target, []byte("secret"), 0o600); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(root, "link.txt")
	if err := os.Symlink(target, link); err != nil {
		t.Skipf("symlink tidak tersedia di environment ini: %v", err)
	}
	if _, err := LoadDirectory(context.Background(), root, LoaderLimits{}); err == nil {
		t.Fatal("symlink di root loader harus ditolak")
	}
}

func TestLoadTextReaderValidation(t *testing.T) {
	ctx := context.Background()
	if _, err := LoadTextReader(ctx, bytes.NewReader([]byte{0xff, 0xfe}), 100); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("invalid utf8 err=%v want ErrInvalidSerialization", err)
	}
	if _, err := LoadTextReader(ctx, strings.NewReader("hello world"), 4); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("oversize err=%v want ErrResourceExhausted", err)
	}
}
