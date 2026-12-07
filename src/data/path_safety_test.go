package data

import (
	"archive/tar"
	"archive/zip"
	"bytes"
	"compress/gzip"
	"os"
	"path/filepath"
	"testing"
)

func TestValidateRelativePathAndSafeJoin(t *testing.T) {
	valid := []string{"a", "a/b", "a/b/c.txt", "train/part-000.jsonl"}
	for _, v := range valid {
		if err := ValidateRelativePath(v); err != nil {
			t.Fatalf("valid %q: %v", v, err)
		}
	}
	invalid := []string{"", "../x", "a/../../x", "/abs", "\\x", "a\\b", "C:/x", "C:x", "c:/x", "C:", "//server/share", "a/b:c.txt", ".", ".."}
	for _, v := range invalid {
		if err := ValidateRelativePath(v); err == nil {
			t.Fatalf("expected invalid for %q", v)
		}
	}
	root := t.TempDir()
	got, err := SafeJoin(root, "a/b.txt")
	if err != nil {
		t.Fatalf("safe join: %v", err)
	}
	if filepath.Dir(got) != filepath.Join(root, "a") {
		t.Fatalf("joined path: %s", got)
	}
	if _, err := SafeJoin(root, "../escape"); err == nil {
		t.Fatal("expected escape rejection")
	}
}

func writeTarGz(t *testing.T, path string, entries []struct {
	name     string
	body     []byte
	mode     int64
	typeflag byte
	link     string
}) {
	t.Helper()
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	gw := gzip.NewWriter(f)
	tw := tar.NewWriter(gw)
	for _, e := range entries {
		h := &tar.Header{Name: e.name, Mode: e.mode, Size: int64(len(e.body)), Typeflag: e.typeflag, Linkname: e.link}
		if e.typeflag == tar.TypeDir {
			h.Size = 0
		}
		if err := tw.WriteHeader(h); err != nil {
			t.Fatal(err)
		}
		if len(e.body) > 0 && (e.typeflag == 0 || e.typeflag == tar.TypeReg) {
			if _, err := tw.Write(e.body); err != nil {
				t.Fatal(err)
			}
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestSafeExtractTarGzip(t *testing.T) {
	dir := t.TempDir()
	archive := filepath.Join(dir, "ok.tar.gz")
	writeTarGz(t, archive, []struct {
		name     string
		body     []byte
		mode     int64
		typeflag byte
		link     string
	}{
		{name: "data", typeflag: tar.TypeDir, mode: 0o755},
		{name: "data/a.txt", body: []byte("hello"), typeflag: tar.TypeReg, mode: 0o644},
	})
	dest := filepath.Join(dir, "out")
	if err := SafeExtractTarGzip(archive, dest, ExtractLimits{}); err != nil {
		t.Fatalf("extract: %v", err)
	}
	b, err := os.ReadFile(filepath.Join(dest, "data", "a.txt"))
	if err != nil {
		t.Fatal(err)
	}
	if string(b) != "hello" {
		t.Fatalf("content: %q", b)
	}

	bad := filepath.Join(dir, "bad.tar.gz")
	writeTarGz(t, bad, []struct {
		name     string
		body     []byte
		mode     int64
		typeflag byte
		link     string
	}{{name: "../evil.txt", body: []byte("x"), typeflag: tar.TypeReg, mode: 0o644}})
	if err := SafeExtractTarGzip(bad, filepath.Join(dir, "out2"), ExtractLimits{}); err == nil {
		t.Fatal("expected traversal rejection")
	}

	link := filepath.Join(dir, "link.tar.gz")
	writeTarGz(t, link, []struct {
		name     string
		body     []byte
		mode     int64
		typeflag byte
		link     string
	}{{name: "link", typeflag: tar.TypeSymlink, link: "/etc/passwd", mode: 0o777}})
	if err := SafeExtractTarGzip(link, filepath.Join(dir, "out3"), ExtractLimits{}); err == nil {
		t.Fatal("expected symlink rejection")
	}

	big := filepath.Join(dir, "big.tar.gz")
	writeTarGz(t, big, []struct {
		name     string
		body     []byte
		mode     int64
		typeflag byte
		link     string
	}{{name: "big.txt", body: bytes.Repeat([]byte("a"), 32), typeflag: tar.TypeReg, mode: 0o644}})
	if err := SafeExtractTarGzip(big, filepath.Join(dir, "out4"), ExtractLimits{MaxEntryBytes: 8, MaxTotalBytes: 8, MaxFiles: 10}); err == nil {
		t.Fatal("expected size rejection")
	}
}

func TestSafeExtractZip(t *testing.T) {
	dir := t.TempDir()
	archive := filepath.Join(dir, "ok.zip")
	f, err := os.Create(archive)
	if err != nil {
		t.Fatal(err)
	}
	zw := zip.NewWriter(f)
	w, err := zw.Create("data/a.txt")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write([]byte("hello")); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	dest := filepath.Join(dir, "out")
	if err := SafeExtractZip(archive, dest, ExtractLimits{}); err != nil {
		t.Fatalf("extract zip: %v", err)
	}
	b, err := os.ReadFile(filepath.Join(dest, "data", "a.txt"))
	if err != nil {
		t.Fatal(err)
	}
	if string(b) != "hello" {
		t.Fatalf("content: %q", b)
	}

	badZip := filepath.Join(dir, "bad.zip")
	f, err = os.Create(badZip)
	if err != nil {
		t.Fatal(err)
	}
	zw = zip.NewWriter(f)
	w, err = zw.Create("../evil.txt")
	if err != nil {
		t.Fatal(err)
	}
	_, _ = w.Write([]byte("x"))
	_ = zw.Close()
	_ = f.Close()
	if err := SafeExtractZip(badZip, filepath.Join(dir, "out2"), ExtractLimits{}); err == nil {
		t.Fatal("expected traversal rejection")
	}
}
