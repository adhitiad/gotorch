package registry_test

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/registry"
)

func TestContentAddressAndParse(t *testing.T) {
	e := validEntry()
	e.Revision = "rev1"
	addr, err := e.ContentAddress()
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(string(addr), registry.ContentAddressPrefix) {
		t.Fatalf("addr=%s", addr)
	}
	parsed, err := registry.ParseContentAddress(string(addr))
	if err != nil {
		t.Fatal(err)
	}
	if parsed != addr {
		t.Fatalf("parsed=%s addr=%s", parsed, addr)
	}
	if len(parsed.Digest()) != 64 {
		t.Fatalf("digest=%s", parsed.Digest())
	}
	if _, err := registry.ParseContentAddress("md5:abc"); err == nil {
		t.Fatal("expected error")
	}
}

func TestCASPutVerifyOpenHas(t *testing.T) {
	root := t.TempDir()
	cas, err := registry.NewCAS(root, registry.MaxCASBlobBytes)
	if err != nil {
		t.Fatal(err)
	}
	addr, n, err := cas.Put(bytes.NewReader([]byte("hello")))
	if err != nil {
		t.Fatal(err)
	}
	if n != 5 {
		t.Fatalf("n=%d", n)
	}
	ok, err := cas.Has(addr)
	if err != nil || !ok {
		t.Fatalf("has=%v err=%v", ok, err)
	}
	if err := cas.Verify(addr); err != nil {
		t.Fatal(err)
	}
	f, err := cas.Open(addr)
	if err != nil {
		t.Fatal(err)
	}
	buf := make([]byte, 5)
	_, _ = f.Read(buf)
	_ = f.Close()
	if string(buf) != "hello" {
		t.Fatalf("buf=%q", string(buf))
	}

	addr2, _, err := cas.Put(bytes.NewReader([]byte("hello")))
	if err != nil {
		t.Fatal(err)
	}
	if addr2 != addr {
		t.Fatalf("addr2=%s addr=%s", addr2, addr)
	}
}

func TestCASDetectsTamperAndLimit(t *testing.T) {
	root := t.TempDir()
	cas, err := registry.NewCAS(root, 4)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := cas.Put(bytes.NewReader([]byte("12345"))); err == nil {
		t.Fatal("expected size error")
	}
	addr, _, err := cas.Put(bytes.NewReader([]byte("ok")))
	if err != nil {
		t.Fatal(err)
	}
	d := strings.TrimPrefix(string(addr), registry.ContentAddressPrefix)
	p := filepath.Join(root, "sha256", d[:2], d)
	if err := os.WriteFile(p, []byte("bad"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := cas.Verify(addr); err == nil {
		t.Fatal("expected verify error")
	}
}

func TestCASRejectsInvalidAddress(t *testing.T) {
	root := t.TempDir()
	cas, err := registry.NewCAS(root, 1024)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := cas.Has(registry.ContentAddress("sha256:bad")); err == nil {
		t.Fatal("expected error")
	}
	if err := cas.Verify(registry.ContentAddress("sha256:bad")); err == nil {
		t.Fatal("expected error")
	}
	var nilCAS *registry.CAS
	if _, _, err := nilCAS.Put(strings.NewReader("x")); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("err=%v", err)
	}
}
