package registry

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLocalProviderPublishLookupResolveList(t *testing.T) {
	root := t.TempDir()
	p, err := NewLocalProvider(root, DefaultLimits())
	if err != nil {
		t.Fatalf("NewLocalProvider: %v", err)
	}
	entry := Entry{Name: "demo-model", Version: "1.0.0", Directory: "models/demo", Description: "demo", Revision: "rev1", Aliases: []string{"stable"}}
	if err := p.Publish(context.Background(), entry); err != nil {
		t.Fatalf("Publish: %v", err)
	}
	got, ok, err := p.Lookup(context.Background(), "demo-model")
	if err != nil || !ok || got.Name != "demo-model" {
		t.Fatalf("Lookup: got=%+v ok=%v err=%v", got, ok, err)
	}
	got, ok, err = p.Resolve(context.Background(), "stable")
	if err != nil || !ok || got.Name != "demo-model" {
		t.Fatalf("Resolve alias: got=%+v ok=%v err=%v", got, ok, err)
	}
	got, ok, err = p.Resolve(context.Background(), "demo-model@rev1")
	if err != nil || !ok || got.Name != "demo-model" {
		t.Fatalf("Resolve rev: got=%+v ok=%v err=%v", got, ok, err)
	}
	list, err := p.List(context.Background())
	if err != nil || len(list) != 1 {
		t.Fatalf("List: len=%d err=%v", len(list), err)
	}
	// reload from disk
	p2, err := NewLocalProvider(root, DefaultLimits())
	if err != nil {
		t.Fatalf("reload: %v", err)
	}
	got, ok, err = p2.Lookup(context.Background(), "demo-model")
	if err != nil || !ok {
		t.Fatalf("reload lookup: ok=%v err=%v", ok, err)
	}
}

func TestLocalProviderImportAndRetrieveArtifact(t *testing.T) {
	root := t.TempDir()
	p, err := NewLocalProvider(root, DefaultLimits())
	if err != nil {
		t.Fatalf("NewLocalProvider: %v", err)
	}
	if err := os.MkdirAll(filepath.Join(root, "models"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "models", "blob.bin"), []byte("hello"), 0o644); err != nil {
		t.Fatal(err)
	}
	addr, n, err := p.ImportLocalFile(context.Background(), "models/blob.bin")
	if err != nil {
		t.Fatalf("ImportLocalFile: %v", err)
	}
	if n != 5 || !strings.HasPrefix(string(addr), "sha256:") {
		t.Fatalf("unexpected addr=%s n=%d", addr, n)
	}
	rc, err := p.Store().Open(context.Background(), addr)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer rc.Close()
	buf := make([]byte, 5)
	if _, err := rc.Read(buf); err != nil {
		t.Fatalf("Read: %v", err)
	}
	if string(buf) != "hello" {
		t.Fatalf("content=%q", buf)
	}
	if err := p.Store().Verify(context.Background(), addr); err != nil {
		t.Fatalf("Verify: %v", err)
	}
}

func TestLocalProviderRejectsUnsafePathAndBadContext(t *testing.T) {
	root := t.TempDir()
	p, err := NewLocalProvider(root, DefaultLimits())
	if err != nil {
		t.Fatalf("NewLocalProvider: %v", err)
	}
	if _, _, err := p.ImportLocalFile(context.Background(), "../escape.bin"); err == nil {
		t.Fatal("expected unsafe path error")
	}
	if _, _, err := p.ImportLocalFile(context.Background(), "/abs.bin"); err == nil {
		t.Fatal("expected absolute path error")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, _, err := p.Lookup(ctx, "x"); err == nil {
		t.Fatal("expected canceled context error")
	}
	if err := p.Publish(ctx, Entry{Name: "demo-model", Version: "1.0.0", Directory: "m", Description: "d"}); err == nil {
		t.Fatal("expected canceled context error")
	}
}

func TestLocalProviderRejectsInvalidEntry(t *testing.T) {
	root := t.TempDir()
	p, err := NewLocalProvider(root, DefaultLimits())
	if err != nil {
		t.Fatalf("NewLocalProvider: %v", err)
	}
	if err := p.Publish(context.Background(), Entry{}); err == nil {
		t.Fatal("expected validation error")
	}
}
