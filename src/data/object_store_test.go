package data

import (
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

type fakeObjectStore struct {
	objects map[string]string
}

func (s *fakeObjectStore) Open(ctx context.Context, key string) (io.ReadCloser, error) {
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	content, ok := s.objects[key]
	if !ok {
		return nil, errors.New("object not found")
	}
	return io.NopCloser(strings.NewReader(content)), nil
}

func TestJSONLSourceFromObject(t *testing.T) {
	store := &fakeObjectStore{objects: map[string]string{
		"train/part-000.jsonl": "{\"id\":1}\n{\"id\":2}\n",
	}}
	source, err := NewJSONLSourceFromObject(context.Background(), store, "train/part-000.jsonl")
	if err != nil {
		t.Fatalf("NewJSONLSourceFromObject: %v", err)
	}
	defer source.Close()
	sample, err := source.Next(context.Background())
	if err != nil {
		t.Fatalf("Next dari object: %v", err)
	}
	if value, _ := sample.Value("id"); value != float64(1) {
		t.Fatalf("id = %v, want 1", value)
	}
	if _, err := NewJSONLSourceFromObject(context.Background(), store, "tidak-ada"); err == nil {
		t.Fatal("objek hilang harus error")
	}
	if _, err := NewJSONLSourceFromObject(context.Background(), nil, "x"); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("store nil = %v, want ErrInvalidArgument", err)
	}
}

func TestCSVSourceFromObject(t *testing.T) {
	store := &fakeObjectStore{objects: map[string]string{
		"data.csv": "id,name\n1,alpha\n",
	}}
	source, err := NewCSVSourceFromObject(context.Background(), store, "data.csv")
	if err != nil {
		t.Fatalf("NewCSVSourceFromObject: %v", err)
	}
	defer source.Close()
	sample, err := source.Next(context.Background())
	if err != nil {
		t.Fatalf("Next dari object: %v", err)
	}
	if value, _ := sample.Value("name"); value != "alpha" {
		t.Fatalf("name = %v, want alpha", value)
	}
}

func TestLocalObjectStore(t *testing.T) {
	root := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, "train"), 0o755); err != nil {
		t.Fatalf("MkdirAll: %v", err)
	}
	if err := os.WriteFile(filepath.Join(root, "train", "part.jsonl"), []byte("{\"id\":9}\n"), 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	store, err := NewLocalObjectStore(root)
	if err != nil {
		t.Fatalf("NewLocalObjectStore: %v", err)
	}

	source, err := NewJSONLSourceFromObject(context.Background(), store, "train/part.jsonl")
	if err != nil {
		t.Fatalf("NewJSONLSourceFromObject lokal: %v", err)
	}
	sample, err := source.Next(context.Background())
	if err != nil {
		t.Fatalf("Next lokal: %v", err)
	}
	if value, _ := sample.Value("id"); value != float64(9) {
		t.Fatalf("id lokal = %v, want 9", value)
	}
	if err := source.Close(); err != nil {
		t.Fatalf("Close lokal: %v", err)
	}

	badKeys := []string{"", "/abs/path", "../outside", "train/../../outside", "train\\part.jsonl", "C:/windows/win.ini", "."}
	for _, key := range badKeys {
		if _, err := store.Open(context.Background(), key); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("Open(%q) = %v, want ErrInvalidArgument", key, err)
		}
	}
	if _, err := store.Open(context.Background(), "train"); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Open direktori = %v, want ErrInvalidArgument", err)
	}
	if _, err := store.Open(context.Background(), "hilang.jsonl"); err == nil {
		t.Fatal("Open objek hilang harus error")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := store.Open(ctx, "train/part.jsonl"); !errors.Is(err, context.Canceled) {
		t.Fatalf("Open dengan ctx batal = %v, want context.Canceled", err)
	}
	if _, err := NewLocalObjectStore(filepath.Join(root, "train", "part.jsonl")); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("root bukan direktori = %v, want ErrInvalidArgument", err)
	}
}
