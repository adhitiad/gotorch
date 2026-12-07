package data

import (
	"context"
	"os"
	"path/filepath"
	"testing"
)

func TestLimitedSourceAndCount(t *testing.T) {
	ctx := context.Background()
	src := NewSliceSource([]Sample{mustManifestSample(t, map[string]any{"id": "a"}), mustManifestSample(t, map[string]any{"id": "b"})})
	limited, err := NewLimitedSource(src, 1)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := limited.Next(ctx); err != nil {
		t.Fatalf("first: %v", err)
	}
	if _, err := limited.Next(ctx); err == nil {
		t.Fatal("expected limit error")
	}
	_ = limited.Close()

	src2 := NewSliceSource([]Sample{mustManifestSample(t, map[string]any{"id": "a"}), mustManifestSample(t, map[string]any{"id": "b"})})
	n, err := CountSourceRecords(ctx, src2, 2)
	if err != nil || n != 2 {
		t.Fatalf("count=%d err=%v", n, err)
	}
	src3 := NewSliceSource([]Sample{mustManifestSample(t, map[string]any{"id": "a"}), mustManifestSample(t, map[string]any{"id": "b"})})
	if _, err := CountSourceRecords(ctx, src3, 1); err == nil {
		t.Fatal("expected count limit error")
	}
}

func mustManifestSample(t *testing.T, fields map[string]any) Sample {
	t.Helper()
	s, err := NewSample(fields)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func TestDatasetLimitsApply(t *testing.T) {
	l := DatasetLimits{MaxImagePixels: 100, MaxImageDimension: 10, MaxCompressedBytes: 256, MaxRecords: 5}
	img := l.ApplyToImageDecode(ImageDecodeOptions{MaxPixels: 1000, MaxWidth: 100, MaxHeight: 100, MaxBytes: 1000})
	if img.MaxPixels != 100 || img.MaxWidth != 10 || img.MaxHeight != 10 || img.MaxBytes != 256 {
		t.Fatalf("img opts: %+v", img)
	}
	if err := l.EnforceRecordLimit(6); err == nil {
		t.Fatal("expected record limit")
	}
	m := sampleManifest()
	m.Limits.MaxRecords = 1
	if err := m.ValidateRecordLimits(2); err == nil {
		t.Fatal("expected manifest record limit")
	}
}

func TestOpenManifestShardAndReadManifestFromObjectStore(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	store, err := NewLocalObjectStore(root)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(root, "train"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "train", "part.jsonl"), []byte("{\"a\":1}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	rc, err := OpenManifestShard(ctx, store, ManifestShardLayout{ID: "s1", Key: "train/part.jsonl"})
	if err != nil {
		t.Fatalf("open shard: %v", err)
	}
	_ = rc.Close()
	if _, err := OpenManifestShard(ctx, store, ManifestShardLayout{ID: "s2", Key: "../bad"}); err == nil {
		t.Fatal("expected traversal rejection")
	}

	m := sampleManifest()
	dir := t.TempDir()
	p := filepath.Join(dir, "m.json")
	if err := SaveManifest(p, m); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	fake := &fakeObjectStore{objects: map[string]string{"m.json": string(b)}}
	got, err := ReadManifestFromObjectStore(ctx, fake, "m.json", 0)
	if err != nil {
		t.Fatalf("read manifest from object store: %v", err)
	}
	if got.Name != m.Name {
		t.Fatalf("got: %+v", got)
	}
	if err := EnsureManifestTrusted(got); err != nil {
		t.Fatalf("trusted: %v", err)
	}
}
