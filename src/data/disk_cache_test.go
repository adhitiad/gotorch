package data

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func stringCodec() CacheCodec[string] {
	return CacheCodec[string]{
		Marshal:   func(v string) ([]byte, error) { return []byte(v), nil },
		Unmarshal: func(b []byte) (string, error) { return string(b), nil },
	}
}

func sampleCodec() CacheCodec[Sample] {
	return CacheCodec[Sample]{
		Marshal: func(sample Sample) ([]byte, error) {
			fields := make(map[string]any, len(sample.Names()))
			for _, name := range sample.Names() {
				value, _ := sample.Value(name)
				fields[name] = value
			}
			return json.Marshal(fields)
		},
		Unmarshal: func(b []byte) (Sample, error) {
			var fields map[string]any
			if err := json.Unmarshal(b, &fields); err != nil {
				return Sample{}, err
			}
			return NewSample(fields)
		},
	}
}

func TestDiskCacheRoundTripAndReopen(t *testing.T) {
	root := t.TempDir()
	opts := CacheOptions{MaxEntries: 10}
	cache, err := NewDiskCache[string](root, opts, stringCodec())
	if err != nil {
		t.Fatalf("NewDiskCache: %v", err)
	}
	ctx := context.Background()
	if err := cache.Put(ctx, "feature-1", "embedding-bytes"); err != nil {
		t.Fatalf("Put: %v", err)
	}
	if err := cache.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if _, _, err := cache.Get(ctx, "feature-1"); err == nil {
		t.Fatal("Get setelah Close harus error")
	}

	reopened, err := NewDiskCache[string](root, opts, stringCodec())
	if err != nil {
		t.Fatalf("NewDiskCache ulang: %v", err)
	}
	defer reopened.Close()
	value, found, err := reopened.Get(ctx, "feature-1")
	if err != nil || !found || value != "embedding-bytes" {
		t.Fatalf("Get setelah reopen = %q, %v, %v", value, found, err)
	}
	if reopened.Len() != 1 {
		t.Fatalf("Len setelah reopen = %d, want 1", reopened.Len())
	}
}

func TestDiskCacheTTL(t *testing.T) {
	root := t.TempDir()
	now := time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)
	opts := CacheOptions{MaxEntries: 4, TTL: time.Minute, Now: func() time.Time { return now }}
	cache, err := NewDiskCache[string](root, opts, stringCodec())
	if err != nil {
		t.Fatalf("NewDiskCache: %v", err)
	}
	ctx := context.Background()
	if err := cache.Put(ctx, "k", "v"); err != nil {
		t.Fatalf("Put: %v", err)
	}
	now = now.Add(61 * time.Second)
	if _, found, _ := cache.Get(ctx, "k"); found {
		t.Fatal("entry disk kedaluwarsa harus miss")
	}
	if cache.Len() != 0 {
		t.Fatalf("Len setelah kedaluwarsa = %d, want 0", cache.Len())
	}
	if err := cache.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
}

func TestDiskCacheIntegrityCorruptionIsMiss(t *testing.T) {
	root := t.TempDir()
	opts := CacheOptions{MaxEntries: 4}
	cache, err := NewDiskCache[string](root, opts, stringCodec())
	if err != nil {
		t.Fatalf("NewDiskCache: %v", err)
	}
	ctx := context.Background()
	if err := cache.Put(ctx, "k", "payload-asli"); err != nil {
		t.Fatalf("Put: %v", err)
	}
	if err := cache.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	path := filepath.Join(root, diskCacheEntryName("k"))
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("ReadFile entry: %v", err)
	}
	data[len(data)-1] ^= 0xff
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatalf("WriteFile korup: %v", err)
	}

	reopened, err := NewDiskCache[string](root, opts, stringCodec())
	if err != nil {
		t.Fatalf("NewDiskCache ulang: %v", err)
	}
	defer reopened.Close()
	if _, found, err := reopened.Get(ctx, "k"); err != nil || found {
		t.Fatalf("Get korup = found=%v err=%v, want miss", found, err)
	}
	if reopened.Len() != 0 {
		t.Fatalf("entry korup harus terhapus, Len = %d", reopened.Len())
	}
}

func TestDiskCacheByteBudgetEviction(t *testing.T) {
	root := t.TempDir()
	payload := strings.Repeat("x", 100)
	entrySize := int64(diskCacheHeaderSize + len(payload))
	opts := CacheOptions{MaxEntries: 10, MaxBytes: 2 * entrySize}
	cache, err := NewDiskCache[string](root, opts, stringCodec())
	if err != nil {
		t.Fatalf("NewDiskCache: %v", err)
	}
	defer cache.Close()
	ctx := context.Background()
	for _, key := range []string{"a", "b", "c"} {
		if err := cache.Put(ctx, key, payload); err != nil {
			t.Fatalf("Put %s: %v", key, err)
		}
	}
	if cache.Len() != 2 || cache.TotalBytes() > 2*entrySize {
		t.Fatalf("setelah eviksi len=%d bytes=%d", cache.Len(), cache.TotalBytes())
	}
	if _, found, _ := cache.Get(ctx, "a"); found {
		t.Fatal("entry terlama (a) harus terevksi")
	}
	if err := cache.Put(ctx, "big", strings.Repeat("y", int(2*entrySize))); err == nil {
		t.Fatal("entry melebihi anggaran byte harus ditolak")
	}
}

func TestDiskCacheValidation(t *testing.T) {
	root := t.TempDir()
	if _, err := NewDiskCache[string](root, CacheOptions{MaxEntries: 0}, stringCodec()); err == nil {
		t.Fatal("MaxEntries 0 harus error")
	}
	badCodec := CacheCodec[string]{Marshal: stringCodec().Marshal}
	if _, err := NewDiskCache[string](root, CacheOptions{MaxEntries: 1}, badCodec); err == nil {
		t.Fatal("codec tanpa Unmarshal harus error")
	}
}

func TestCachedTransformOnDiskSurvivesReopen(t *testing.T) {
	root := t.TempDir()
	var calls atomic.Int32
	makeTransform := func() Transform {
		wrapped, err := WithDescriptor(TransformFunc(func(ctx context.Context, sample Sample) (Sample, error) {
			calls.Add(1)
			value, _ := sample.Value("in")
			text, _ := value.(string)
			return NewSample(map[string]any{"out": strings.ToUpper(text)})
		}), TransformDescriptor{Name: "upper", Version: 1, Deterministic: true})
		if err != nil {
			t.Fatalf("WithDescriptor: %v", err)
		}
		return wrapped
	}
	opts := CacheOptions{MaxEntries: 16}

	cache, err := NewDiskCache[Sample](root, opts, sampleCodec())
	if err != nil {
		t.Fatalf("NewDiskCache Sample: %v", err)
	}
	cached, err := NewCachedTransform(makeTransform(), cache)
	if err != nil {
		t.Fatalf("NewCachedTransform: %v", err)
	}
	input := sampleWithFields(t, map[string]any{"in": "abc"})
	out, err := cached.Apply(context.Background(), input)
	if err != nil {
		t.Fatalf("Apply pertama: %v", err)
	}
	if value, _ := out.Value("out"); value != "ABC" {
		t.Fatalf("out = %v, want ABC", value)
	}
	if err := cache.Close(); err != nil {
		t.Fatalf("Close cache: %v", err)
	}

	reopened, err := NewDiskCache[Sample](root, opts, sampleCodec())
	if err != nil {
		t.Fatalf("NewDiskCache ulang: %v", err)
	}
	defer reopened.Close()
	cached2, err := NewCachedTransform(makeTransform(), reopened)
	if err != nil {
		t.Fatalf("NewCachedTransform ulang: %v", err)
	}
	out2, err := cached2.Apply(context.Background(), input)
	if err != nil {
		t.Fatalf("Apply setelah reopen: %v", err)
	}
	if value, _ := out2.Value("out"); value != "ABC" {
		t.Fatalf("out setelah reopen = %v, want ABC", value)
	}
	if got := calls.Load(); got != 1 {
		t.Fatalf("transform berjalan %d kali, want 1 (hit dari disk setelah reopen)", got)
	}
}
