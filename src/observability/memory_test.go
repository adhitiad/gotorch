package observability

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

func int64ptr(v int64) *int64 { return &v }

func TestCollectMemoryProfileProvenance(t *testing.T) {
	profile, err := CollectMemoryProfile(MemoryInputs{
		HeapBytes:           int64ptr(1000),
		ResidentSetBytes:    int64ptr(5000),
		VirtualSizeBytes:    int64ptr(9000),
		MappedBytes:         int64ptr(3000),
		KVCacheBytes:        700,
		KVCacheProvenance:   MemoryMeasured,
		WorkspaceBytes:      200,
		WorkspaceProvenance: MemoryEstimated,
		CollectedAt:         waktuLog,
	})
	if err != nil {
		t.Fatalf("CollectMemoryProfile: %v", err)
	}
	if err := profile.Validate(); err != nil {
		t.Fatalf("profil tidak valid: %v", err)
	}
	checks := map[string]struct {
		bytes int64
		prov  MemoryProvenance
	}{
		MemoryComponentHeap:          {1000, MemoryMeasured},
		MemoryComponentResidentSet:   {5000, MemoryMeasured},
		MemoryComponentMappedVirtual: {3000, MemoryMeasured},
		MemoryComponentVirtualSize:   {9000, MemoryMeasured},
		MemoryComponentKVCache:       {700, MemoryMeasured},
		MemoryComponentWorkspace:     {200, MemoryEstimated},
	}
	if len(profile.Components) != len(checks) {
		t.Fatalf("components=%d want %d", len(profile.Components), len(checks))
	}
	for name, want := range checks {
		got, ok := profile.Component(name)
		if !ok || got.Bytes != want.bytes || got.Provenance != want.prov {
			t.Fatalf("%s=%+v want bytes=%d prov=%v", name, got, want.bytes, want.prov)
		}
	}
	// Mapped virtual dan resident adalah komponen berbeda yang tidak
	// pernah saling menggantikan.
	mapped, _ := profile.Component(MemoryComponentMappedVirtual)
	rss, _ := profile.Component(MemoryComponentResidentSet)
	if mapped.Bytes == rss.Bytes && mapped.Name == rss.Name {
		t.Fatal("mapped dan resident tertukar")
	}
	if profile.Basis != "point_sample" || profile.Overhead != MemoryCollectionOverhead {
		t.Fatalf("pengungkapan basis/overhead hilang: %+v", profile)
	}
}

func TestCollectMemoryProfileDefaultsAndValidation(t *testing.T) {
	// Default: heap selalu terukur; RSS/virtual mengikuti platform dan
	// dinyatakan unavailable bila platform tidak menyediakannya.
	profile, err := CollectMemoryProfile(MemoryInputs{CollectedAt: waktuLog})
	if err != nil {
		t.Fatal(err)
	}
	heap, _ := profile.Component(MemoryComponentHeap)
	if heap.Provenance != MemoryMeasured {
		t.Fatalf("heap=%+v want measured", heap)
	}
	for _, name := range []string{MemoryComponentResidentSet, MemoryComponentVirtualSize} {
		comp, _ := profile.Component(name)
		if comp.Provenance == MemoryUnavailable && comp.Bytes != 0 {
			t.Fatalf("%s unavailable tetapi bytes=%d", name, comp.Bytes)
		}
	}
	kv, _ := profile.Component(MemoryComponentKVCache)
	if kv.Provenance != MemoryUnavailable || kv.Bytes != 0 {
		t.Fatalf("kv tanpa masukan=%+v want unavailable/0", kv)
	}
	bads := []MemoryInputs{
		{HeapBytes: int64ptr(-1)},
		{KVCacheBytes: 10}, // bytes tanpa provenans
		{KVCacheBytes: 10, KVCacheProvenance: MemoryUnavailable},
		{WorkspaceBytes: -5, WorkspaceProvenance: MemoryMeasured},
		{KVCacheProvenance: MemoryProvenance("kira-kira")},
	}
	for i, in := range bads {
		if _, err := CollectMemoryProfile(in); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("kasus %d: err=%v want ErrInvalidArgument", i, err)
		}
	}
}

func TestMemorySamplerBoundedRing(t *testing.T) {
	calls := 0
	var mu sync.Mutex
	sampler, err := NewMemorySampler(MemorySamplerOptions{
		Capacity: 2,
		Collect: func() MemoryProfile {
			mu.Lock()
			defer mu.Unlock()
			calls++
			return MemoryProfile{CollectedAt: waktuLog.Add(time.Duration(calls) * time.Second)}
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 3; i++ {
		sampler.Sample()
	}
	samples := sampler.Samples()
	if len(samples) != 2 {
		t.Fatalf("samples=%d want 2", len(samples))
	}
	if !samples[0].CollectedAt.After(waktuLog) || !samples[1].CollectedAt.After(samples[0].CollectedAt) {
		t.Fatalf("urutan sampel salah: %v -> %v", samples[0].CollectedAt, samples[1].CollectedAt)
	}
	stats := sampler.Stats()
	if stats.Capacity != 2 || stats.Stored != 2 || stats.Dropped != 1 {
		t.Fatalf("stats=%+v want {2 2 1}", stats)
	}
	if _, err := NewMemorySampler(MemorySamplerOptions{Capacity: -1}); err == nil {
		t.Fatal("kapasitas negatif harus ditolak")
	}
	zero, err := NewMemorySampler(MemorySamplerOptions{Capacity: 0})
	if err != nil || zero.Stats().Capacity != DefaultMemorySampleCapacity {
		t.Fatalf("kapasitas default: stats=%+v err=%v", zero.Stats(), err)
	}
	if err := zero.Start(context.Background()); err == nil {
		t.Fatal("Start tanpa interval harus ditolak")
	}
}

func TestMemorySamplerStartUntilCancel(t *testing.T) {
	sampled := make(chan struct{}, 16)
	sampler, err := NewMemorySampler(MemorySamplerOptions{
		Capacity: 8,
		Interval: 5 * time.Millisecond,
		Collect: func() MemoryProfile {
			select {
			case sampled <- struct{}{}:
			default:
			}
			return MemoryProfile{CollectedAt: waktuLog}
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- sampler.Start(ctx) }()
	select {
	case <-sampled:
	case <-time.After(2 * time.Second):
		t.Fatal("sampler tidak mengumpulkan sampel pertama")
	}
	cancel()
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("Start err=%v want Canceled", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("Start tidak berhenti setelah cancel")
	}
	if sampler.Stats().Stored == 0 {
		t.Fatal("tidak ada sampel tersimpan")
	}
}
