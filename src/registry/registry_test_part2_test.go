package registry_test

import (
	"testing"

	"github.com/adhitiad/gotorch/src/registry"
)

func TestMergeDedupSkipsIdentical(t *testing.T) {
	e := validEntry()
	e.Revision = "rev1"
	r1 := registry.NewRegistry()
	r2 := registry.NewRegistry()
	if err := r1.Add(e); err != nil {
		t.Fatal(err)
	}
	if err := r2.Add(e.Clone()); err != nil {
		t.Fatal(err)
	}
	added, skipped, err := r1.MergeDedup(r2)
	if err != nil {
		t.Fatal(err)
	}
	if added != 0 || skipped != 1 {
		t.Fatalf("added=%d skipped=%d", added, skipped)
	}
}

func TestEntryCacheEviction(t *testing.T) {
	c, err := registry.NewEntryCache(registry.CachePolicy{MaxEntries: 2, MaxBytes: 1024})
	if err != nil {
		t.Fatal(err)
	}
	e1 := validEntry()
	e1.Name = "a-model"
	e1.Revision = "r1"
	e2 := validEntry()
	e2.Name = "b-model"
	e2.Revision = "r2"
	e3 := validEntry()
	e3.Name = "c-model"
	e3.Revision = "r3"
	if err := c.Put("k1", e1, 10); err != nil {
		t.Fatal(err)
	}
	if err := c.Put("k2", e2, 10); err != nil {
		t.Fatal(err)
	}
	if err := c.Put("k3", e3, 10); err != nil {
		t.Fatal(err)
	}
	if c.Len() != 2 {
		t.Fatalf("len=%d", c.Len())
	}
	if _, ok := c.Get("k1"); ok {
		t.Fatal("k1 should be evicted")
	}
	if _, ok := c.Get("k3"); !ok {
		t.Fatal("k3 missing")
	}
}

func TestV2ExplicitFieldsRoundTrip(t *testing.T) {
	input := `{"schema_version":2,"entries":[{"name":"llama-local","version":"1.2.3","directory":"model","description":"Local model","artifacts":[{"path":"config.json","digest":"` + digest("config") + `"}],"revision":"rev-001","architecture":"llama","tokenizer":"hf-bpe","dtype":"float16","artifact_format":"safetensors","manifest":"model/manifest.json","license":"apache-2.0","runtime":"cpu"}]}`
	reg, err := registry.Parse([]byte(input), registry.DefaultLimits())
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	e, _ := reg.Lookup("llama-local")
	if e.Architecture != "llama" || e.Tokenizer != "hf-bpe" || e.DType != "float16" || e.ArtifactFormat != "safetensors" || e.Manifest != "model/manifest.json" {
		t.Fatalf("entry=%+v", e)
	}
}
