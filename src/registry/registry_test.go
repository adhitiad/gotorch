package registry_test

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/registry"
)

func digest(value string) string {
	sum := sha256.Sum256([]byte(value))
	return hex.EncodeToString(sum[:])
}

func validEntry() registry.Entry {
	return registry.Entry{
		Name:        "llama-local",
		Version:     "1.2.3",
		Directory:   "model",
		Description: "Local model",
		Artifacts: []registry.Artifact{
			{Path: "config.json", Digest: digest("config")},
		},
	}
}

func validRegistryJSON() string {
	return `{"schema_version":1,"entries":[` +
		`{"name":"llama-local","version":"1.2.3","directory":"model",` +
		`"description":"Local model","artifacts":[` +
		`{"path":"config.json","digest":"` + digest("config") + `"}]}]}`
}

func TestParse(t *testing.T) {
	reg, err := registry.Parse([]byte(validRegistryJSON()), registry.DefaultLimits())
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	entry, ok := reg.Lookup("llama-local")
	if !ok || entry.Version != "1.2.3" || len(entry.Artifacts) != 1 {
		t.Fatalf("Lookup = %+v, %v", entry, ok)
	}
	entry.Artifacts[0].Path = "changed"
	entry.Artifacts[0].Digest = "changed"
	again, _ := reg.Lookup("llama-local")
	if again.Artifacts[0].Path != "config.json" || again.Artifacts[0].Digest != digest("config") {
		t.Fatal("Lookup returned an aliased entry")
	}
}

func TestParseRejectsHostileInput(t *testing.T) {
	cases := []struct {
		name  string
		input string
		want  error
	}{
		{"wrong version", strings.Replace(validRegistryJSON(), `"schema_version":1`, `"schema_version":3`, 1), errs.ErrUnsupportedSerializationVersion},
		{"unknown field", strings.Replace(validRegistryJSON(), `"version":"1.2.3"`, `"version":"1.2.3","extra":1`, 1), errs.ErrInvalidSerialization},
		{"trailing JSON", validRegistryJSON() + ` {}`, errs.ErrInvalidSerialization},
		{"empty entries", `{"schema_version":1,"entries":[]}`, nil},
		{"invalid path", strings.Replace(validRegistryJSON(), `"directory":"model"`, `"directory":"../model"`, 1), errs.ErrInvalidArgument},
		{"absolute path", strings.Replace(validRegistryJSON(), `"directory":"model"`, `"directory":"/model"`, 1), errs.ErrInvalidArgument},
		{"bad digest", strings.Replace(validRegistryJSON(), digest("config"), "ABC", 1), errs.ErrInvalidArgument},
		{"bad version", strings.Replace(validRegistryJSON(), `"1.2.3"`, `"01.2.3"`, 1), errs.ErrInvalidArgument},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := registry.Parse([]byte(tc.input), registry.DefaultLimits())
			if tc.want == nil {
				if err != nil {
					t.Fatalf("Parse: %v", err)
				}
				return
			}
			if !errors.Is(err, tc.want) {
				t.Fatalf("Parse error = %v; want %v", err, tc.want)
			}
		})
	}
}

func TestParseDuplicateAndLimit(t *testing.T) {
	duplicated := `{"schema_version":1,"entries":[` +
		`{"name":"same","version":"1.0.0","directory":"a","description":"A","artifacts":[]},` +
		`{"name":"same","version":"1.0.0","directory":"b","description":"B","artifacts":[]}]}`
	if _, err := registry.Parse([]byte(duplicated), registry.DefaultLimits()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("duplicate error = %v; want ErrInvalidArgument", err)
	}

	limits := registry.DefaultLimits()
	limits.FileMaxBytes = 4
	if _, err := registry.Parse([]byte(validRegistryJSON()), limits); err == nil {
		t.Fatal("oversized registry was accepted")
	}
	limits = registry.DefaultLimits()
	limits.Inspect.Manifest.MaxFileBytes = 0
	if err := limits.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("limits error = %v; want ErrInvalidArgument", err)
	}
}

func TestRegistryAddSortedAndCloned(t *testing.T) {
	reg := registry.NewRegistry()
	second := validEntry()
	second.Name = "zeta-model"
	first := validEntry()
	first.Name = "alpha-model"
	if err := reg.Add(second); err != nil {
		t.Fatal(err)
	}
	if err := reg.Add(first); err != nil {
		t.Fatal(err)
	}
	entries := reg.Entries()
	if len(entries) != 2 || entries[0].Name != "alpha-model" || entries[1].Name != "zeta-model" {
		t.Fatalf("Entries = %+v", entries)
	}
	entries[0].Artifacts[0].Path = "changed"
	if got, _ := reg.Lookup("alpha-model"); got.Artifacts[0].Path != "config.json" {
		t.Fatal("Entries returned an aliased artifact slice")
	}
	if err := reg.Add(first); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("duplicate Add error = %v; want ErrInvalidArgument", err)
	}
}

func TestReadWriteFileRoundTrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), registry.DefaultFileName)
	reg := registry.NewRegistry()
	if err := reg.Add(validEntry()); err != nil {
		t.Fatal(err)
	}
	if err := registry.WriteFile(path, reg, registry.DefaultLimits()); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	loaded, err := registry.ReadFile(path, registry.DefaultLimits())
	if err != nil {
		t.Fatalf("ReadFile: %v", err)
	}
	if got, ok := loaded.Lookup("llama-local"); !ok || got.Description != "Local model" {
		t.Fatalf("loaded entry = %+v, %v", got, ok)
	}
}

func TestWriteFileOverwriteAtomicAndFailurePreservesExisting(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, registry.DefaultFileName)
	reg := registry.NewRegistry()
	if err := reg.Add(validEntry()); err != nil {
		t.Fatal(err)
	}
	if err := registry.WriteFile(path, reg, registry.DefaultLimits()); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	before, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	// Overwrite existing file succeeds via temp+rename and leaves no temp files.
	if err := registry.WriteFile(path, reg, registry.DefaultLimits()); err != nil {
		t.Fatalf("overwrite: %v", err)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 || entries[0].Name() != registry.DefaultFileName {
		t.Fatalf("directory after overwrite = %v, want only %s", entries, registry.DefaultFileName)
	}
	// A failing write (encoded size over a tiny limit) leaves the existing
	// registry byte-for-byte intact and creates no temp file.
	tiny := registry.DefaultLimits()
	tiny.FileMaxBytes = 1
	if err := registry.WriteFile(path, reg, tiny); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("oversized WriteFile error = %v; want ErrInvalidArgument", err)
	}
	after, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if string(after) != string(before) {
		t.Fatalf("existing registry changed after failed write:\n got %s\nwant %s", after, before)
	}
	entries, err = os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 {
		t.Fatalf("directory after failed write = %v, want exactly 1 entry", entries)
	}
}

func TestNilRegistry(t *testing.T) {
	var reg *registry.Registry
	if err := reg.Add(validEntry()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Add error = %v; want ErrInvalidArgument", err)
	}
	if _, ok := reg.Lookup("x"); ok {
		t.Fatal("nil registry returned an entry")
	}
	if entries := reg.Entries(); entries != nil {
		t.Fatalf("Entries = %v; want nil", entries)
	}
	if err := registry.WriteFile(filepath.Join(t.TempDir(), "models.json"), reg, registry.DefaultLimits()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("WriteFile error = %v; want ErrInvalidArgument", err)
	}
}

func TestRegistryConcurrentAccess(t *testing.T) {
	reg := registry.NewRegistry()
	var wg sync.WaitGroup
	errsCh := make(chan error, 8)
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			entry := validEntry()
			entry.Name = fmt.Sprintf("model-%02d", i)
			if err := reg.Add(entry); err != nil {
				errsCh <- err
			}
			reg.Entries()
			reg.Lookup(entry.Name)
		}(i)
	}
	wg.Wait()
	close(errsCh)
	for err := range errsCh {
		t.Fatalf("concurrent access: %v", err)
	}
	if got := len(reg.Entries()); got != 8 {
		t.Fatalf("registered %d models; want 8", got)
	}
}

func TestFilePathValidation(t *testing.T) {
	if _, err := registry.ReadFile("", registry.DefaultLimits()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("empty path error = %v; want ErrInvalidArgument", err)
	}
	missing := filepath.Join(t.TempDir(), "missing.json")
	if _, err := registry.ReadFile(missing, registry.DefaultLimits()); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("missing file error = %v; want os.ErrNotExist", err)
	}
}

func TestParseReadsV1AndWriteProducesV2(t *testing.T) {
	reg, err := registry.Parse([]byte(validRegistryJSON()), registry.DefaultLimits())
	if err != nil {
		t.Fatalf("Parse v1: %v", err)
	}
	path := filepath.Join(t.TempDir(), registry.DefaultFileName)
	if err := registry.WriteFile(path, reg, registry.DefaultLimits()); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(data), `"schema_version": 2`) {
		t.Fatalf("expected schema_version 2, got: %s", string(data))
	}
	if _, err := registry.Parse(data, registry.DefaultLimits()); err != nil {
		t.Fatalf("Parse v2: %v", err)
	}
}

func TestV2FieldsRoundTripAndValidation(t *testing.T) {
	input := `{"schema_version":2,"entries":[{"name":"llama-local","version":"1.2.3","directory":"model","description":"Local model","artifacts":[{"path":"config.json","digest":"` + digest("config") + `"}],"revision":"rev-001","tags":["text","decoder"],"aliases":["llama"],"metadata":{"architecture":"llama","format":"safetensors"},"license":"apache-2.0","runtime":"cpu"}]}`
	reg, err := registry.Parse([]byte(input), registry.DefaultLimits())
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	e, ok := reg.Lookup("llama-local")
	if !ok || e.Revision != "rev-001" || e.License != "apache-2.0" || e.Runtime != "cpu" {
		t.Fatalf("entry=%+v ok=%v", e, ok)
	}
	if len(e.Tags) != 2 || len(e.Aliases) != 1 || e.Metadata["architecture"] != "llama" {
		t.Fatalf("fields=%+v", e)
	}
}

func TestRejectsDuplicateTagAliasRevisionAndCredentialMetadata(t *testing.T) {
	base := func(replOld, replNew string) string {
		return strings.Replace(validRegistryJSON(), `"description":"Local model"`, `"description":"Local model",`+replNew, 1)
	}
	cases := []struct {
		name  string
		input string
	}{
		{"duplicate tag", base("", `"tags":["a","a"]`)},
		{"duplicate alias", base("", `"aliases":["a","a"]`)},
		{"credential metadata key", base("", `"metadata":{"api_key":"x"}`)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := registry.Parse([]byte(tc.input), registry.DefaultLimits())
			if !errors.Is(err, errs.ErrInvalidArgument) {
				t.Fatalf("err=%v want ErrInvalidArgument", err)
			}
		})
	}

	// duplicate revision across entries
	dupRev := `{"schema_version":2,"entries":[` +
		`{"name":"a-model","version":"1.0.0","directory":"a","description":"A","artifacts":[],"revision":"same"},` +
		`{"name":"b-model","version":"1.0.0","directory":"b","description":"B","artifacts":[],"revision":"same"}]}`
	if _, err := registry.Parse([]byte(dupRev), registry.DefaultLimits()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("duplicate revision err=%v", err)
	}

	// duplicate alias conflicts with another name
	aliasConflict := `{"schema_version":2,"entries":[` +
		`{"name":"a-model","version":"1.0.0","directory":"a","description":"A","artifacts":[],"aliases":["b-model"]},` +
		`{"name":"b-model","version":"1.0.0","directory":"b","description":"B","artifacts":[]}] }`
	if _, err := registry.Parse([]byte(aliasConflict), registry.DefaultLimits()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("alias conflict err=%v", err)
	}
}

func TestContentIDDeterministicAndDedup(t *testing.T) {
	e1 := validEntry()
	e1.Revision = "rev1"
	e2 := validEntry()
	e2.Revision = "rev1"
	e2.Artifacts = []registry.Artifact{{Path: "config.json", Digest: digest("config")}}
	id1, err := e1.ContentID()
	if err != nil {
		t.Fatal(err)
	}
	id2, err := e2.ContentID()
	if err != nil {
		t.Fatal(err)
	}
	if id1 != id2 {
		t.Fatalf("content ids differ: %s %s", id1, id2)
	}
	e2.Artifacts[0].Digest = digest("other")
	id3, _ := e2.ContentID()
	if id1 == id3 {
		t.Fatal("content id should change when digest changes")
	}

	r1 := registry.NewRegistry()
	r2 := registry.NewRegistry()
	if err := r1.Add(e1); err != nil {
		t.Fatal(err)
	}
	if err := r2.Add(e2); err != nil {
		t.Fatal(err)
	}
	added, skipped, err := r1.MergeDedup(r2)
	if err == nil {
		t.Fatal("expected conflict")
	}
	_ = added
	_ = skipped
}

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
