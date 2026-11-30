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
		{"wrong version", strings.Replace(validRegistryJSON(), `"schema_version":1`, `"schema_version":2`, 1), errs.ErrUnsupportedSerializationVersion},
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
