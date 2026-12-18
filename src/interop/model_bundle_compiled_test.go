package interop

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func buildCompiledTestGraph(t *testing.T, name string) *compiler.Graph {
	t.Helper()
	g := compiler.NewGraph(name)
	x, err := g.AddValue(dtype.Float32, []int64{1, 2})
	if err != nil {
		t.Fatal(err)
	}
	w, err := g.AddValue(dtype.Float32, []int64{2, 2})
	if err != nil {
		t.Fatal(err)
	}
	mm, err := g.AddNode(compiler.OpMatMul, x, w)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := g.AddNode(compiler.OpRelu, mm.Outputs[0]); err != nil {
		t.Fatal(err)
	}
	if err := compiler.AssignInferredOutputs(g); err != nil {
		t.Fatal(err)
	}
	return g
}

func TestCompiledCacheRoundTrip(t *testing.T) {
	dir := t.TempDir()
	graphs := map[string]*compiler.Graph{
		"mlp":  buildCompiledTestGraph(t, "mlp"),
		"attn": buildCompiledTestGraph(t, "attn"),
	}
	if err := WriteCompiledCache(dir, graphs); err != nil {
		t.Fatal(err)
	}
	cache, err := LoadCompiledCache(dir)
	if err != nil {
		t.Fatal(err)
	}
	if cache.Loaded() != 2 || len(cache.Graphs) != 2 {
		t.Fatalf("loaded=%d graphs=%d want 2", cache.Loaded(), len(cache.Graphs))
	}
	for name, g := range graphs {
		want, err := g.Fingerprint()
		if err != nil {
			t.Fatal(err)
		}
		got, ok := cache.Graphs[name+CompiledCacheArtifactSuffix]
		if !ok {
			t.Fatalf("graf %q tidak dimuat", name)
		}
		gotFP, err := got.Fingerprint()
		if err != nil {
			t.Fatal(err)
		}
		if gotFP != want {
			t.Fatalf("fingerprint %q = %q want %q", name, gotFP, want)
		}
	}
}

func TestCompiledCacheMissingIsEmpty(t *testing.T) {
	cache, err := LoadCompiledCache(t.TempDir())
	if err != nil {
		t.Fatalf("compiled cache opsional tidak boleh error saat tidak ada: %v", err)
	}
	if cache.Loaded() != 0 || len(cache.Statuses) != 0 {
		t.Fatalf("cache=%+v want kosong", cache)
	}
	if _, err := LoadCompiledCache(""); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("dir kosong: %v want ErrInvalidArgument", err)
	}
}

func TestCompiledCacheTamperedArtifactIgnored(t *testing.T) {
	dir := t.TempDir()
	if err := WriteCompiledCache(dir, map[string]*compiler.Graph{
		"a": buildCompiledTestGraph(t, "a"),
		"b": buildCompiledTestGraph(t, "b"),
	}); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, ModelBundleCompiledDir, "a"+CompiledCacheArtifactSuffix)
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	raw[len(raw)-1] ^= 0xFF
	if err := os.WriteFile(path, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	cache, err := LoadCompiledCache(dir)
	if err != nil {
		t.Fatalf("artefak rusak tidak boleh menggagalkan bundle: %v", err)
	}
	if cache.Loaded() != 1 {
		t.Fatalf("loaded=%d want 1 (b tetap dimuat)", cache.Loaded())
	}
	reasons := map[string]string{}
	for _, s := range cache.Statuses {
		reasons[s.File] = s.Reason
	}
	if reasons["a"+CompiledCacheArtifactSuffix] != CompiledCacheReasonChecksumMismatch {
		t.Fatalf("alasan a = %q want %q", reasons["a"+CompiledCacheArtifactSuffix], CompiledCacheReasonChecksumMismatch)
	}
	if reasons["b"+CompiledCacheArtifactSuffix] != "" {
		t.Fatalf("b harus dimuat tanpa alasan, dapat %q", reasons["b"+CompiledCacheArtifactSuffix])
	}
}

func TestCompiledCacheFingerprintMismatchIgnored(t *testing.T) {
	dir := t.TempDir()
	if err := WriteCompiledCache(dir, map[string]*compiler.Graph{"a": buildCompiledTestGraph(t, "a")}); err != nil {
		t.Fatal(err)
	}
	indexPath := filepath.Join(dir, ModelBundleCompiledDir, ModelBundleCompiledIndexFile)
	data, err := os.ReadFile(indexPath)
	if err != nil {
		t.Fatal(err)
	}
	var index CompiledCacheIndex
	if err := json.Unmarshal(data, &index); err != nil {
		t.Fatal(err)
	}
	index.Entries[0].GraphFingerprint = "sha256:0000000000000000000000000000000000000000000000000000000000000000"
	encoded, err := json.Marshal(index)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(indexPath, encoded, 0o644); err != nil {
		t.Fatal(err)
	}
	cache, err := LoadCompiledCache(dir)
	if err != nil {
		t.Fatal(err)
	}
	if cache.Loaded() != 0 || cache.Statuses[0].Reason != CompiledCacheReasonFingerprintMismatch {
		t.Fatalf("cache=%+v want fingerprint_mismatch", cache.Statuses)
	}
}

func TestCompiledCacheRejectsInvalidIndex(t *testing.T) {
	dir := t.TempDir()
	compiledDir := filepath.Join(dir, ModelBundleCompiledDir)
	if err := os.MkdirAll(compiledDir, 0o755); err != nil {
		t.Fatal(err)
	}
	write := func(index CompiledCacheIndex) {
		t.Helper()
		encoded, err := json.Marshal(index)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(compiledDir, ModelBundleCompiledIndexFile), encoded, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	valid := CompiledCacheEntry{File: "a.ir", Kind: CompiledCacheKindIR, IRVersion: compiler.IRVersion, GraphFingerprint: "sha256:aa", Sha256: "sha256:0000000000000000000000000000000000000000000000000000000000000000"}

	write(CompiledCacheIndex{Version: 99, IRVersion: compiler.IRVersion})
	if _, err := LoadCompiledCache(dir); !errors.Is(err, errs.ErrUnsupportedSerializationVersion) {
		t.Fatalf("versi 99: %v want ErrUnsupportedSerializationVersion", err)
	}
	traversal := valid
	traversal.File = "../evil.ir"
	write(CompiledCacheIndex{Version: CompiledCacheIndexVersion, IRVersion: compiler.IRVersion, Entries: []CompiledCacheEntry{traversal}})
	if _, err := LoadCompiledCache(dir); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("traversal: %v want ErrInvalidArgument", err)
	}
	dup := valid
	write(CompiledCacheIndex{Version: CompiledCacheIndexVersion, IRVersion: compiler.IRVersion, Entries: []CompiledCacheEntry{dup, dup}})
	if _, err := LoadCompiledCache(dir); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("duplikat: %v want ErrInvalidArgument", err)
	}
	write(CompiledCacheIndex{Version: CompiledCacheIndexVersion, IRVersion: compiler.IRVersion, Entries: []CompiledCacheEntry{{File: "a.ir", Kind: "plan", IRVersion: compiler.IRVersion, GraphFingerprint: "sha256:aa", Sha256: valid.Sha256}}})
	if _, err := LoadCompiledCache(dir); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("kind plan: %v want ErrInvalidArgument", err)
	}
}

func TestCompiledCacheWriteRejectsInvalidName(t *testing.T) {
	if err := WriteCompiledCache(t.TempDir(), map[string]*compiler.Graph{"a/b": buildCompiledTestGraph(t, "x")}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nama dengan separator: %v want ErrInvalidArgument", err)
	}
	if err := WriteCompiledCache(t.TempDir(), map[string]*compiler.Graph{"n": nil}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("graf nil: %v want ErrInvalidArgument", err)
	}
}
