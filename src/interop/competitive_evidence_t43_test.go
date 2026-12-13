package interop

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func t43LoadJSONMap(t *testing.T, relPath string) map[string]any {
	t.Helper()
	full := filepath.Join(fixtureCorpusRepoRoot(t), filepath.FromSlash(relPath))
	data, err := os.ReadFile(full)
	if err != nil {
		t.Fatalf("artefak benchmark %s tidak terbaca: %v", relPath, err)
	}
	var decoded map[string]any
	data = bytes.TrimPrefix(data, []byte{0xef, 0xbb, 0xbf})
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatalf("artefak benchmark %s bukan JSON: %v", relPath, err)
	}
	return decoded
}

func t43RequireEnvironmentKeys(t *testing.T, decoded map[string]any, keys ...string) map[string]any {
	t.Helper()
	env, ok := decoded["environment"].(map[string]any)
	if !ok {
		t.Fatal("artefak benchmark tanpa environment object")
	}
	for _, key := range keys {
		if _, present := env[key]; !present {
			t.Fatalf("environment artefak kehilangan kunci %q", key)
		}
	}
	return env
}

// TestT43RetainedBenchmarkArtifacts memverifikasi artefak mentah benchmark
// kompetitif TASK_37 yang tertahan di repo: skema per harness TASK_12/T37.2,
// metadata lingkungan, strata thread, kegagalan yang dipertahankan (status
// failed), dan pemisahan fase load/TTFT/generate pada hasil SmolLM2.
func TestT43RetainedBenchmarkArtifacts(t *testing.T) {
	schemas := map[string]string{
		"tools/gotorch-benchmark/inputs/results.json":           "gotorch-benchmark/1",
		"tools/pytorch-benchmark/results-t37-1t.json":           "pytorch-benchmark/1",
		"tools/pytorch-benchmark/results-t37-12t.json":          "pytorch-benchmark/1",
		"tools/pytorch-benchmark/results-training-t37-1t.json":  "pytorch-benchmark/1",
		"tools/pytorch-benchmark/results-training-t37-12t.json": "pytorch-benchmark/1",
		"tools/pytorch-benchmark/results-smollm2-t37-1t.json":   "pytorch-benchmark/1",
		"tools/pytorch-benchmark/results-smollm2-t37-12t.json":  "pytorch-benchmark/1",
		"tools/pytorch-benchmark/results-smollm2-t43-1t.json":   "pytorch-benchmark/1",
		"tools/pytorch-benchmark/results-smollm2-t43-12t.json":  "pytorch-benchmark/1",
		"tools/tensorflow-benchmark/results-t37-1t.json":        "tensorflow-benchmark/1",
		"tools/tensorflow-benchmark/results-t37-12t.json":       "tensorflow-benchmark/1",
		"tools/candle-benchmark/results-t37-1t.json":            "candle-benchmark/1",
		"tools/candle-benchmark/results-t37-12t.json":           "candle-benchmark/1",
		"tools/burn-benchmark/results-t37-1t.json":              "burn-benchmark/1",
		"tools/burn-benchmark/results-t37-12t.json":             "burn-benchmark/1",
		"tools/gotorch-benchmark/inputs-t43/results.json":       "gotorch-benchmark/1",
		"tools/pytorch-benchmark/results-t43-1t.json":           "pytorch-benchmark/1",
		"tools/pytorch-benchmark/results-t43-12t.json":          "pytorch-benchmark/1",
		"tools/pytorch-benchmark/results-training-t43-1t.json":  "pytorch-benchmark/1",
		"tools/pytorch-benchmark/results-training-t43-12t.json": "pytorch-benchmark/1",
		"tools/tensorflow-benchmark/results-t43-1t.json":        "tensorflow-benchmark/1",
		"tools/tensorflow-benchmark/results-t43-12t.json":       "tensorflow-benchmark/1",
		"tools/candle-benchmark/results-t43-1t.json":            "candle-benchmark/1",
		"tools/candle-benchmark/results-t43-12t.json":           "candle-benchmark/1",
		"tools/burn-benchmark/results-t43-1t.json":              "burn-benchmark/1",
		"tools/burn-benchmark/results-t43-12t.json":             "burn-benchmark/1",
	}
	for relPath, wantSchema := range schemas {
		decoded := t43LoadJSONMap(t, relPath)
		if decoded["schema"] != wantSchema {
			t.Fatalf("%s schema = %v, want %q", relPath, decoded["schema"], wantSchema)
		}
		t43RequireEnvironmentKeys(t, decoded)
	}
	gotorch := t43LoadJSONMap(t, "tools/gotorch-benchmark/inputs/results.json")
	t43RequireEnvironmentKeys(t, gotorch, "go_version", "GOOS", "GOARCH", "git_dirty", "gomaxprocs_env")
	gotorchT43 := t43LoadJSONMap(t, "tools/gotorch-benchmark/inputs-t43/results.json")
	t43RequireEnvironmentKeys(t, gotorchT43, "go_version", "GOOS", "GOARCH", "git_dirty", "gomaxprocs_env")
	for relPath, wantThreads := range map[string]float64{
		"tools/pytorch-benchmark/results-t37-1t.json":     1,
		"tools/pytorch-benchmark/results-t37-12t.json":    12,
		"tools/pytorch-benchmark/results-t43-1t.json":     1,
		"tools/pytorch-benchmark/results-t43-12t.json":    12,
		"tools/tensorflow-benchmark/results-t43-1t.json":  1,
		"tools/tensorflow-benchmark/results-t43-12t.json": 12,
	} {
		decoded := t43LoadJSONMap(t, relPath)
		env := decoded["environment"].(map[string]any)
		if env["threads"] != wantThreads {
			t.Fatalf("%s environment.threads = %v, want %v", relPath, env["threads"], wantThreads)
		}
	}
	pytorch := t43LoadJSONMap(t, "tools/pytorch-benchmark/results-t37-1t.json")
	results, ok := pytorch["results"].([]any)
	if !ok || len(results) == 0 {
		t.Fatal("hasil pytorch t37 kosong")
	}
	failed := 0
	for _, item := range results {
		row, ok := item.(map[string]any)
		if !ok {
			t.Fatal("baris hasil pytorch bukan object")
		}
		if row["status"] == "failed" {
			failed++
		}
	}
	if failed == 0 {
		t.Fatal("kegagalan compile pytorch tidak dipertahankan di artefak mentah")
	}
	// Run baru T43.3 mempertahankan pola yang sama: baris compile yang
	// gagal (MSVC absen) tetap di artefak, dan baris compile yang lolos
	// mencatat compile_time_s terpisah dari steady-state.
	pytorchT43 := t43LoadJSONMap(t, "tools/pytorch-benchmark/results-t43-1t.json")
	resultsT43, ok := pytorchT43["results"].([]any)
	if !ok || len(resultsT43) == 0 {
		t.Fatal("hasil pytorch t43 kosong")
	}
	failedT43, compileTimed := 0, 0
	for _, item := range resultsT43 {
		row, ok := item.(map[string]any)
		if !ok {
			t.Fatal("baris hasil pytorch t43 bukan object")
		}
		if row["status"] == "failed" {
			failedT43++
		}
		if row["mode"] == "compile" && row["compile_time_s"] != nil {
			compileTimed++
		}
	}
	if failedT43 == 0 {
		t.Fatal("kegagalan compile pytorch run t43 tidak dipertahankan")
	}
	if compileTimed == 0 {
		t.Fatal("tidak ada baris compile pytorch t43 dengan compile_time_s terpisah")
	}
	smol := t43LoadJSONMap(t, "tools/pytorch-benchmark/results-smollm2-t37-1t.json")
	smolResults, ok := smol["results"].([]any)
	if !ok || len(smolResults) != 1 {
		t.Fatalf("hasil smollm2 = %v, want tepat satu baris", smol["results"])
	}
	row, ok := smolResults[0].(map[string]any)
	if !ok {
		t.Fatal("baris smollm2 bukan object")
	}
	for _, key := range []string{"load_ms_median", "ttft_ms_median", "generate_step_ms_median", "generated_ids", "rss_peak_during_load_bytes"} {
		if _, present := row[key]; !present {
			t.Fatalf("hasil smollm2 kehilangan fase %q", key)
		}
	}
	if ids, ok := row["generated_ids"].([]any); !ok || len(ids) != 4 {
		t.Fatalf("generated_ids smollm2 = %v, want 4 token gated", row["generated_ids"])
	}
	// Run W3 baru T43.3: fase load/TTFT/generate terpisah dan token yang
	// sama persis dengan gerbang Go [7042 30 7042 314] pada kedua strata.
	for _, relPath := range []string{
		"tools/pytorch-benchmark/results-smollm2-t43-1t.json",
		"tools/pytorch-benchmark/results-smollm2-t43-12t.json",
	} {
		smolT43 := t43LoadJSONMap(t, relPath)
		results, ok := smolT43["results"].([]any)
		if !ok || len(results) != 1 {
			t.Fatalf("%s hasil smollm2 = %v, want tepat satu baris", relPath, smolT43["results"])
		}
		rowT43, ok := results[0].(map[string]any)
		if !ok {
			t.Fatalf("%s baris smollm2 bukan object", relPath)
		}
		for _, key := range []string{"load_ms_median", "ttft_ms_median", "generate_step_ms_median", "generated_ids", "rss_peak_during_load_bytes", "top_token", "top_logit"} {
			if _, present := rowT43[key]; !present {
				t.Fatalf("%s hasil smollm2 kehilangan fase %q", relPath, key)
			}
		}
		if rowT43["top_token"] != float64(7042) {
			t.Fatalf("%s top_token = %v, want 7042", relPath, rowT43["top_token"])
		}
		ids, ok := rowT43["generated_ids"].([]any)
		if !ok || len(ids) != 4 || ids[0] != float64(7042) || ids[1] != float64(30) || ids[2] != float64(7042) || ids[3] != float64(314) {
			t.Fatalf("%s generated_ids = %v, want [7042 30 7042 314]", relPath, rowT43["generated_ids"])
		}
	}
	// Record T37.2 kanonik mempertahankan strata dan penolakan ranking.
	auditPath := filepath.Join(fixtureCorpusRepoRoot(t), "docs", "internal", "audit", "TASK_37_PERFORMANCE_T37.2.md")
	auditData, err := os.ReadFile(auditPath)
	if err != nil {
		t.Fatal(err)
	}
	for _, phrase := range []string{"partially comparable", "not run", "ranking framework keseluruhan"} {
		if !strings.Contains(string(auditData), phrase) {
			t.Fatalf("audit T37.2 kehilangan strata wajib %q", phrase)
		}
	}
	// Record T43.3 yang dipublikasikan sesi ini juga wajib teruji.
	t43AuditPath := filepath.Join(fixtureCorpusRepoRoot(t), "docs", "internal", "audit", "TASK_43_COMPETITIVE_T43.3.md")
	t43AuditData, err := os.ReadFile(t43AuditPath)
	if err != nil {
		t.Fatalf("audit T43.3 belum ada: %v", err)
	}
	for _, phrase := range []string{"results-t37-1t.json", "results-t43-1t.json", "results-smollm2-t43-", "partially comparable", "tidak ada ranking global"} {
		if !strings.Contains(string(t43AuditData), phrase) {
			t.Fatalf("audit T43.3 kehilangan frasa wajib %q", phrase)
		}
	}
}
