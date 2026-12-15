package inference

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
)

func TestBuildQuantizedCompatibilityManifest(t *testing.T) {
	manifest, err := BuildQuantizedCompatibilityManifest("")
	if err != nil {
		t.Fatalf("BuildQuantizedCompatibilityManifest: %v", err)
	}
	if err := manifest.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
	wantPlatform := runtime.GOOS + "/" + runtime.GOARCH
	if manifest.Platform != wantPlatform {
		t.Fatalf("platform = %q, want %q", manifest.Platform, wantPlatform)
	}
	if manifest.SchemaVersion != QuantizedCompatibilityManifestVersion {
		t.Fatalf("schema version = %d", manifest.SchemaVersion)
	}

	find := func(format, arch, quant string) *QuantizedCompatibilityEntry {
		for i := range manifest.Entries {
			e := &manifest.Entries[i]
			if e.Format == format && e.Architecture == arch && e.QuantType == quant {
				return e
			}
		}
		return nil
	}

	gguf := find("gguf", "llama", "Q4_0")
	if gguf == nil {
		t.Fatal("missing gguf llama Q4_0 entry")
	}
	if !gguf.Levels.ArtifactReadable || !gguf.Levels.ArchitectureMappable || !gguf.Levels.Executable {
		t.Fatalf("gguf entry levels = %+v", gguf.Levels)
	}
	if gguf.Levels.ParityVerified {
		t.Fatal("gguf parity must not be claimed against external frameworks")
	}
	if gguf.Levels.TrainingCompatible {
		t.Fatal("training-compatible must not be claimed for inference runtime")
	}

	// Q6_K (TASK_36 T36.1): entri hanya untuk tipe terpilih, executable
	// lewat jalur dekuantisasi referensi, tanpa klaim parity.
	q6k := find("gguf", "llama", "Q6_K")
	if q6k == nil {
		t.Fatal("missing gguf llama Q6_K entry")
	}
	if !q6k.Levels.Executable || q6k.Levels.ParityVerified {
		t.Fatalf("q6k levels = %+v, want executable without parity claim", q6k.Levels)
	}

	mmi := find("onnx-qoperator", "graph-subset", "int8-matmul-integer")
	if mmi == nil {
		t.Fatal("missing onnx MatMulInteger entry")
	}
	if !mmi.Levels.ParityVerified || len(mmi.Evidence) == 0 || mmi.Reference == "" {
		t.Fatalf("onnx entry must carry parity evidence + pinned reference: %+v", mmi)
	}

	joinedUnsupported := strings.Join(manifest.Unsupported, "\n")
	for _, want := range []string{"Q4_K", "int4", "training-compatible"} {
		if !strings.Contains(joinedUnsupported, want) {
			t.Fatalf("unsupported list missing %q: %v", want, manifest.Unsupported)
		}
	}
	if strings.Contains(joinedUnsupported, "Q6_K: size-registered") {
		t.Fatalf("Q6_K must no longer be listed as size-only: %v", manifest.Unsupported)
	}

	// BF16 (TASK_39 T39.1): tipe GGML distinct yang terdekode lewat
	// jalur referensi dense; executable tanpa klaim parity, dan bukan
	// target packed (dibuktikan TestGGUFLoadBF16ReferenceForward).
	bf16 := find("gguf", "llama", "BF16")
	if bf16 == nil {
		t.Fatal("missing gguf llama BF16 entry")
	}
	if !bf16.Levels.Executable || bf16.Levels.ParityVerified {
		t.Fatalf("bf16 levels = %+v, want executable without parity claim", bf16.Levels)
	}
}

func TestQuantizedCompatibilityManifestDeterministicAndTamper(t *testing.T) {
	first, err := BuildQuantizedCompatibilityManifest("linux/amd64")
	if err != nil {
		t.Fatalf("build first: %v", err)
	}
	second, err := BuildQuantizedCompatibilityManifest("linux/amd64")
	if err != nil {
		t.Fatalf("build second: %v", err)
	}
	b1, err := first.MarshalJSON()
	if err != nil {
		t.Fatalf("MarshalJSON first: %v", err)
	}
	b2, err := second.MarshalJSON()
	if err != nil {
		t.Fatalf("MarshalJSON second: %v", err)
	}
	if !bytes.Equal(b1, b2) {
		t.Fatal("manifest JSON is not deterministic")
	}

	// Klaim parity tanpa evidence harus ditolak validasi.
	tampered := first
	tampered.Entries = append([]QuantizedCompatibilityEntry(nil), first.Entries...)
	for i := range tampered.Entries {
		if tampered.Entries[i].Format == "gguf" {
			tampered.Entries[i].Levels.ParityVerified = true
			tampered.Entries[i].Evidence = nil
			break
		}
	}
	if err := tampered.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("tampered parity claim: got %v, want ErrInvalidArgument", err)
	}
}

func TestGGUFLoadGenerateMetrics(t *testing.T) {
	// Harness metrik T14.7: laporkan load time, tokens/sec, heap, dan byte
	// payload secara terpisah. Nilai absolut bergantung host dan hanya
	// dicatat; asersi hanya pada kewajaran (positif dan terbatas).
	data := buildMinimalGGUF(t)
	dir := t.TempDir()
	path := filepath.Join(dir, "model.gguf")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatalf("write GGUF: %v", err)
	}
	fileInfo, err := os.Stat(path)
	if err != nil {
		t.Fatalf("stat GGUF: %v", err)
	}

	file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUFFile: %v", err)
	}
	defer file.Close()

	var payloadBytes int64
	tensorInfos := make([]TensorInfo, 0, len(file.TensorNames()))
	for _, name := range file.TensorNames() {
		info, ok := file.Tensor(name)
		if !ok {
			t.Fatalf("tensor %q not found", name)
		}
		payloadBytes += info.ByteSize
		dims := make([]int64, len(info.Dimensions))
		for i, d := range info.Dimensions {
			dims[i] = int64(d)
		}
		tensorInfos = append(tensorInfos, TensorInfo{Name: info.Name, DType: "F32", Dimensions: dims, ByteSize: info.ByteSize, QuantType: "none"})
	}

	var before runtime.MemStats
	runtime.ReadMemStats(&before)
	loadStart := time.Now()
	art := &ModelArtifact{Format: ModelFormatGGUF, Path: path, TensorInfos: tensorInfos}
	loader, err := NewGGUFModelLoader(art, file, LoadOptions{DType: "F32"})
	if err != nil {
		t.Fatalf("NewGGUFModelLoader: %v", err)
	}
	model, err := loader.Load(context.Background())
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	loadElapsed := time.Since(loadStart)
	var afterLoad runtime.MemStats
	runtime.ReadMemStats(&afterLoad)
	loadAlloc := int64(afterLoad.TotalAlloc - before.TotalAlloc)
	defer model.Close(context.Background())

	gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
		Limits:   TextLimits{MaxBatchSize: 1, MaxPromptTokens: 16, MaxNewTokens: 4, MaxTotalTokens: 32},
		Sampling: defaultSampling(),
	})
	if err != nil {
		t.Fatalf("NewGGUFGenerator: %v", err)
	}
	genStart := time.Now()
	result, err := gen.GenerateIDs(context.Background(), []int64{0, 1, 2})
	if err != nil {
		t.Fatalf("GenerateIDs: %v", err)
	}
	genElapsed := time.Since(genStart)
	var afterGen runtime.MemStats
	runtime.ReadMemStats(&afterGen)
	genAlloc := int64(afterGen.TotalAlloc - afterLoad.TotalAlloc)

	tokensPerSec := 0.0
	if genElapsed > 0 {
		tokensPerSec = float64(len(result.GeneratedIDs)) / genElapsed.Seconds()
	}
	t.Logf("METRIC load_time=%v", loadElapsed)
	t.Logf("METRIC load_total_alloc_bytes=%d", loadAlloc)
	t.Logf("METRIC generate_elapsed=%v generated_tokens=%d tokens_per_sec=%.2f", genElapsed, len(result.GeneratedIDs), tokensPerSec)
	t.Logf("METRIC generate_total_alloc_bytes=%d", genAlloc)
	t.Logf("METRIC gguf_file_bytes=%d tensor_payload_bytes=%d", fileInfo.Size(), payloadBytes)
	t.Logf("METRIC platform=%s/%s", runtime.GOOS, runtime.GOARCH)

	// loadElapsed, genElapsed, dan tokensPerSec hanya metrik informasional:
	// pada resolusi clock yang kasar (mis. runner Windows) operasi yang sangat
	// cepat dapat terukur 0, sehingga positivity-nya tidak dijadikan assertion
	// yang flaky. Invariant yang diuji adalah generation benar-benar
	// menghasilkan token dan payload tensor berada dalam batas berkas.
	if len(result.GeneratedIDs) == 0 {
		t.Fatal("expected generated tokens")
	}
	if payloadBytes <= 0 || payloadBytes > fileInfo.Size() {
		t.Fatalf("payload bytes %d out of range for file size %d", payloadBytes, fileInfo.Size())
	}
}
