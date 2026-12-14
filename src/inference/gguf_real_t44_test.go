package inference

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io"
	"os"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
)

// Pin GGUF nyata untuk TASK_44 T44.3: bartowski/SmolLM2-135M-Instruct-GGUF
// pada revisi 09816acd5d99df7be770d85ea30822623dab342c, file Q6_K.
// Repo komunitas (kuantisasi dari HuggingFaceTB/SmolLM2-135M-Instruct
// pada revisi 83212e1e... yang sama dengan lane SafeTensors); bukan
// artefak resmi HuggingFaceTB. Digest file diverifikasi sebelum parse.
const (
	t44GGUFRevision  = "09816acd5d99df7be770d85ea30822623dab342c"
	t44GGUFSha256Hex = "012e83bc3f8ae14bdead7abdd577bdb0b8ad5a3a913ac1a843a6a3a8d7d5d8a5"
)

// TestGGUFRealCheckpointTiedRejectionT44 adalah karakterisasi batas loader
// GGUF saat ini pada berkas tied-embedding nyata (TASK_44 T44.3): file
// llama.cpp yang sah ini memiliki 272 tensor (30 layer × 9 + global
// token_embd/output_norm, tanpa output.weight terpisah karena embeddings
// tertambat), sedangkan validateTensors mensyaratkan 9×layers+3 tensor
// dengan nama global termasuk output.weight. Test ini mengunci penolakan
// tersebut secara eksplisit; ketika dukungan tied-embedding ditambahkan
// loader, test ini wajib gagal dan diubah menjadi harness timing.
//
// Env-gated lewat GOTORCH_SMOLLM2_GGUF_PATH.
func TestGGUFRealCheckpointTiedRejectionT44(t *testing.T) {
	path := os.Getenv("GOTORCH_SMOLLM2_GGUF_PATH")
	if path == "" {
		t.Skip("GOTORCH_SMOLLM2_GGUF_PATH not set; real GGUF checkpoint characterization skipped")
	}
	fh, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	digest := sha256.New()
	if _, err := io.Copy(digest, fh); err != nil {
		_ = fh.Close()
		t.Fatal(err)
	}
	_ = fh.Close()
	if got := hex.EncodeToString(digest.Sum(nil)); got != t44GGUFSha256Hex {
		t.Fatalf("gguf sha256 = %s, want pinned %s (revision %s)", got, t44GGUFSha256Hex, t44GGUFRevision)
	}

	file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUFFile: %v", err)
	}
	t.Cleanup(func() { _ = file.Close() })
	if n := len(file.TensorNames()); n != 272 {
		t.Fatalf("tensor count = %d, want 272 pinned artifact", n)
	}
	if _, ok := file.Tensor("output.weight"); ok {
		t.Fatal("pinned artifact unexpectedly contains output.weight; tied-embedding premise changed")
	}

	tensorInfos := make([]TensorInfo, 0, len(file.TensorNames()))
	for _, name := range file.TensorNames() {
		info, ok := file.Tensor(name)
		if !ok {
			t.Fatalf("tensor %q not found", name)
		}
		dims := make([]int64, len(info.Dimensions))
		for i, d := range info.Dimensions {
			dims[i] = int64(d)
		}
		tensorInfos = append(tensorInfos, TensorInfo{Name: info.Name, DType: "F32", Dimensions: dims, ByteSize: info.ByteSize, QuantType: info.Type.String()})
	}
	art := &ModelArtifact{Format: ModelFormatGGUF, Path: path, TensorInfos: tensorInfos}
	loader, err := NewGGUFModelLoader(art, file, LoadOptions{DType: "F32", PackedWeights: true})
	if err != nil {
		t.Fatalf("NewGGUFModelLoader: %v", err)
	}
	_, err = loader.Load(context.Background())
	if err == nil {
		t.Fatal("expected tied-embedding GGUF load rejection, got success; convert this characterization into a timing harness")
	}
	if !errors.Is(err, errs.ErrMissingWeights) {
		t.Fatalf("load error = %v, want ErrMissingWeights", err)
	}
	if !strings.Contains(err.Error(), "9 tensors per layer plus 3 global tensors") {
		t.Fatalf("load error = %v, want tensor-count precondition", err)
	}
	t.Logf("T44GGUF tied-embedding rejection confirmed: %v", err)
}
