// Package inference menyediakan runtime model untuk artefak terkuantisasi
// (GGUF dan ONNX terbatas) dalam TASK_14. File ini mendefinisikan
// kompatibilitas batching untuk generation GGUF (T14.6): keputusan
// eksplisit per model, dtype komputasi, tipe kuantisasi, panjang sequence,
// dan layout cache sebelum satu batch diterima.
//
// Batching yang didukung adalah eksekusi sekuensial satu sequence per
// stream dengan forward inkremental berstate KV (T30.1; model
// non-inkremental memakai fallback full-recompute eksplisit). Ini bukan
// tensor batching terpadu (tanpa padding batched forward), dan dinyatakan
// apa adanya dalam laporan kompatibilitas.
package inference

import (
	"context"
	"fmt"
	"math"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/interop"
)

// CacheLayout mengidentifikasi strategi state yang dipakai forward batch.
type CacheLayout string

const (
	// CacheLayoutFullRecompute menjalankan ulang seluruh history token
	// pada setiap langkah decode. Layout referensi ini dipakai jalur
	// fallback untuk LoadedModel non-inkremental.
	CacheLayoutFullRecompute CacheLayout = "full-recompute"
	// CacheLayoutKVCache adalah layout KV cache inkremental (T30.1):
	// setiap langkah hanya mengonsumsi token baru melawan state KV.
	CacheLayoutKVCache CacheLayout = "kv-cache"
)

// BatchCompatibilityInput adalah permintaan evaluasi kompatibilitas batch.
type BatchCompatibilityInput struct {
	// BatchSize adalah jumlah sequence dalam batch.
	BatchSize int
	// MaxBatchSize adalah batas atas batch yang diizinkan pemanggil
	// (dari TextLimits.MaxBatchSize).
	MaxBatchSize int
	// PromptLengths adalah panjang prompt tiap sequence; bila kosong,
	// panjang prompt dianggap 0 untuk aturan sequence.
	PromptLengths []int64
	// MaxNewTokens adalah token baru maksimum per sequence.
	MaxNewTokens int
	// CachePolicy adalah kebijakan KV cache yang diminta.
	CachePolicy generation.CachePolicy
	// CacheLayout adalah layout cache yang diminta; kosong berarti
	// CacheLayoutKVCache.
	CacheLayout CacheLayout
}

// BatchCompatibilityReport adalah hasil evaluasi: kompatibel atau daftar
// alasan penolakan per dimensi (model, dtype, kuantisasi, sequence, cache).
type BatchCompatibilityReport struct {
	Compatible    bool     `json:"compatible"`
	Reasons       []string `json:"reasons,omitempty"`
	BatchSize     int      `json:"batch_size"`
	MaxBatchSize  int      `json:"max_batch_size"`
	DType         string   `json:"dtype"`
	QuantType     string   `json:"quant_type"`
	CacheLayout   string   `json:"cache_layout"`
	MaxSequence   int64    `json:"max_sequence_length"`
	ContextLimit  int64    `json:"context_limit,omitempty"`
	ExecutionMode string   `json:"execution_mode"`
}

// batchCompatibleQuantTypes membangun himpunan tipe kuantisasi yang dapat
// didekode executions GGUF dari registry GGML paket interop.
func batchCompatibleQuantTypes() map[string]struct{} {
	set := make(map[string]struct{}, len(interop.GGMLTypes())+1)
	set["NONE"] = struct{}{}
	for _, typ := range interop.GGMLTypes() {
		set[strings.ToUpper(typ.String())] = struct{}{}
	}
	return set
}

func normalizeBatchDType(raw string) string {
	switch strings.ToUpper(strings.TrimSpace(raw)) {
	case "":
		return "F32"
	default:
		return strings.ToUpper(strings.TrimSpace(raw))
	}
}

func normalizeBatchQuantType(raw string) string {
	switch strings.ToUpper(strings.TrimSpace(raw)) {
	case "":
		return "NONE"
	default:
		return strings.ToUpper(strings.TrimSpace(raw))
	}
}

func batchDTypeSupported(dt string) bool {
	switch dt {
	case "F32", "FLOAT32", "F64", "FLOAT64":
		return true
	}
	return false
}

// EvaluateBatchCompatibility mengevaluasi apakah satu batch dapat dijalankan
// pada model yang dideskripsikan. Request yang tidak valid (deskriptor nil,
// ukuran batch negatif, atau panjang prompt tidak cocok) mengembalikan
// error; kombinasi yang valid secara struktural tetapi tidak didukung
// dilaporkan sebagai Compatible=false beserta alasannya.
func EvaluateBatchCompatibility(desc *ModelDescriptor, in BatchCompatibilityInput) (BatchCompatibilityReport, error) {
	if desc == nil {
		return BatchCompatibilityReport{}, fmt.Errorf("%w: nil model descriptor", errs.ErrInvalidArgument)
	}
	if in.BatchSize < 1 {
		return BatchCompatibilityReport{}, fmt.Errorf("%w: batch size must be positive, got %d", errs.ErrInvalidArgument, in.BatchSize)
	}
	if in.MaxBatchSize < 1 {
		return BatchCompatibilityReport{}, fmt.Errorf("%w: max batch size must be positive, got %d", errs.ErrInvalidArgument, in.MaxBatchSize)
	}
	if in.MaxNewTokens < 0 {
		return BatchCompatibilityReport{}, fmt.Errorf("%w: max new tokens must not be negative, got %d", errs.ErrInvalidArgument, in.MaxNewTokens)
	}
	if len(in.PromptLengths) > 0 && len(in.PromptLengths) != in.BatchSize {
		return BatchCompatibilityReport{}, fmt.Errorf("%w: prompt lengths count %d does not match batch size %d", errs.ErrInvalidArgument, len(in.PromptLengths), in.BatchSize)
	}
	var maxPrompt int64
	for _, length := range in.PromptLengths {
		if length < 0 {
			return BatchCompatibilityReport{}, fmt.Errorf("%w: prompt length must not be negative, got %d", errs.ErrInvalidArgument, length)
		}
		if length > maxPrompt {
			maxPrompt = length
		}
	}
	if err := in.CachePolicy.Validate(); err != nil {
		return BatchCompatibilityReport{}, err
	}

	report := BatchCompatibilityReport{
		BatchSize:    in.BatchSize,
		MaxBatchSize: in.MaxBatchSize,
		DType:        normalizeBatchDType(desc.DType),
		QuantType:    normalizeBatchQuantType(desc.QuantType),
	}
	layout := in.CacheLayout
	if layout == "" {
		layout = CacheLayoutKVCache
	}
	report.CacheLayout = string(layout)
	// Penjumlahan jenuh: maxPrompt + MaxNewTokens dapat overflow int64
	// dan wrap negatif, yang akan membuat kedua perbandingan batas di
	// bawah false dan laporan kompatibel untuk request mustahil.
	report.MaxSequence = maxPrompt + int64(in.MaxNewTokens)
	if in.MaxNewTokens > 0 && report.MaxSequence < maxPrompt {
		report.MaxSequence = math.MaxInt64
	}
	report.ContextLimit = descContextLimit(desc)

	var reasons []string
	// Dimensi model.
	if desc.Kind != "" && desc.Kind != "decoder-only" {
		reasons = append(reasons, fmt.Sprintf("model kind %q is not decoder-only", desc.Kind))
	}
	// Dimensi batch.
	if in.BatchSize > in.MaxBatchSize {
		reasons = append(reasons, fmt.Sprintf("batch size %d exceeds max batch size %d", in.BatchSize, in.MaxBatchSize))
	}
	// Dimensi dtype komputasi.
	if !batchDTypeSupported(report.DType) {
		reasons = append(reasons, fmt.Sprintf("compute dtype %q is not supported (want float32/float64)", desc.DType))
	}
	// Dimensi kuantisasi.
	if _, ok := batchCompatibleQuantTypes()[report.QuantType]; !ok {
		reasons = append(reasons, fmt.Sprintf("quantization type %q is not decodable by the GGML registry subset", desc.QuantType))
	}
	// Dimensi sequence length terhadap batas konteks model.
	if report.ContextLimit > 0 && report.MaxSequence > report.ContextLimit {
		reasons = append(reasons, fmt.Sprintf("sequence length %d exceeds model context limit %d", report.MaxSequence, report.ContextLimit))
	}
	// Dimensi layout cache dan kebijakan cache.
	switch layout {
	case CacheLayoutFullRecompute:
	case CacheLayoutKVCache:
	default:
		reasons = append(reasons, fmt.Sprintf("unknown cache layout %q", string(layout)))
	}
	if in.CachePolicy.Eviction == generation.CacheEvictionOldest {
		reasons = append(reasons, "evict-oldest cache policy cannot be honored by incremental KV forward (absolute positions and cache mirror would shift)")
	}
	if in.CachePolicy.Capacity > 0 && report.MaxSequence > in.CachePolicy.Capacity {
		reasons = append(reasons, fmt.Sprintf("sequence length %d exceeds cache capacity %d", report.MaxSequence, in.CachePolicy.Capacity))
	}

	report.Reasons = reasons
	report.Compatible = len(reasons) == 0
	if report.Compatible {
		if layout == CacheLayoutKVCache {
			report.ExecutionMode = "sequential-incremental"
		} else {
			report.ExecutionMode = "sequential-full-recompute"
		}
	} else {
		report.ExecutionMode = "rejected"
	}
	return report, nil
}

// descContextLimit mengembalikan batas konteks efektif deskriptor: nilai
// positif terkecil dari MaxPositionEmbeddings dan ContextLimit, atau 0 bila
// tidak dinyatakan.
func descContextLimit(desc *ModelDescriptor) int64 {
	if desc == nil {
		return 0
	}
	best := int64(0)
	for _, v := range []int64{desc.MaxPositionEmbeddings, desc.ContextLimit} {
		if v > 0 && (best == 0 || v < best) {
			best = v
		}
	}
	return best
}

// BatchCompatibility mengevaluasi kompatibilitas batch untuk generator ini
// dengan konfigurasi sampling/cache yang terpasang.
func (g *GGUFGenerator) BatchCompatibility(batchSize int, promptLengths []int64, maxNewTokens int) (BatchCompatibilityReport, error) {
	if g == nil || g.model == nil {
		return BatchCompatibilityReport{}, fmt.Errorf("%w: model is not initialized", errs.ErrInvalidArgument)
	}
	limits := g.limits.withDefaults()
	effectiveMaxNew := maxNewTokens
	if effectiveMaxNew <= 0 {
		effectiveMaxNew = g.maxNewTokens
	}
	if effectiveMaxNew <= 0 {
		effectiveMaxNew = limits.MaxNewTokens
	}
	return EvaluateBatchCompatibility(g.model.Descriptor(), BatchCompatibilityInput{
		BatchSize:     batchSize,
		MaxBatchSize:  limits.MaxBatchSize,
		PromptLengths: promptLengths,
		MaxNewTokens:  effectiveMaxNew,
		CachePolicy:   g.cachePolicy,
		CacheLayout:   CacheLayoutKVCache,
	})
}

// GenerateBatch menghasilkan teks untuk beberapa prompt secara sekuensial
// setelah kompatibilitas batch diverifikasi. Setiap prompt dijalankan
// sebagai stream independen (inkremental per stream untuk model loader;
// fallback full-recompute untuk model non-inkremental); tidak ada forward
// batched.
func (g *GGUFGenerator) GenerateBatch(ctx context.Context, prompts []string) ([]*TextResult, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if g.tokenizer == nil {
		return nil, fmt.Errorf("%w: tokenizer is required for text prompt generation", errs.ErrInvalidArgument)
	}
	if len(prompts) == 0 {
		return nil, fmt.Errorf("%w: batch must not be empty", errs.ErrInvalidArgument)
	}
	promptIDs := make([][]int64, 0, len(prompts))
	for _, prompt := range prompts {
		enc, err := g.tokenizer.Encode(ctx, prompt)
		if err != nil {
			return nil, fmt.Errorf("encode prompt: %w", err)
		}
		ids := enc.IDs()
		promptIDs = append(promptIDs, ids)
	}
	return g.GenerateBatchIDs(ctx, promptIDs)
}

// GenerateBatchIDs menghasilkan teks untuk beberapa daftar ID token secara
// sekuensial setelah kompatibilitas batch diverifikasi.
func (g *GGUFGenerator) GenerateBatchIDs(ctx context.Context, promptsIDs [][]int64) ([]*TextResult, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if len(promptsIDs) == 0 {
		return nil, fmt.Errorf("%w: batch must not be empty", errs.ErrInvalidArgument)
	}
	lengths := make([]int64, 0, len(promptsIDs))
	for i, ids := range promptsIDs {
		if len(ids) == 0 {
			return nil, fmt.Errorf("%w: batch prompt %d must not be empty", errs.ErrInvalidArgument, i)
		}
		lengths = append(lengths, int64(len(ids)))
	}
	report, err := g.BatchCompatibility(len(promptsIDs), lengths, 0)
	if err != nil {
		return nil, err
	}
	if !report.Compatible {
		return nil, fmt.Errorf("%w: batch is incompatible: %s", errs.ErrUnsupportedOperation, strings.Join(report.Reasons, "; "))
	}
	results := make([]*TextResult, 0, len(promptsIDs))
	for _, ids := range promptsIDs {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		result, err := g.GenerateIDs(ctx, ids)
		if err != nil {
			return nil, err
		}
		results = append(results, result)
	}
	return results, nil
}
