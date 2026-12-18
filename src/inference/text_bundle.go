package inference

import (
	"context"
	"fmt"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/observability"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// TextBundleOptions mengontrol pemuatan bundle model teks deklaratif.
type TextBundleOptions struct {
	// TokenizerAlgorithm wajib diisi dan dipilih eksplisit, misalnya
	// data.TokenizerAlgorithmByte atau data.TokenizerAlgorithmBPE. Tidak ada
	// fallback diam-diam antaralgoritme.
	TokenizerAlgorithm string
	// Limits membatasi batch, prompt, dan token baru. Nilai nol memakai
	// default TextLimits; plan Hugging Face dapat menimpa batas token.
	Limits TextLimits
	// Sampling menimpa sampling dari generation_config.json bila non-nil.
	Sampling *generation.SamplingConfig
	// MaxNewTokens menimpa batas token baru dari plan bila positif.
	MaxNewTokens int
	// Quantize mengaktifkan kuantisasi weight-only post-load pada proyektor
	// Linear decoder-only (attention/FFN). Nil berarti tidak ada kuantisasi.
	// Ini adalah kuantisasi in-memory setelah bobot float dimuat; bukan
	// pemuatan artefak terkuantisasi terpisah.
	Quantize *transformer.QuantizedLinearConfig
	// Tracer, bila diisi, merekam span model.load untuk pemuatan bundle
	// dan diteruskan ke TextGenerator untuk span tokenize/prefill/decode.
	Tracer *observability.Tracer
	// BlockAllocator, bila diisi, diteruskan ke TextGenerator sehingga KV
	// cache memakai storage blok tensor T30.2 dari allocator bersama.
	// Nil berarti mode legacy tensor kontinu.
	BlockAllocator *generation.KVBlockAllocator
}

// TextModelBundle adalah model teks yang sudah dimuat beserta generator siap
// pakai. Generator memakai forward inkremental berstate KV transformer
// (T30.1): setiap langkah hanya mengonsumsi token baru, dan
// generation.KVCache dicerminkan dari state yang sama. Batas konteks berasal
// dari max_position_embeddings (dan CachePolicy.Capacity bila lebih kecil).
// CachePolicy dengan evict-oldest ditolak karena posisi absolut tidak dapat
// digeser.
type TextModelBundle struct {
	Generator    *TextGenerator
	Plan         interop.HuggingFacePlan
	Manifest     interop.ModelLoadManifest
	Quantization *transformer.QuantizationReport

	model   *transformer.DecoderOnlyModel
	forward *bundleForward
}

// Close melepas state KV stream terakhir dan bobot model. Close berulang
// aman; bundle tidak boleh dipakai setelah Close.
func (b *TextModelBundle) Close() error {
	if b == nil {
		return nil
	}
	if b.forward != nil {
		b.forward.close()
		b.forward = nil
	}
	if b.model == nil {
		return nil
	}
	model := b.model
	b.model = nil
	return model.Close()
}

// LoadTextModelBundle memuat bundle yang ditulis interop.ExportDecoderOnlyModel
// secara end-to-end: manifest dan plan divalidasi, bobot dimuat ketat, tokenizer
// dibentuk dari aset bundle, dan TextGenerator dikonfigurasi dari
// generation_config.json (sampling, EOS, batas token).
//
// Bundle dengan adapter LoRA ditolak oleh jalur ini karena tidak ada opsi
// injeksi adapter; gunakan interop.LoadModelBundle secara langsung.
func LoadTextModelBundle(ctx context.Context, dir string, opts TextBundleOptions) (bundle *TextModelBundle, err error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if opts.Tracer != nil {
		var span *observability.Span
		ctx, span = opts.Tracer.Start(ctx, observability.StageModelLoad)
		defer func() { span.End(err) }()
	}
	if strings.TrimSpace(dir) == "" {
		return nil, fmt.Errorf("%w: empty model bundle directory", errs.ErrInvalidArgument)
	}
	if strings.TrimSpace(opts.TokenizerAlgorithm) == "" {
		return nil, fmt.Errorf("%w: tokenizer algorithm is required", errs.ErrInvalidArgument)
	}
	manifest, plan, err := interop.ReadModelBundlePlan(dir)
	if err != nil {
		return nil, err
	}
	if !declaresInferenceMode(manifest.InferenceModes, "forward") {
		return nil, fmt.Errorf("%w: bundle does not declare forward inference mode", errs.ErrUnsupportedOperation)
	}
	tokenizerConfig, err := data.FromDirectory(dir)
	if err != nil {
		return nil, err
	}
	if opts.TokenizerAlgorithm != data.TokenizerAlgorithmByte && tokenizerConfig.VocabSize() == 0 {
		return nil, fmt.Errorf("%w: bundle has no tokenizer vocabulary", errs.ErrInvalidArgument)
	}
	tokenizer, err := data.NewTokenizerFromConfig(tokenizerConfig, opts.TokenizerAlgorithm)
	if err != nil {
		return nil, err
	}
	model, _, loadedManifest, err := interop.LoadModelBundle(ctx, dir, nil)
	if err != nil {
		return nil, err
	}
	var quantReport *transformer.QuantizationReport
	if opts.Quantize != nil {
		quantReport, err = transformer.QuantizeDecoderOnlyModel(model, *opts.Quantize)
		if err != nil {
			_ = model.Close()
			return nil, err
		}
	}
	forward := &bundleForward{model: model, maxPositions: plan.MaxPositionEmbeddings}
	generator := &TextGenerator{
		Tokenizer:      tokenizer,
		ForwardFn:      forward.forward,
		Limits:         opts.Limits,
		Tracer:         opts.Tracer,
		BlockAllocator: opts.BlockAllocator,
		cacheLayers:    int(model.ResolvedConfig().Layers),
	}
	if err := generator.ApplyHuggingFacePlan(plan); err != nil {
		_ = model.Close()
		return nil, err
	}
	if opts.MaxNewTokens > 0 {
		generator.Limits.MaxNewTokens = opts.MaxNewTokens
	}
	if opts.Sampling != nil {
		generator.Sampling = *opts.Sampling
	}
	if len(generator.StopTokenIDs) == 0 {
		if id := tokenizerConfig.SpecialTokenID("eos_token"); id >= 0 {
			generator.StopTokenIDs = []int64{id}
		}
	}
	return &TextModelBundle{
		Generator:    generator,
		Plan:         *plan.Clone(),
		Manifest:     *loadedManifest,
		Quantization: quantReport,
		model:        model,
		forward:      forward,
	}, nil
}

func declaresInferenceMode(modes []string, want string) bool {
	for _, mode := range modes {
		if mode == want {
			return true
		}
	}
	return false
}

// bundleForward menjalankan forward inkremental atas token baru dengan
// state KV transformer per stream (T30.1). State direkonstruksi dari
// generation.KVCache yang diberikan Generator bila stream ter-seed prefix,
// dan dicerminkan kembali ke cache yang sama setelah setiap langkah.
// Kebijakan evict-oldest ditolak alih-alih menghasilkan posisi yang salah.
type bundleForward struct {
	mu           sync.Mutex
	model        *transformer.DecoderOnlyModel
	maxPositions int
	cache        *generation.KVCache
	state        *transformer.KVState
	mirrored     int64
	closed       bool
}

func (f *bundleForward) forward(ctx context.Context, inputIDs []int64, cache *generation.KVCache) (*tensor.Tensor, *generation.KVCache, error) {
	if ctx == nil {
		return nil, nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.closed {
		return nil, nil, fmt.Errorf("%w: text bundle is closed", errs.ErrInvalidState)
	}
	if len(inputIDs) == 0 {
		return nil, nil, fmt.Errorf("%w: empty input token ids", errs.ErrInvalidArgument)
	}
	if cache != f.cache {
		if f.state != nil {
			_ = f.state.Close()
			f.state = nil
		}
		f.mirrored = 0
		f.cache = cache
	}
	if cache != nil {
		policy := cache.Policy()
		if policy.Eviction == generation.CacheEvictionOldest {
			return nil, nil, fmt.Errorf("%w: incremental bundle forward cannot honor evict-oldest cache policy", errs.ErrUnsupportedOperation)
		}
		limit := f.maxPositions
		if policy.Capacity > 0 && (limit <= 0 || policy.Capacity < int64(limit)) {
			limit = int(policy.Capacity)
		}
		if limit > 0 && f.stateLen()+int64(len(inputIDs)) > int64(limit) {
			return nil, nil, fmt.Errorf("%w: cached length %d plus input %d exceeds context limit %d", errs.ErrResourceExhausted, f.stateLen(), len(inputIDs), limit)
		}
	}
	if f.state == nil {
		cfg := f.model.ResolvedConfig()
		kvHeads, headDim := kvGeometryOf(cfg)
		state, err := stateFromGenerationCache(cache, int(cfg.Layers), kvHeads, headDim)
		if err != nil {
			return nil, nil, err
		}
		f.state = state
		f.mirrored = state.Len()
	}
	logits, err := forwardBundleModelKV(ctx, f.model, inputIDs, f.state)
	if err != nil {
		return nil, nil, err
	}
	normalized, err := normalizeGenerationLogits(logits)
	if err != nil {
		return nil, nil, err
	}
	if cache != nil {
		mirrored, err := mirrorKVStateToCache(cache, f.state, f.mirrored)
		if err != nil {
			_ = normalized.Close()
			return nil, nil, fmt.Errorf("mirror KV state to generation cache: %w", err)
		}
		f.mirrored = mirrored
	}
	return normalized, nil, nil
}

// close melepas state KV stream terakhir (dipanggil bundle.Close).
func (f *bundleForward) close() {
	if f == nil {
		return
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.closed = true
	if f.state != nil {
		_ = f.state.Close()
		f.state = nil
	}
	f.cache = nil
}

func (f *bundleForward) stateLen() int64 {
	if f == nil || f.state == nil {
		return 0
	}
	return f.state.Len()
}

// forwardBundleModelKV menjalankan satu langkah inkremental model bundle.
// Tensor logits yang dikembalikan adalah salinan milik pemanggil.
func forwardBundleModelKV(ctx context.Context, model *transformer.DecoderOnlyModel, inputIDs []int64, state *transformer.KVState) (*tensor.Tensor, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	step, err := acquireInferenceStep()
	if err != nil {
		return nil, err
	}
	defer releaseInferenceStep(step)
	// Context borrowed-leaves (inferensi, TASK_48 T48.4): parameter
	// model stabil selama generasi dan forward diserialkan bundleForward,
	// sehingga leaf parameter menahan storage tanpa menyalin seluruh
	// bobot per langkah; Linear/TokenEmbedding memakai jalur cepatnya
	// pada mode ini. Registry komputasi context dilepas setelah langkah;
	// step didaur ulang (registrasi sekali, buffer aktivasi lewat
	// memory.Pool) dengan node dilepas via Reset.
	nnContext, err := nn.NewContextWithBorrowedLeaves(step.tape)
	if err != nil {
		return nil, err
	}
	defer nnContext.ReleaseComputeRegistry()
	if err := nnContext.SetAllocator(step.pool); err != nil {
		return nil, err
	}
	tokens, err := tensor.From(inputIDs, 1, int64(len(inputIDs)))
	if err != nil {
		return nil, err
	}
	input, err := step.tape.NewVariable(tokens, false)
	_ = tokens.Close()
	if err != nil {
		return nil, err
	}
	out, err := model.ForwardWithKV(nnContext, input, state)
	if err != nil {
		return nil, err
	}
	return out.Value()
}
