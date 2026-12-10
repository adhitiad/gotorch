// Package inference menyediakan runtime model untuk artefak terkuantisasi
// (GGUF dan ONNX terbatas) dalam TASK_14. File ini mengimplementasikan
// T14.4 (architecture assembly dan tokenizer binding untuk GGUF): pemetaan
// metadata GGUF ke ModelDescriptor, binding tensor bernama ke parameter
// modul GoTorch, konstruksi LoadedModel dari artefak GGUF, dan Forward()
// yang dieksekusi melalui transformer.DecoderOnlyModel + nn backend.
//
// Parser GGUF (src/interop/gguf.go) mengembalikan ModelArtifact; loader di
// sini mengambil ModelArtifact, memvalidasi arsitektur dan dimensi, lalu
// menghasilkan LoadedModel yang dapat dieksekusi melalui ModelSession.
//
// Kode ini Pure Go dan tidak memanggil Python, CGo, atau runtime eksternal
// apa pun.
package inference

import (
	"context"
	"fmt"
	"math/rand"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/observability"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// ggufMetadataKey adalah kunci metadata GGUF yang dikenal untuk familie
// model decoder-only (llama/mistral/qwen2-style).
const (
	ggufKeyArchitecture    = "general.architecture"
	ggufKeyVocabSize       = "llama.vocab_size"
	ggufKeyEmbeddingLength = "llama.embedding_length"
	ggufKeyBlockCount      = "llama.block_count"
	ggufKeyHeadCount       = "llama.attention.head_count"
	ggufKeyHeadCountKV     = "llama.attention.head_count_kv"
	ggufKeyContextLength   = "llama.context_length"
	ggufKeyRopeTheta       = "llama.rope.theta"
	ggufKeyRopeDim         = "llama.rope.dimension_count"
	ggufKeyBosTokenId      = "tokenizer.ggml.bos_token_id"
	ggufKeyEosTokenId      = "tokenizer.ggml.eos_token_id"
	ggufKeyUnknownTokenId  = "tokenizer.ggml.unknown_token_id"
	ggufKeyPaddingTokenId  = "tokenizer.ggml.padding_token_id"
	ggufKeyTokenizerModel  = "tokenizer.ggml.model"
	ggufKeyTokenList       = "tokenizer.ggml.tokens"
	ggufKeyTokenScores     = "tokenizer.ggml.scores"
	ggufKeyTokenMerges     = "tokenizer.ggml.merges"
)

// ggufArchitectureSet adalah himpunan arsitektur GGUF yang didukung subset
// awal TASK_14. Setiap entri memetakan nama arsitektur GGUF ke deskriptor
// GoTorch dan algoritme tokenizer default.
var ggufArchitectureSet = map[string]ggufArchInfo{
	"llama": {
		descriptorID:      "decoder-only",
		descriptorVersion: 1,
		kind:              "decoder-only",
		format:            ModelFormatGGUF,
		norm:              "rms",
		feedForward:       "swiglu",
		position:          "rope",
		tokenizer:         "bpe",
		lmHead:            true,
		tiedWeights:       false,
	},
	"mistral": {
		descriptorID:      "decoder-only",
		descriptorVersion: 1,
		kind:              "decoder-only",
		format:            ModelFormatGGUF,
		norm:              "rms",
		feedForward:       "swiglu",
		position:          "rope",
		tokenizer:         "bpe",
		lmHead:            true,
		tiedWeights:       false,
	},
	"qwen2": {
		descriptorID:      "decoder-only",
		descriptorVersion: 1,
		kind:              "decoder-only",
		format:            ModelFormatGGUF,
		norm:              "rms",
		feedForward:       "swiglu",
		position:          "rope",
		tokenizer:         "bpe",
		lmHead:            true,
		tiedWeights:       false,
		attentionBias:     true,
	},
}

// ggufArchInfo menyimpan pemetaan arsitektur GGUF ke ModelDescriptor.
type ggufArchInfo struct {
	descriptorID      string
	descriptorVersion int
	kind              string
	format            ModelFormat
	norm              string
	feedForward       string
	position          string
	tokenizer         string
	lmHead            bool
	tiedWeights       bool
	// attentionBias menyatakan file arsitektur ini membawa bias q/k/v
	// (Qwen2); arsitektur lain bias-free.
	attentionBias bool
}

// zeroRandSource adalah sumber rand splitmix64 ber(counter) untuk
// konstruksi model GGUF: tarikan murah tanpa logika rejection ziggurat
// pada undian konstan. Nilai-nilai ini tidak pernah bertahan ke
// inference karena seluruh parameter ditimpa dari berkas dan
// kelengkapannya diverifikasi.
type zeroRandSource struct {
	state uint64
}

func (s *zeroRandSource) Int63() int64 {
	s.state += 0x9E3779B97F4A7C15
	z := s.state
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ^ (z >> 27)) * 0x94D049BB133111EB
	return int64((z ^ (z >> 31)) >> 1)
}

func (s *zeroRandSource) Uint64() uint64 { return uint64(s.Int63())<<1 | 1 }

func (s *zeroRandSource) Seed(seed int64) { s.state = uint64(seed) }

// GGUFModelLoader membangun LoadedModel dari ModelArtifact GGUF. Loader
// memvalidasi metadata, dimensi, dan tipe tensor sebelum alokasi model.
type GGUFModelLoader struct {
	artifact *ModelArtifact
	file     *interop.GGUFFile
	options  LoadOptions
}

// LoadGGUFModelReadOnly membuka file GGUF melalui storage read-only (mmap bila
// diminta/tersedia, fallback ReaderAt file) lalu memuat model. Kepemilikan
// storage/residency dilekatkan ke LoadedModel dan dilepas saat Close.
// Dengan tracer terpasang, span model.load fungsi ini membungkus parse
// berkas, dan GGUFModelLoader.Load mencatat sub-span model.load untuk
// pembangunan/bind model di dalamnya.
func LoadGGUFModelReadOnly(ctx context.Context, artifact *ModelArtifact, path string, limits interop.GGUFLimits, opts LoadOptions, preferMmap bool) (result LoadedModel, err error) {
	if opts.Tracer != nil {
		var span *observability.Span
		ctx, span = opts.Tracer.Start(ctx, observability.StageModelLoad)
		defer func() { span.End(err) }()
	}
	file, residency, err := interop.ParseGGUFFileReadOnly(ctx, path, limits, preferMmap)
	if err != nil {
		return nil, err
	}
	loader, err := NewGGUFModelLoader(artifact, file, opts)
	if err != nil {
		_ = file.Close()
		_ = residency.Close()
		return nil, err
	}
	loaded, err := loader.Load(ctx)
	if err != nil {
		_ = file.Close()
		_ = residency.Close()
		return nil, err
	}
	m, ok := loaded.(*ggufLoadedModel)
	if !ok {
		_ = loaded.Close(ctx)
		_ = file.Close()
		_ = residency.Close()
		return nil, fmt.Errorf("%w: unexpected GGUF loaded model type", errs.ErrInvalidState)
	}
	m.residency = residency
	return m, nil
}

// NewGGUFModelLoader membuat loader untuk artefak GGUF. Artefak harus sudah
// divalidasi dan berformat GGUF.
func NewGGUFModelLoader(artifact *ModelArtifact, file *interop.GGUFFile, opts LoadOptions) (*GGUFModelLoader, error) {
	if artifact == nil {
		return nil, fmt.Errorf("%w: nil model artifact", errs.ErrInvalidArgument)
	}
	if file == nil {
		return nil, fmt.Errorf("%w: nil GGUF file", errs.ErrInvalidArgument)
	}
	if artifact.Format != ModelFormatGGUF {
		return nil, fmt.Errorf("%w: artifact format %q is not GGUF", errs.ErrInvalidArgument, artifact.Format)
	}
	return &GGUFModelLoader{artifact: artifact, file: file, options: opts}, nil
}

// Load membangun ModelDescriptor, memvalidasi tensor, menyusun
// transformer.DecoderOnlyModel, mengikat bobot GGUF ke parameter model, dan
// menghasilkan LoadedModel yang dapat dieksekusi. Model yang dihasilkan
// menutup sumber daya GGUF melalui Close.
func (l *GGUFModelLoader) Load(ctx context.Context) (result LoadedModel, err error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if l.options.Tracer != nil {
		var span *observability.Span
		ctx, span = l.options.Tracer.Start(ctx, observability.StageModelLoad)
		defer func() { span.End(err) }()
	}
	mat := l.options.Materialization
	if mat == "" {
		mat = MaterializeEager
	}
	switch mat {
	case MaterializeEager, MaterializeLazy:
	default:
		return nil, fmt.Errorf("%w: unsupported materialization policy %q", errs.ErrInvalidArgument, mat)
	}
	if (l.options.PackedWeights || l.options.DirectWeights) && mat == MaterializeLazy {
		return nil, fmt.Errorf("%w: packed/direct GGUF binding requires eager materialization", errs.ErrUnsupportedOperation)
	}
	prefetch := l.options.Prefetch
	if prefetch == "" {
		prefetch = PrefetchNone
	}
	switch prefetch {
	case PrefetchNone, PrefetchSequential:
	default:
		return nil, fmt.Errorf("%w: unsupported prefetch policy %q", errs.ErrInvalidArgument, prefetch)
	}
	desc, err := l.buildDescriptor()
	if err != nil {
		return nil, err
	}
	if err := desc.Validate(); err != nil {
		return nil, err
	}
	if err := l.validateTensors(desc); err != nil {
		return nil, err
	}

	// Resolusi deskriptor arsitektur GoTorch dari registry transformer.
	archDesc, ok := transformer.LookupArchitecture(desc.ID, desc.Version)
	if !ok || archDesc.Kind != transformer.ArchitectureKindDecoderOnly {
		return nil, fmt.Errorf("%w: architecture descriptor %q is not a registered decoder-only descriptor", errs.ErrUnsupportedArchitecture, desc.ID)
	}

	// Bangun ModelConfig dari metadata GGUF.
	targetDType := dtype.Float32
	switch strings.ToUpper(desc.DType) {
	case "F32", "FLOAT32":
		targetDType = dtype.Float32
	case "F64", "FLOAT64":
		targetDType = dtype.Float64
	default:
		return nil, fmt.Errorf("%w: model dtype %q is not supported (float32/float64 only)", errs.ErrUnsupportedDType, desc.DType)
	}

	// Admission control budget per-model: reservasi sebelum model dibuat
	// dan sebelum bobot apa pun dimaterialisasi. Reservasi dilepas bila
	// load gagal di titik mana pun, atau diteruskan ke LoadedModel.
	var budgetRes []*memory.Reservation
	budgetCommitted := false
	defer func() {
		if !budgetCommitted {
			releaseReservations(budgetRes)
		}
	}()
	if l.options.Budget != nil {
		res, err := reserveModelBudget(ctx, l.options.Budget, l.file, l.artifact.TensorInfos, targetDType)
		if err != nil {
			return nil, err
		}
		budgetRes = res
	}

	tied := false
	// Konfigurasi turunan arsitektur dari metadata file: intermediate
	// FFN bervariasi per model (bukan selalu 4*hidden), Qwen2 membawa
	// bias q/k/v dan epsilon RMS eksplisit.
	archName, _ := l.metadataString(ggufKeyArchitecture)
	attnBias := false
	if info, ok := ggufArchitectureSet[strings.ToLower(strings.TrimSpace(archName))]; ok {
		attnBias = info.attentionBias
	}
	cfg := transformer.ModelConfig{
		VocabularySize:  desc.VocabularySize,
		HiddenDim:       desc.HiddenSize,
		Layers:          desc.Layers,
		QueryHeads:      desc.QueryHeads,
		KeyValueHeads:   desc.KeyValueHeads,
		IntermediateDim: l.metadataInt64Arch(archName, "feed_forward_length"),
		MaxSeqLen:       desc.MaxPositionEmbeddings,
		RoPETheta:       desc.RoPETheta,
		Norm:            archDesc.Norm,
		FeedForward:     archDesc.FeedForward,
		Position:        archDesc.Position,
		TieWeights:      &tied,
		LMHead:          &archDesc.LMHead,
		AttentionBias:   &attnBias,
		RMSNormEpsilon:  l.metadataFloat64Arch(archName, "attention.layer_norm_rms_epsilon"),
		DType:           targetDType,
		// Semua parameter konstruksi ditimpa nilai berkas GGUF (eager
		// LoadStateDict atau lazy attach) dan kelengkapannya diverifikasi
		// sebelum bound=true, jadi pengisian RNG deterministik penuh
		// hanya membuang waktu. zeroRandSource membuat RNG konstruksi
		// nyaris gratis; SkeletonWeights (packed/direct) juga membuat
		// storage bobot malas tanpa alokasi untuk parameter yang akan
		// diganti modul packed/direct atau ditimpa dari berkas.
		RNG:             rand.New(&zeroRandSource{}),
		SkeletonWeights: l.options.PackedWeights || l.options.DirectWeights,
	}
	model, err := transformer.NewDecoderOnlyModel("model", archDesc, cfg)
	if err != nil {
		return nil, err
	}

	var (
		sources      map[string]TensorSource
		matCache     *TensorMaterializationCache
		prefetched   map[string]bool
		bound        bool
		fastRegistry *compute.Registry
		fastOwnedReg bool
	)
	if mat == MaterializeLazy {
		// Lazy: bangun sumber per parameter saja. Untuk target F32,
		// lazy storage dipasang langsung ke tensor parameter sehingga
		// materialisasi terjadi per tensor pada akses kernel pertama
		// (bukan sekaligus). Untuk target F64, bind tertunda ke
		// Forward pertama lewat ensureBound (materialisasi cache).
		s, c, err := l.buildLazySources(model)
		if err != nil {
			_ = model.Close()
			return nil, err
		}
		sources, matCache = s, c
		// Kelengkapan metadata: setiap parameter wajib punya sumber.
		for _, named := range model.Parameters() {
			if _, ok := sources[named.Name]; !ok {
				_ = model.Close()
				return nil, fmt.Errorf("%w: model parameter %q was not loaded from GGUF artifact", errs.ErrInvalidArgument, named.Name)
			}
		}
		if targetDType == dtype.Float32 {
			if err := attachLazyWeights(model, sources); err != nil {
				_ = model.Close()
				return nil, err
			}
			bound = true
			if prefetch == PrefetchSequential {
				// Sentuh setiap parameter sekali sekarang (urutan
				// parameter model) agar materialisasi terjadi di
				// Load, bukan pada Forward pertama.
				for _, named := range model.Parameters() {
					if _, err := tensor.Read[float32](named.Parameter.Value()); err != nil {
						_ = model.Close()
						return nil, fmt.Errorf("prefetch parameter %q: %w", named.Name, err)
					}
				}
			}
		} else if prefetch == PrefetchSequential {
			if err := prefetchSourcesSequential(ctx, matCache, sources); err != nil {
				_ = model.Close()
				return nil, err
			}
			prefetched = make(map[string]bool, len(sources))
			for _, src := range sources {
				prefetched[src.Name()] = true
			}
		}
	} else {
		// Eager: materialisasi dan bind semua bobot sekarang.
		var packedSkip map[string]bool
		var packedPreBound map[string]bool
		if l.options.PackedWeights || l.options.DirectWeights {
			reg := l.options.ComputeRegistry
			if l.options.DirectWeights && reg == nil {
				created, rerr := compute.NewDefaultCPURegistry()
				if rerr != nil {
					_ = model.Close()
					return nil, rerr
				}
				reg = created
				fastOwnedReg = true
			}
			fastRegistry = reg
			defer func() {
				// Registry milik loader hanya dialihkan ke LoadedModel
				// saat budgetCommitted; pada jalur error ia harus ditutup
				// di sini agar tidak bocor.
				if fastOwnedReg && !budgetCommitted && fastRegistry != nil {
					_ = fastRegistry.Close()
				}
			}()
			skip, preBound, err := l.bindPackedWeights(model, targetDType, reg)
			if err != nil {
				_ = model.Close()
				return nil, err
			}
			packedSkip = skip
			packedPreBound = preBound
		}
		state, s, c, loadedKeys, err := l.loadWeights(ctx, model, targetDType, packedSkip)
		if err != nil {
			_ = model.Close()
			return nil, err
		}
		defer state.Close()
		sources, matCache = s, c

		if err := nn.LoadStateDict(model, state); err != nil {
			_ = model.Close()
			return nil, fmt.Errorf("load state dict: %w", err)
		}

		// Kelengkapan: setiap parameter model wajib terisi.
		loaded := make(map[string]struct{}, loadedKeys)
		for _, name := range state.Names() {
			loaded[name] = struct{}{}
		}
		for _, named := range model.Parameters() {
			if _, ok := loaded[named.Name]; !ok && !packedPreBound[named.Name] {
				_ = model.Close()
				return nil, fmt.Errorf("%w: model parameter %q was not loaded from GGUF artifact", errs.ErrInvalidArgument, named.Name)
			}
		}
		bound = true
	}

	// Bangun tokenizer dari metadata GGUF bila tersedia.
	tokenizer, err := l.buildTokenizer(desc)
	if err != nil {
		_ = model.Close()
		return nil, fmt.Errorf("build tokenizer: %w", err)
	}

	ggufModel := &ggufLoadedModel{
		desc:          desc,
		manifest:      l.buildManifest(desc),
		file:          l.file,
		sources:       sources,
		matCache:      matCache,
		prefetched:    prefetched,
		bound:         bound,
		budgetRes:     budgetRes,
		budget:        l.options.Budget,
		tensors:       l.artifact.TensorInfos,
		model:         model,
		modelDT:       targetDType,
		tokenizer:     tokenizer,
		registry:      fastRegistry,
		ownedRegistry: fastOwnedReg,
	}
	budgetCommitted = true
	return ggufModel, nil
}

// buildDescriptor mengubah metadata GGUF menjadi ModelDescriptor.
func (l *GGUFModelLoader) buildDescriptor() (*ModelDescriptor, error) {
	archName, ok := l.metadataString(ggufKeyArchitecture)
	if !ok || strings.TrimSpace(archName) == "" {
		return nil, fmt.Errorf("%w: GGUF metadata %q is required", errs.ErrUnsupportedArchitecture, ggufKeyArchitecture)
	}
	info, supported := ggufArchitectureSet[strings.ToLower(archName)]
	if !supported {
		return nil, fmt.Errorf("%w: GGUF architecture %q is not in the supported initial subset", errs.ErrUnsupportedArchitecture, archName)
	}
	// Kunci metadata GGUF memakai prefix arsitektur file itu sendiri
	// (mis. qwen2.block_count pada file Qwen2 nyata); fallback ke prefix
	// llama mempertahankan file llama/mistral lama yang memakai llama.*.
	vocabSize := l.metadataInt64Arch(archName, "vocab_size")
	if vocabSize <= 0 {
		vocabSize = l.vocabSizeFromEmbedding()
	}
	hiddenSize := l.metadataInt64Arch(archName, "embedding_length")
	layers := l.metadataInt64Arch(archName, "block_count")
	queryHeads := l.metadataInt64Arch(archName, "attention.head_count")
	kvHeads := l.metadataInt64Arch(archName, "attention.head_count_kv")
	contextLen := l.metadataInt64Arch(archName, "context_length")
	ropeTheta := l.metadataFloat64Arch(archName, "rope.theta")
	if ropeTheta <= 0 {
		ropeTheta = l.metadataFloat64Arch(archName, "rope.freq_base")
	}

	if vocabSize <= 0 {
		return nil, fmt.Errorf("%w: GGUF metadata vocab_size (or token_embd shape) must be positive", errs.ErrUnsupportedArchitecture)
	}
	if hiddenSize <= 0 {
		return nil, fmt.Errorf("%w: GGUF metadata %q must be positive", errs.ErrUnsupportedArchitecture, ggufKeyEmbeddingLength)
	}
	if layers <= 0 {
		return nil, fmt.Errorf("%w: GGUF metadata %q must be positive", errs.ErrUnsupportedArchitecture, ggufKeyBlockCount)
	}
	if queryHeads <= 0 {
		return nil, fmt.Errorf("%w: GGUF metadata %q must be positive", errs.ErrUnsupportedArchitecture, ggufKeyHeadCount)
	}
	if kvHeads < 0 {
		return nil, fmt.Errorf("%w: GGUF metadata %q must not be negative", errs.ErrUnsupportedArchitecture, ggufKeyHeadCountKV)
	}
	if kvHeads > 0 && queryHeads%kvHeads != 0 {
		return nil, fmt.Errorf("%w: GGUF %q %d must divide %q %d", errs.ErrUnsupportedArchitecture, ggufKeyHeadCountKV, kvHeads, ggufKeyHeadCount, queryHeads)
	}
	if contextLen <= 0 {
		return nil, fmt.Errorf("%w: GGUF metadata %q must be positive", errs.ErrUnsupportedArchitecture, ggufKeyContextLength)
	}

	dtypeStr := l.options.DType
	if dtypeStr == "" {
		dtypeStr = "F32"
	}
	quantType := "none"
	for _, ti := range l.artifact.TensorInfos {
		if ti.QuantType != "" && ti.QuantType != "none" {
			quantType = ti.QuantType
			break
		}
	}

	tokenizerAlgo := l.options.TokenizerAlgorithm
	if tokenizerAlgo == "" {
		tokenizerAlgo = info.tokenizer
	}
	if tokenizerAlgo == "" {
		tokenizerAlgo = "bpe"
	}

	maxContext := l.options.MaxContext
	if maxContext <= 0 {
		maxContext = contextLen
	}
	// Tabel RoPE yang dibangun hilir mengalokasikan
	// maxContext*pairs elemen; metadata context_length yang tidak
	// masuk akal harus ditolak dari budget elemen tensor parser
	// sebelum konstruksi model apa pun terjadi.
	if pairs := (hiddenSize / queryHeads) / 2; pairs > 0 &&
		maxContext > interop.DefaultGGUFLimits().MaxTensorElements/pairs {
		return nil, fmt.Errorf("%w: GGUF context %d with rope pairs %d exceeds element budget %d",
			errs.ErrResourceExhausted, maxContext, pairs, interop.DefaultGGUFLimits().MaxTensorElements)
	}

	return &ModelDescriptor{
		ID:                    info.descriptorID,
		Version:               info.descriptorVersion,
		Kind:                  info.kind,
		Format:                info.format,
		QuantType:             quantType,
		DType:                 dtypeStr,
		VocabularySize:        vocabSize,
		HiddenSize:            hiddenSize,
		Layers:                layers,
		QueryHeads:            queryHeads,
		KeyValueHeads:         kvHeads,
		MaxPositionEmbeddings: maxContext,
		RoPETheta:             ropeTheta,
		TokenizerAlgorithm:    tokenizerAlgo,
		ContextLimit:          maxContext,
		SupportedTasks:        []string{"text-generation"},
	}, nil
}

// validateTensors memeriksa bahwa tensor yang diharapkan oleh deskriptor
// tersedia dalam artefak.
func (l *GGUFModelLoader) validateTensors(desc *ModelDescriptor) error {
	// Jumlah tensor yang diharapkan adalah 3 global + 9 per layer;
	// bandingkan tanpa membangun daftar nama sejumlah itu (klaim
	// block_count raksasa dari file kecil tidak boleh mengalokasikan
	// ratusan juta string sebelum kegagalan dilaporkan).
	available := len(l.artifact.TensorInfos)
	if available < 3 || desc.Layers > int64(available-3)/9 {
		return fmt.Errorf("%w: GGUF artifact has %d tensors but descriptor layers=%d requires at least 9 tensors per layer plus 3 global tensors",
			errs.ErrMissingWeights, available, desc.Layers)
	}
	names := make(map[string]struct{}, len(l.artifact.TensorInfos))
	for _, ti := range l.artifact.TensorInfos {
		names[ti.Name] = struct{}{}
	}
	expected := l.expectedTensorNames(desc)
	missing := make([]string, 0, len(expected))
	for _, name := range expected {
		if _, ok := names[name]; !ok {
			missing = append(missing, name)
		}
	}
	if len(missing) > 0 {
		sort.Strings(missing)
		return fmt.Errorf("%w: GGUF artifact is missing required tensors: %s", errs.ErrMissingWeights, strings.Join(missing, ", "))
	}
	return nil
}

// expectedTensorNames mengembalikan daftar nama tensor yang diharapkan untuk
// deskriptor decoder-only.
func (l *GGUFModelLoader) expectedTensorNames(desc *ModelDescriptor) []string {
	names := []string{
		"token_embd.weight",
		"output_norm.weight",
		"output.weight",
	}
	for i := int64(0); i < desc.Layers; i++ {
		prefix := fmt.Sprintf("blk.%d.", i)
		names = append(names,
			prefix+"attn_norm.weight",
			prefix+"attn_q.weight",
			prefix+"attn_k.weight",
			prefix+"attn_v.weight",
			prefix+"attn_output.weight",
			prefix+"ffn_norm.weight",
			prefix+"ffn_gate.weight",
			prefix+"ffn_down.weight",
			prefix+"ffn_up.weight",
		)
	}
	return names
}

// buildManifest menghasilkan ModelManifest dari deskriptor dan artefak.
func (l *GGUFModelLoader) buildManifest(desc *ModelDescriptor) *ModelManifest {
	mode := []string{"forward"}
	if l.options.StrictWeights {
		mode = append(mode, "strict")
	}
	return &ModelManifest{
		Architecture:        desc.ID,
		DescriptorID:        desc.ID,
		DescriptorVersion:   desc.Version,
		Revision:            l.artifact.Revision,
		TokenizerAssets:     append([]string(nil), desc.TokenizerAssets...),
		WeightSources:       []string{l.artifact.Path},
		SourceDType:         "GGUF",
		LoadDType:           desc.DType,
		TiedWeights:         false,
		InferenceModes:      mode,
		SupportedOperations: []string{"forward"},
		Checksums:           nil,
	}
}

// metadataString mengembalikan nilai string metadata GGUF dan statusnya.
func (l *GGUFModelLoader) metadataString(key string) (string, bool) {
	if l.file == nil {
		return "", false
	}
	v, ok := l.file.Metadata(key)
	if !ok {
		return "", false
	}
	if v.Type != interop.GGUFValueString {
		return "", false
	}
	return v.String, true
}

// metadataInt64 mengembalikan nilai integer metadata GGUF sebagai int64.
func (l *GGUFModelLoader) metadataInt64(key string) int64 {
	v, ok := l.file.Metadata(key)
	if !ok {
		return 0
	}
	switch v.Type {
	case interop.GGUFValueUint8, interop.GGUFValueUint16, interop.GGUFValueUint32, interop.GGUFValueUint64:
		return int64(v.UInt64)
	case interop.GGUFValueInt8, interop.GGUFValueInt16, interop.GGUFValueInt32, interop.GGUFValueInt64:
		return v.Int64
	default:
		return 0
	}
}

// metadataFloat64 mengembalikan nilai float metadata GGUF sebagai float64.
func (l *GGUFModelLoader) metadataFloat64(key string) float64 {
	v, ok := l.file.Metadata(key)
	if !ok {
		return 0
	}
	switch v.Type {
	case interop.GGUFValueFloat32:
		return float64(v.Float64)
	case interop.GGUFValueFloat64:
		return v.Float64
	default:
		return 0
	}
}

// metadataInt64Arch membaca kunci "<arch>.<suffix>" dan jatuh ke
// "llama.<suffix>" bila kunci arsitektur tidak ada (file llama/mistral
// lama memakai prefix llama untuk semua arsitektur).
func (l *GGUFModelLoader) metadataInt64Arch(archName, suffix string) int64 {
	prefix := strings.ToLower(strings.TrimSpace(archName))
	if prefix != "" {
		if v, ok := l.metadataInt64Present(prefix + "." + suffix); ok {
			return v
		}
	}
	return l.metadataInt64("llama." + suffix)
}

// metadataFloat64Arch adalah pasangan metadataInt64Arch untuk float.
func (l *GGUFModelLoader) metadataFloat64Arch(archName, suffix string) float64 {
	prefix := strings.ToLower(strings.TrimSpace(archName))
	if prefix != "" {
		if v := l.metadataFloat64(prefix + "." + suffix); v != 0 {
			return v
		}
	}
	return l.metadataFloat64("llama." + suffix)
}

// vocabSizeFromEmbedding menurunkan ukuran vocabulary dari dimensi tensor
// token_embd.weight berbentuk GGUF [hidden, vocab] bila metadata
// vocab_size absen (file Qwen2 nyata tidak selalu membawanya).
func (l *GGUFModelLoader) vocabSizeFromEmbedding() int64 {
	if l.file == nil {
		return 0
	}
	info, ok := l.file.Tensor("token_embd.weight")
	if !ok || len(info.Dimensions) != 2 {
		return 0
	}
	return int64(info.Dimensions[1])
}

// materializeForBind mematerialisasi satu sumber lewat cache, mengonversi
// ke dtype target bila perlu, dan mengembalikan tensor yang dimiliki caller
// (siap dimasukkan ke StateDict). Ref cache dilepas sebelum kembali.
func materializeForBind(ctx context.Context, cache *TensorMaterializationCache, src TensorSource, dims []int64, targetDType dtype.DType) (*tensor.Tensor, error) {
	value, err := cache.Acquire(ctx, src)
	if err != nil {
		return nil, err
	}
	defer func() { _ = cache.Release(src.Name()) }()
	if targetDType == dtype.Float64 {
		f32, err := tensor.Read[float32](value)
		if err != nil {
			return nil, err
		}
		f64Vals := make([]float64, len(f32))
		for i, v := range f32 {
			f64Vals[i] = float64(v)
		}
		return tensor.From(f64Vals, dims...)
	}
	return value.Retain()
}

// estimateMaterializedBytes memperkirakan byte heap hasil materialisasi
// semua tensor artefak pada dtype target (numel * ukuran elemen), dengan
// pemeriksaan overflow. Ini estimasi admission, bukan byte aktual.
func estimateMaterializedBytes(infos []TensorInfo, targetDType dtype.DType) (int64, error) {
	elemSize := int64(4)
	if targetDType == dtype.Float64 {
		elemSize = 8
	}
	maxInt64 := int64(^uint64(0) >> 1)
	var total int64
	for _, ti := range infos {
		numel := int64(1)
		for _, dim := range ti.Dimensions {
			if dim < 0 {
				return 0, fmt.Errorf("%w: tensor %q dimension must be non-negative", errs.ErrInvalidArgument, ti.Name)
			}
			if dim > 0 && numel > maxInt64/dim {
				return 0, fmt.Errorf("%w: tensor %q element count overflow", errs.ErrShapeOverflow, ti.Name)
			}
			numel *= dim
		}
		if numel > maxInt64/elemSize {
			return 0, fmt.Errorf("%w: tensor %q byte size overflow", errs.ErrShapeOverflow, ti.Name)
		}
		bytes := numel * elemSize
		if bytes > maxInt64-total {
			return 0, fmt.Errorf("%w: materialized byte estimate overflow", errs.ErrShapeOverflow)
		}
		total += bytes
	}
	return total, nil
}

func releaseReservations(reservations []*memory.Reservation) {
	for i := len(reservations) - 1; i >= 0; i-- {
		_ = reservations[i].Release()
	}
}

// reserveModelBudget mereservasi mapped virtual bytes (ukuran file) dan
// estimasi heap materialisasi pada budget. Bila reservasi kedua gagal,
// reservasi pertama dilepas kembali.
func reserveModelBudget(ctx context.Context, budget *memory.Budget, file *interop.GGUFFile, infos []TensorInfo, targetDType dtype.DType) ([]*memory.Reservation, error) {
	var reservations []*memory.Reservation
	if mapped := file.Size(); mapped > 0 {
		r, err := budget.Reserve(ctx, memory.MemoryMappedVirtual, mapped)
		if err != nil {
			return nil, err
		}
		if !r.Satisfied() {
			// Policy bounded memberikan grant sebagian; load satu-tembak
			// membutuhkan reservasi penuh agar tidak under-accounting.
			granted, requested := r.Bytes(), r.Requested()
			_ = r.Release()
			return nil, fmt.Errorf("%w: mapped budget grant %d of %d bytes", memory.ErrMemoryLimit, granted, requested)
		}
		reservations = append(reservations, r)
	}
	heapBytes, err := estimateMaterializedBytes(infos, targetDType)
	if err != nil {
		releaseReservations(reservations)
		return nil, err
	}
	if heapBytes > 0 {
		r, err := budget.Reserve(ctx, memory.MemoryHeap, heapBytes)
		if err != nil {
			releaseReservations(reservations)
			return nil, err
		}
		if !r.Satisfied() {
			granted, requested := r.Bytes(), r.Requested()
			_ = r.Release()
			releaseReservations(reservations)
			return nil, fmt.Errorf("%w: heap budget grant %d of %d bytes", memory.ErrMemoryLimit, granted, requested)
		}
		reservations = append(reservations, r)
	}
	return reservations, nil
}

// newMaterializationCache membuat cache materialisasi loader. Bila budget
// dikonfigurasi pemanggil, cache menahan entry idle hingga estimasi byte
// materialisasi (direservasi pada kategori cache saat entry menjadi idle);
// tanpa budget, cache memakai perilaku immediate-release default.
func (l *GGUFModelLoader) newMaterializationCache() *TensorMaterializationCache {
	if l.options.Budget == nil {
		return NewTensorMaterializationCache()
	}
	estimate, err := estimateMaterializedBytes(l.artifact.TensorInfos, dtype.Float32)
	if err != nil || estimate <= 0 {
		return NewTensorMaterializationCache()
	}
	cache, err := NewTensorMaterializationCacheWithConfig(TensorMaterializationCacheConfig{
		MaxIdleBytes:   estimate,
		Budget:         l.options.Budget,
		BudgetCategory: memory.MemoryCache,
	})
	if err != nil {
		return NewTensorMaterializationCache()
	}
	return cache
}

// buildLazySources membangun sumber tensor per parameter tanpa mematerialisasi
// nilai apa pun. Validasi hanya pada pemetaan nama parameter.
func (l *GGUFModelLoader) buildLazySources(model *transformer.DecoderOnlyModel) (map[string]TensorSource, *TensorMaterializationCache, error) {
	nameMap := model.ParameterNameMap() // logical -> actual
	paramShapes := paramShapesByName(model)
	sources := make(map[string]TensorSource)
	for _, ti := range l.artifact.TensorInfos {
		logicalName, ok := ggufNameToLogical(ti.Name)
		if !ok {
			continue
		}
		actualName, ok := nameMap[logicalName]
		if !ok {
			return nil, nil, fmt.Errorf("%w: no model parameter for logical name %q (GGUF tensor %q)", errs.ErrInvalidState, logicalName, ti.Name)
		}
		ti.Dimensions = bindDimsForParam(ti.Dimensions, paramShapes[actualName])
		src, err := NewGGUFTensorSource(l.file, ti)
		if err != nil {
			return nil, nil, fmt.Errorf("tensor %q: %w", ti.Name, err)
		}
		sources[actualName] = src
	}
	return sources, l.newMaterializationCache(), nil
}

// attachLazyWeights memasang lazy storage dari setiap sumber GGUF ke
// tensor parameter model (target F32). Setelah ini, parameter terikat
// secara logis tanpa materialisasi nilai apa pun; dekuantisasi terjadi
// per parameter pada akses baca pertama dari kernel (tensor.Read ->
// storage.ReadAt). Kepemilikan: tensor parameter me-retain handle lazy
// storage (storage bersifat read-only); handle eksternal di sini dilepas
// setelah ReplaceStorage. Bila satu parameter gagal dipasang, error
// dikembalikan dan pemanggil harus menutup model.
func attachLazyWeights(model *transformer.DecoderOnlyModel, sources map[string]TensorSource) error {
	for _, named := range model.Parameters() {
		src, ok := sources[named.Name]
		if !ok {
			return fmt.Errorf("%w: no tensor source for parameter %q", errs.ErrInvalidState, named.Name)
		}
		gsrc, ok := src.(*GGUFTensorSource)
		if !ok {
			return fmt.Errorf("%w: lazy attach requires GGUF tensor source for %q", errs.ErrUnsupportedOperation, named.Name)
		}
		target := named.Parameter.Value()
		if target == nil {
			return fmt.Errorf("%w: parameter %q has no tensor", errs.ErrInvalidState, named.Name)
		}
		meta, err := target.Metadata()
		if err != nil {
			return err
		}
		if meta.DType() != dtype.Float32 {
			return fmt.Errorf("%w: lazy attach parameter %q dtype %s, want F32", errs.ErrUnsupportedDType, named.Name, meta.DType())
		}
		dims := meta.Shape().Dims()
		shape := gsrc.Shape()
		if len(dims) != len(shape) {
			return fmt.Errorf("%w: parameter %q shape mismatch", errs.ErrInvalidState, named.Name)
		}
		for i := range dims {
			if dims[i] != shape[i] {
				return fmt.Errorf("%w: parameter %q shape mismatch", errs.ErrInvalidState, named.Name)
			}
		}
		lazyStorage, err := gsrc.LazyStorage()
		if err != nil {
			return err
		}
		if err := target.ReplaceStorage(lazyStorage); err != nil {
			_ = lazyStorage.Release()
			return err
		}
		_ = lazyStorage.Release()
	}
	return nil
}

// loadWeights membangun sumber tensor lazy per parameter, mematerialisasi
// on-demand saat bind, lalu melepas ref cache setelah parameter dimuat.
func (l *GGUFModelLoader) loadWeights(ctx context.Context, model *transformer.DecoderOnlyModel, targetDType dtype.DType, skip map[string]bool) (*nn.StateDict, map[string]TensorSource, *TensorMaterializationCache, int, error) {
	nameMap := model.ParameterNameMap() // logical -> actual
	paramShapes := paramShapesByName(model)
	state := nn.NewStateDict()
	cache := l.newMaterializationCache()
	sources := make(map[string]TensorSource)
	loaded := 0
	for _, ti := range l.artifact.TensorInfos {
		if skip[ti.Name] {
			// Tensor sudah terikat sebagai PackedLinear oleh
			// bindPackedWeights; tidak ada parameter dense untuknya.
			continue
		}
		logicalName, ok := ggufNameToLogical(ti.Name)
		if !ok {
			continue
		}
		actualName, ok := nameMap[logicalName]
		if !ok {
			_ = state.Close()
			return nil, nil, nil, 0, fmt.Errorf("%w: no model parameter for logical name %q (GGUF tensor %q)", errs.ErrInvalidState, logicalName, ti.Name)
		}
		ti.Dimensions = bindDimsForParam(ti.Dimensions, paramShapes[actualName])
		src, err := NewGGUFTensorSource(l.file, ti)
		if err != nil {
			_ = state.Close()
			return nil, nil, nil, 0, fmt.Errorf("tensor %q: %w", ti.Name, err)
		}
		sources[actualName] = src
		value, err := materializeForBind(ctx, cache, src, ti.Dimensions, targetDType)
		if err != nil {
			_ = state.Close()
			return nil, nil, nil, 0, fmt.Errorf("tensor %q: %w", ti.Name, err)
		}
		if err := state.Put(actualName, value); err != nil {
			_ = value.Close()
			_ = state.Close()
			return nil, nil, nil, 0, fmt.Errorf("tensor %q -> %q: %w", ti.Name, actualName, err)
		}
		loaded++
	}
	return state, sources, cache, loaded, nil
}

// bindDimsForParam menyelesaikan urutan dimensi tensor file terhadap
// shape parameter model. File GGUF nyata menyimpan dimensi terbalik
// urutan logis ([hidden, vocab] untuk embedding [vocab, hidden]) dengan
// tata letak flat yang sama dengan row-major logis; fixture sintetis lama
// menulis dimensi dalam urutan logis. Resolusi: pakai dimensi file apa
// adanya bila sudah cocok dengan parameter, dimensi terbalik bila itu
// yang cocok, selain itu kembalikan dimensi file (error shape muncul di
// titik bind berikutnya dengan konteks lengkap).
func bindDimsForParam(fileDims []int64, paramShape []int64) []int64 {
	if dimsMatch(fileDims, paramShape) {
		return append([]int64(nil), fileDims...)
	}
	reversed := make([]int64, len(fileDims))
	for i, d := range fileDims {
		reversed[len(fileDims)-1-i] = d
	}
	if dimsMatch(reversed, paramShape) {
		return reversed
	}
	return append([]int64(nil), fileDims...)
}

func dimsMatch(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// paramShapesByName memetakan nama parameter aktual model ke shape-nya.
func paramShapesByName(model *transformer.DecoderOnlyModel) map[string][]int64 {
	shapes := make(map[string][]int64)
	for _, named := range model.Parameters() {
		value := named.Parameter.Value()
		if value == nil {
			continue
		}
		if meta, err := value.Metadata(); err == nil {
			shapes[named.Name] = append([]int64(nil), meta.Shape().Dims()...)
		}
	}
	return shapes
}

// ggufNameToLogical memetakan nama tensor GGUF ke nama parameter logis
// model GoTorch decoder-only.
func ggufNameToLogical(name string) (string, bool) {
	switch {
	case name == "token_embd.weight":
		return "embedding.weight", true
	case name == "output_norm.weight":
		return "final_norm.weight", true
	case name == "output.weight":
		return "lm_head.weight", true
	}
	// blk.<i>.<component>.weight
	parts := strings.SplitN(name, ".", 3)
	if len(parts) != 3 || parts[0] != "blk" {
		return "", false
	}
	_, err := strconv.ParseInt(parts[1], 10, 64)
	if err != nil {
		return "", false
	}
	component := parts[2]
	logicalComponent, ok := ggufComponentToLogical(component)
	if !ok {
		return "", false
	}
	return fmt.Sprintf("layers.%s.%s", parts[1], logicalComponent), true
}

// ggufComponentToLogical memetakan nama komponen tensor GGUF ke nama
// komponen parameter logis model GoTorch decoder-only. Nama parameter
// aktual model menggunakan struktur pohon modul (mis. attention.query,
// feed_forward.gate), yang diubah menjadi nama logis kanonik oleh
// transformer.logicalParameterName.
func ggufComponentToLogical(component string) (string, bool) {
	switch component {
	case "attn_norm.weight":
		return "norm1.weight", true
	case "attn_q.weight":
		return "attention.query.weight", true
	case "attn_k.weight":
		return "attention.key.weight", true
	case "attn_v.weight":
		return "attention.value.weight", true
	case "attn_q.bias":
		return "attention.query.bias", true
	case "attn_k.bias":
		return "attention.key.bias", true
	case "attn_v.bias":
		return "attention.value.bias", true
	case "attn_output.weight":
		return "attention.output.weight", true
	case "ffn_norm.weight":
		return "norm2.weight", true
	case "ffn_gate.weight":
		return "feed_forward.gate.weight", true
	case "ffn_down.weight":
		return "feed_forward.down.weight", true
	case "ffn_up.weight":
		return "feed_forward.up.weight", true
	default:
		return "", false
	}
}

// ggufLoadedModel adalah implementasi LoadedModel untuk artefak GGUF.
type ggufLoadedModel struct {
	desc      *ModelDescriptor
	manifest  *ModelManifest
	file      *interop.GGUFFile
	residency *storage.Residency
	sources   map[string]TensorSource
	matCache  *TensorMaterializationCache
	// prefetched menandai sumber (nama tensor GGUF) yang ref pin-nya ditahan
	// cache oleh prefetch sekuensial; dilepas setelah bind selesai.
	prefetched map[string]bool
	budgetRes  []*memory.Reservation
	budget     *memory.Budget
	tensors    []TensorInfo
	model      *transformer.DecoderOnlyModel
	modelDT    dtype.DType
	tokenizer  data.Tokenizer
	// registry dipakai DirectLinear; ownedRegistry menandai loader yang
	// membuatnya (ditutup bersama model) vs registry pemanggil.
	registry      *compute.Registry
	ownedRegistry bool

	bindMu sync.Mutex
	bound  bool

	sessionMu      sync.Mutex
	activeSessions int64
	closed         bool
}

func (m *ggufLoadedModel) Descriptor() *ModelDescriptor { return m.desc }
func (m *ggufLoadedModel) Manifest() *ModelManifest     { return m.manifest }
func (m *ggufLoadedModel) Tokenizer() data.Tokenizer    { return m.tokenizer }

// Observability mengembalikan snapshot terpadu statistik storage global
// dan counter budget per-model (bila dikonfigurasi saat load).
func (m *ggufLoadedModel) Observability() MemoryObservability {
	if m == nil {
		return memoryObservability(nil)
	}
	return memoryObservability(m.budget)
}

// ensureBound mematerialisasi dan mengikat semua bobot pada penggunaan
// pertama bila model dimuat secara lazy. Panggilan berikutnya adalah no-op.
// Aman dipanggil bersamaan dari banyak Forward.
func (m *ggufLoadedModel) ensureBound(ctx context.Context) error {
	m.bindMu.Lock()
	defer m.bindMu.Unlock()
	if m.bound {
		return nil
	}
	if m.model == nil {
		return fmt.Errorf("%w: model is not initialized", errs.ErrInvalidState)
	}
	if m.file == nil {
		return fmt.Errorf("%w: GGUF file is closed", errs.ErrStorageReleased)
	}
	if m.matCache == nil {
		return fmt.Errorf("%w: materialization cache is not initialized", errs.ErrInvalidState)
	}
	state := nn.NewStateDict()
	names := make([]string, 0, len(m.sources))
	for name := range m.sources {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, actualName := range names {
		src := m.sources[actualName]
		value, err := materializeForBind(ctx, m.matCache, src, src.Shape(), m.modelDT)
		if err != nil {
			_ = state.Close()
			return fmt.Errorf("tensor %q: %w", src.Name(), err)
		}
		if err := state.Put(actualName, value); err != nil {
			_ = value.Close()
			_ = state.Close()
			return fmt.Errorf("tensor %q -> %q: %w", src.Name(), actualName, err)
		}
		if m.prefetched[src.Name()] {
			_ = m.matCache.Release(src.Name())
			delete(m.prefetched, src.Name())
		}
	}
	if err := nn.LoadStateDict(m.model, state); err != nil {
		_ = state.Close()
		return fmt.Errorf("load state dict: %w", err)
	}
	_ = state.Close()
	m.bound = true
	return nil
}

// Forward menjalankan forward model GGUF melalui transformer.DecoderOnlyModel
// dan autograd.nn Backend. Input adalah token ID [batch, time]; output adalah
// logits [batch, time, vocab] (atau hidden states bila tidak ada LM head).
func (m *ggufLoadedModel) Forward(ctx context.Context, inputIDs []int64, cache any) (any, any, error) {
	if ctx == nil {
		return nil, nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if len(inputIDs) == 0 {
		return nil, nil, fmt.Errorf("%w: empty input token ids", errs.ErrInvalidArgument)
	}
	if m.model == nil {
		return nil, nil, fmt.Errorf("%w: model is not initialized", errs.ErrInvalidState)
	}
	if m.file == nil {
		return nil, nil, fmt.Errorf("%w: GGUF file is closed", errs.ErrStorageReleased)
	}
	_ = cache // KV cache untuk generasi akan ditangani di T14.6

	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}

	// Lazy: bobot baru dimaterialisasi+diikat pada penggunaan pertama.
	if err := m.ensureBound(ctx); err != nil {
		return nil, nil, err
	}

	tape := autograd.NewTape()
	defer tape.Close()
	nnCtx, err := nn.NewContext(tape)
	if err != nil {
		return nil, nil, err
	}
	if err := nn.RegisterOperations(tape); err != nil {
		return nil, nil, err
	}

	tokens, err := tensor.From(inputIDs, 1, int64(len(inputIDs)))
	if err != nil {
		return nil, nil, err
	}
	input, err := tape.NewVariable(tokens, false)
	_ = tokens.Close()
	if err != nil {
		return nil, nil, err
	}

	out, err := m.model.Forward(nnCtx, input, nil)
	if err != nil {
		return nil, nil, err
	}
	value, err := out.Value()
	if err != nil {
		return nil, nil, err
	}
	retained, err := value.Retain()
	if err != nil {
		return nil, nil, err
	}
	return retained, nil, nil
}

// AcquireSession mencatat satu sesi aktif yang memegang referensi model.
func (m *ggufLoadedModel) AcquireSession() error {
	if m == nil {
		return fmt.Errorf("%w: nil model", errs.ErrInvalidArgument)
	}
	m.sessionMu.Lock()
	defer m.sessionMu.Unlock()
	if m.closed {
		return fmt.Errorf("%w: model is closed", errs.ErrInvalidState)
	}
	m.activeSessions++
	return nil
}

// ReleaseSession melepas satu referensi sesi aktif.
func (m *ggufLoadedModel) ReleaseSession() error {
	if m == nil {
		return fmt.Errorf("%w: nil model", errs.ErrInvalidArgument)
	}
	m.sessionMu.Lock()
	defer m.sessionMu.Unlock()
	if m.activeSessions <= 0 {
		return fmt.Errorf("%w: session reference underflow", errs.ErrInvalidState)
	}
	m.activeSessions--
	return nil
}

// TrimIdleCache memangkas entry materialisasi idle (refcount nol). Entry
// aktif yang masih dipakai sesi/forward tidak disentuh.
func (m *ggufLoadedModel) TrimIdleCache() {
	if m == nil || m.matCache == nil {
		return
	}
	m.matCache.Trim()
}

// Close melepaskan model transformer, file GGUF, dan residency storage.
// Close ditolak bila masih ada sesi aktif; sesi harus ditutup dulu.
func (m *ggufLoadedModel) Close(ctx context.Context) error {
	if m == nil {
		return nil
	}
	m.sessionMu.Lock()
	if m.activeSessions > 0 {
		active := m.activeSessions
		m.sessionMu.Unlock()
		return fmt.Errorf("%w: model has %d active session(s)", errs.ErrInvalidState, active)
	}
	if m.closed {
		m.sessionMu.Unlock()
		return nil
	}
	m.closed = true
	m.sessionMu.Unlock()

	m.bindMu.Lock()
	defer m.bindMu.Unlock()
	if m.matCache != nil {
		for name := range m.prefetched {
			_ = m.matCache.Release(name)
		}
		m.prefetched = nil
		// Tutup entry idle yang masih ditahan cache; entry aktif tidak
		// disentuh Trim.
		m.matCache.Trim()
	}
	var firstErr error
	if m.model != nil {
		if err := m.model.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		m.model = nil
	}
	if m.file != nil {
		if err := m.file.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		m.file = nil
	}
	if m.residency != nil {
		if err := m.residency.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		m.residency = nil
	}
	if m.ownedRegistry && m.registry != nil {
		if err := m.registry.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		m.registry = nil
		m.ownedRegistry = false
	}
	for i := len(m.budgetRes) - 1; i >= 0; i-- {
		if err := m.budgetRes[i].Release(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	m.budgetRes = nil
	return firstErr
}

// SupportedGGUFArchitectures mengembalikan daftar arsitektur GGUF yang
// didukung subset awal.
func SupportedGGUFArchitectures() []string {
	archs := make([]string, 0, len(ggufArchitectureSet))
	for name := range ggufArchitectureSet {
		archs = append(archs, name)
	}
	sort.Strings(archs)
	return archs
}

// GGUFTensorNamesForArch mengembalikan daftar nama tensor GGUF yang diharapkan
// untuk arsitektur dan jumlah lapisan yang diberikan. Digunakan untuk
// validasi artefak sebelum konstruksi model.
func GGUFTensorNamesForArch(arch string, layers int64) ([]string, error) {
	if _, ok := ggufArchitectureSet[strings.ToLower(arch)]; !ok {
		return nil, fmt.Errorf("%w: unsupported GGUF architecture %q", errs.ErrUnsupportedArchitecture, arch)
	}
	if layers < 1 {
		return nil, fmt.Errorf("%w: layers must be positive, got %d", errs.ErrInvalidArgument, layers)
	}
	if maxTensors := interop.DefaultGGUFLimits().MaxTensors; layers > int64(maxTensors-3)/9 {
		return nil, fmt.Errorf("%w: layers %d exceeds tensor budget %d", errs.ErrResourceExhausted, layers, maxTensors)
	}
	loader := &GGUFModelLoader{}
	tmpDesc := &ModelDescriptor{Layers: layers}
	return loader.expectedTensorNames(tmpDesc), nil
}

// buildTokenizer membangun data.Tokenizer dari metadata tokenizer GGUF
// bila tersedia dan lengkap. Mengembalikan nil (tanpa error) bila metadata
// tokenizer tidak ada (model tetap dapat dipakai tanpa tokenizer bawaan);
// metadata yang ada tetapi tidak konsisten (duplikat token, merge rusak,
// vocab melebihi ukuran embedding) adalah error eksplisit.
func (l *GGUFModelLoader) buildTokenizer(desc *ModelDescriptor) (data.Tokenizer, error) {
	modelType, ok := l.metadataString(ggufKeyTokenizerModel)
	if !ok {
		return nil, nil
	}
	var mode ggufTokenizerMode
	switch strings.ToLower(strings.TrimSpace(modelType)) {
	case "bpe", "byte-bpe", "gpt2":
		mode = ggufTokenizerByteBPE
	case "llama":
		mode = ggufTokenizerSPM
	default:
		return nil, fmt.Errorf("%w: GGUF tokenizer model %q is not supported", errs.ErrUnsupportedTokenizer, modelType)
	}

	tokenNames, present, err := l.metadataStringArrayStrict(ggufKeyTokenList)
	if err != nil {
		return nil, err
	}
	if !present || len(tokenNames) == 0 {
		return nil, nil
	}
	if desc != nil && desc.VocabularySize > 0 && int64(len(tokenNames)) > desc.VocabularySize {
		return nil, fmt.Errorf("%w: GGUF tokenizer has %d tokens but model vocabulary size is %d", errs.ErrIncompatibleTokenizer, len(tokenNames), desc.VocabularySize)
	}

	// Aturan merge wajib berbentuk tepat "kiri kanan"; aturan rusak adalah
	// error, bukan diam-diam dilewati.
	rawMerges, _, err := l.metadataStringArrayStrict(ggufKeyTokenMerges)
	if err != nil {
		return nil, err
	}
	merges := make([]ggufMergeRule, 0, len(rawMerges))
	for i, rule := range rawMerges {
		parts := strings.Split(rule, " ")
		if len(parts) != 2 || parts[0] == "" || parts[1] == "" {
			return nil, fmt.Errorf("%w: malformed GGUF merge rule %d %q (want \"left right\")", errs.ErrUnsupportedTokenizer, i, rule)
		}
		merges = append(merges, ggufMergeRule{left: parts[0], right: parts[1], rank: i})
	}

	// Special token hanya didaftarkan bila kunci metadata benar-benar ada.
	specials := make(map[string]int64)
	for _, spec := range []struct{ name, key string }{
		{"bos_token", ggufKeyBosTokenId},
		{"eos_token", ggufKeyEosTokenId},
		{"unk_token", ggufKeyUnknownTokenId},
		{"pad_token", ggufKeyPaddingTokenId},
	} {
		if id, present := l.metadataInt64Present(spec.key); present && id >= 0 && id < int64(len(tokenNames)) {
			specials[spec.name] = id
		}
	}

	tokenizer, err := newGGUFTokenizer(mode, tokenNames, merges, specials)
	if err != nil {
		return nil, err
	}
	return tokenizer, nil
}

// metadataInt64Present membaca nilai integer metadata hanya bila kuncinya
// benar-benar dinyatakan dalam artefak.
func (l *GGUFModelLoader) metadataInt64Present(key string) (int64, bool) {
	v, ok := l.file.Metadata(key)
	if !ok {
		return 0, false
	}
	switch v.Type {
	case interop.GGUFValueUint8, interop.GGUFValueUint16, interop.GGUFValueUint32, interop.GGUFValueUint64:
		return int64(v.UInt64), true
	case interop.GGUFValueInt8, interop.GGUFValueInt16, interop.GGUFValueInt32, interop.GGUFValueInt64:
		return v.Int64, true
	default:
		return 0, false
	}
}

// metadataStringArrayStrict membaca array string dari metadata GGUF.
// Kunci tidak ada menghasilkan present=false; array yang ada tetapi bukan
// array string menghasilkan error, karena membuang elemen diam-diam akan
// menggeser indeks token.
func (l *GGUFModelLoader) metadataStringArrayStrict(key string) ([]string, bool, error) {
	v, ok := l.file.Metadata(key)
	if !ok {
		return nil, false, nil
	}
	if v.Type != interop.GGUFValueArray {
		return nil, true, fmt.Errorf("%w: GGUF metadata %q must be an array", errs.ErrInvalidSerialization, key)
	}
	result := make([]string, 0, len(v.Array))
	for i, elem := range v.Array {
		if elem.Type != interop.GGUFValueString {
			return nil, true, fmt.Errorf("%w: GGUF metadata %q element %d is not a string", errs.ErrInvalidSerialization, key, i)
		}
		result = append(result, elem.String)
	}
	return result, true, nil
}

// Catatan: tokenizer.ggml.scores tidak dipakai oleh jalur BPE ini;
// urutan daftar merges adalah peringkat merge.
