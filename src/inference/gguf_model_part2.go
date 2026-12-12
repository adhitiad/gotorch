package inference

import (
	"context"
	"fmt"
	"math/rand"
	"strings"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/observability"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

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
	var targetDType dtype.DType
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
	// Cache materialisasi yang tercipta pada jalur lazy/eager harus
	// dibersihkan pada setiap jalur error sesudah titik ini; tanpa ini
	// entry idle dan reservasinya bocor karena ggufLoadedModel tidak
	// pernah terkonstruksi. budgetRes model sudah dilepas defer di atas.
	defer func() {
		if budgetCommitted || matCache == nil {
			return
		}
		for name := range prefetched {
			_ = matCache.Release(name)
		}
		matCache.Trim()
	}()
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
