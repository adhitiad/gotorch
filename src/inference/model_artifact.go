// Package inference menyediakan runtime model untuk artefak terkuantisasi
// (GGUF dan ONNX terbatas) dalam TASK_14. File ini mendefinisikan kontrak
// model terpadu yang dipakai T14.1–T14.6: artefak, deskriptor, manifest,
// model yang sudah dimuat, dan sesi inferensi.
//
// Kontrak ini sengaja terpisah dari paket interop (parser kontainer) dan
// paket transformer (konstruksi nn). Parser mengembalikan ModelArtifact;
// deskriptor memetakan metadata ke arsitektur GoTorch; loader menghasilkan
// LoadedModel yang dibungkus ModelSession untuk inferensi.
package inference

import (
	"context"
	"fmt"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/observability"
)

// ModelFormat mengidentifikasi format kontainer artefak model.
type ModelFormat int

const (
	// ModelFormatUnknown adalah format yang belum diketahui atau ditolak.
	ModelFormatUnknown ModelFormat = iota
	// ModelFormatGGUF adalah kontainer GGUF versi 2/3 dengan tensor GGML.
	ModelFormatGGUF
	// ModelFormatONNX adalah kontainer ONNX IR 7..10 dengan subgraf yang didukung.
	ModelFormatONNX
	// ModelFormatSafetensors adalah kontainer Safetensors tunggal/sharded.
	ModelFormatSafetensors
	// ModelFormatNative adalah kontainer native GoTorch (GOTMODEL).
	ModelFormatNative
)

// String mengembalikan nama kanonik format model.
func (f ModelFormat) String() string {
	switch f {
	case ModelFormatUnknown:
		return "unknown"
	case ModelFormatGGUF:
		return "gguf"
	case ModelFormatONNX:
		return "onnx"
	case ModelFormatSafetensors:
		return "safetensors"
	case ModelFormatNative:
		return "native"
	default:
		return fmt.Sprintf("model_format(%d)", int(f))
	}
}

// valid mengembalikan true bila format termasuk daftar yang dapat diparsing.
func (f ModelFormat) valid() bool {
	switch f {
	case ModelFormatGGUF, ModelFormatONNX, ModelFormatSafetensors, ModelFormatNative:
		return true
	}
	return false
}

// ModelArtifact adalah representasi artefak model yang telah diverifikasi
// integrity-nya tetapi belum dikonstruksi sebagai model dieksekusi. Parser
// kontainer (GGUF, ONNX, Safetensors, native) mengembalikan ModelArtifact.
// Semua bidang merupakan salinan sehingga pemanggil tidak dapat mengubah
// state internal parser.
type ModelArtifact struct {
	// Format adalah format kontainer artefak.
	Format ModelFormat `json:"format"`
	// Path adalah jalur berkas atau direktori sumber artefak.
	Path string `json:"path"`
	// Revision adalah identitas revisi model (opsional, kosong bila tidak
	// dinyatakan oleh artefak atau manifest).
	Revision string `json:"revision,omitempty"`
	// Metadata adalah pasangan kunci-nilai mentah dari artefak, sudah
	// disalin dan divalidasi oleh parser.
	Metadata map[string]string `json:"metadata,omitempty"`
	// TensorInfos mendeskripsikan wilayah tensor yang tersedia dalam artefak.
	TensorInfos []TensorInfo `json:"tensor_infos,omitempty"`
	// Limits adalah batas sumber daya yang berlaku untuk artefak ini.
	Limits ModelLimits `json:"limits"`
}

// Clone mengembalikan salinan bebas alias dari artefak.
func (a *ModelArtifact) Clone() *ModelArtifact {
	if a == nil {
		return nil
	}
	cp := *a
	cp.Metadata = make(map[string]string, len(a.Metadata))
	for k, v := range a.Metadata {
		cp.Metadata[k] = v
	}
	cp.TensorInfos = append([]TensorInfo(nil), a.TensorInfos...)
	for i := range cp.TensorInfos {
		cp.TensorInfos[i] = cp.TensorInfos[i].clone()
	}
	return &cp
}

// Validate memeriksa artefak secara struktural tanpa membuka tensor payload.
func (a *ModelArtifact) Validate() error {
	if a == nil {
		return fmt.Errorf("%w: nil model artifact", errs.ErrInvalidArgument)
	}
	if !a.Format.valid() {
		return fmt.Errorf("%w: model format %q is not a supported parseable format", errs.ErrUnsupportedOperation, a.Format)
	}
	if strings.TrimSpace(a.Path) == "" {
		return fmt.Errorf("%w: model artifact path is required", errs.ErrInvalidArgument)
	}
	if err := a.Limits.Validate(); err != nil {
		return err
	}
	seen := make(map[string]struct{}, len(a.TensorInfos))
	for _, info := range a.TensorInfos {
		if _, dup := seen[info.Name]; dup {
			return fmt.Errorf("%w: duplicate tensor %q in artifact", errs.ErrInvalidSerialization, info.Name)
		}
		seen[info.Name] = struct{}{}
		if err := info.Validate(); err != nil {
			return fmt.Errorf("tensor %q: %w", info.Name, err)
		}
	}
	return nil
}

// TensorInfo mendeskripsikan satu wilayah tensor dalam artefak model.
type TensorInfo struct {
	Name       string  `json:"name"`
	DType      string  `json:"dtype"`      // nama kanonik dtype (mis. "F32", "Q4_0", "F16")
	Dimensions []int64 `json:"dimensions"` // dimensi logis tensor
	ByteSize   int64   `json:"byte_size"`  // ukuran byte payload terkompresi/terpaket
	Offset     int64   `json:"offset"`     // offset byte dalam sumber ( bila relevan)
	Alignment  uint32  `json:"alignment"`  // alignment byte, 0 bila tidak berlaku
	QuantType  string  `json:"quant_type"` // tipe kuantisasi ("none", "ggml_q4_0", "onnx_qdq_int8", dst)
}

// clone mengembalikan salinan TensorInfo.
func (t TensorInfo) clone() TensorInfo {
	t.Dimensions = append([]int64(nil), t.Dimensions...)
	return t
}

// Validate memeriksa deskriptor tensor.
func (t TensorInfo) Validate() error {
	if strings.TrimSpace(t.Name) == "" {
		return fmt.Errorf("%w: tensor name is required", errs.ErrInvalidArgument)
	}
	if strings.TrimSpace(t.DType) == "" {
		return fmt.Errorf("%w: tensor %q dtype is required", errs.ErrInvalidArgument, t.Name)
	}
	if t.ByteSize < 0 {
		return fmt.Errorf("%w: tensor %q byte size is negative", errs.ErrInvalidArgument, t.Name)
	}
	if t.Offset < 0 {
		return fmt.Errorf("%w: tensor %q offset is negative", errs.ErrInvalidArgument, t.Name)
	}
	return nil
}

// ModelDescriptor adalah deskripsi terversi arsitektur model, tipe tensor,
// kuantisasi, tokenizer, dan konteks. Deskriptor adalah metadata deklaratif;
// konstruksi model tetap melalui validasi ModelConfig penuh sebelum alokasi.
type ModelDescriptor struct {
	// ID adalah identifikasi kanonik arsitektur (mis. "llama", "decoder-only").
	ID string `json:"id"`
	// Version adalah versi skema deskriptor.
	Version int `json:"version"`
	// Kind adalah jenis arsitektur: decoder-only, encoder, encoder-decoder.
	Kind string `json:"kind"`
	// Format adalah format kontainer yang diharapkan deskriptor ini.
	Format ModelFormat `json:"format"`
	// QuantType adalah tipe kuantisasi default tensor model ("none" bila
	// tidak ada kuantisasi).
	QuantType string `json:"quant_type"`
	// DType adalah dtype komputasi target (Float32/Float64).
	DType string `json:"dtype"`
	// VocabularySize adalah ukuran kosakata model.
	VocabularySize int64 `json:"vocabulary_size"`
	// HiddenSize adalah dimensi hidden model.
	HiddenSize int64 `json:"hidden_size"`
	// Layers adalah jumlah lapisan model.
	Layers int64 `json:"layers"`
	// QueryHeads adalah jumlah query attention heads.
	QueryHeads int64 `json:"query_heads"`
	// KeyValueHeads adalah jumlah KV heads (0 = MHA, sama dengan QueryHeads).
	KeyValueHeads int64 `json:"key_value_heads"`
	// MaxPositionEmbeddings adalah batas konteks posisi model.
	MaxPositionEmbeddings int64 `json:"max_position_embeddings"`
	// RoPETheta adalah parameter RoPE (0 = default).
	RoPETheta float64 `json:"rope_theta"`
	// TokenizerAlgorithm adalah algoritme tokenizer yang diharapkan.
	TokenizerAlgorithm string `json:"tokenizer_algorithm,omitempty"`
	// TokenizerAssets adalah nama aset tokenizer yang diharapkan.
	TokenizerAssets []string `json:"tokenizer_assets,omitempty"`
	// ContextLimit adalah batas token konteks yang berlaku.
	ContextLimit int64 `json:"context_limit"`
	// SupportedTasks adalah daftar tugas inferensi yang didukung.
	SupportedTasks []string `json:"supported_tasks,omitempty"`
}

// Validate memeriksa deskriptor model.
func (d *ModelDescriptor) Validate() error {
	if d == nil {
		return fmt.Errorf("%w: nil model descriptor", errs.ErrInvalidArgument)
	}
	if strings.TrimSpace(d.ID) == "" {
		return fmt.Errorf("%w: model descriptor id is required", errs.ErrInvalidArgument)
	}
	if d.Version < 1 {
		return fmt.Errorf("%w: model descriptor %q version %d must be >= 1", errs.ErrInvalidArgument, d.ID, d.Version)
	}
	switch d.Kind {
	case "decoder-only", "encoder", "encoder-decoder":
	default:
		return fmt.Errorf("%w: model descriptor %q has unknown kind %q", errs.ErrInvalidArgument, d.ID, d.Kind)
	}
	if !d.Format.valid() {
		return fmt.Errorf("%w: model descriptor %q has invalid format %q", errs.ErrInvalidArgument, d.ID, d.Format)
	}
	if d.VocabularySize <= 0 {
		return fmt.Errorf("%w: model descriptor %q vocabulary size must be positive", errs.ErrInvalidArgument, d.ID)
	}
	if d.HiddenSize <= 0 {
		return fmt.Errorf("%w: model descriptor %q hidden size must be positive", errs.ErrInvalidArgument, d.ID)
	}
	if d.Layers <= 0 {
		return fmt.Errorf("%w: model descriptor %q layers must be positive", errs.ErrInvalidArgument, d.ID)
	}
	if d.QueryHeads <= 0 {
		return fmt.Errorf("%w: model descriptor %q query heads must be positive", errs.ErrInvalidArgument, d.ID)
	}
	if d.KeyValueHeads < 0 {
		return fmt.Errorf("%w: model descriptor %q key-value heads must not be negative", errs.ErrInvalidArgument, d.ID)
	}
	if d.KeyValueHeads > 0 && d.QueryHeads%d.KeyValueHeads != 0 {
		return fmt.Errorf("%w: model descriptor %q key-value heads %d must divide query heads %d", errs.ErrInvalidArgument, d.ID, d.KeyValueHeads, d.QueryHeads)
	}
	if d.MaxPositionEmbeddings <= 0 {
		return fmt.Errorf("%w: model descriptor %q max position embeddings must be positive", errs.ErrInvalidArgument, d.ID)
	}
	return nil
}

// Clone mengembalikan salinan bebas alias dari deskriptor.
func (d *ModelDescriptor) Clone() *ModelDescriptor {
	if d == nil {
		return nil
	}
	cp := *d
	cp.TokenizerAssets = append([]string(nil), d.TokenizerAssets...)
	cp.SupportedTasks = append([]string(nil), d.SupportedTasks...)
	return &cp
}

// ModelManifest adalah manifest muatan model yang tervalidasi: arsitektur,
// revisi, aset tokenizer, shard bobot, dan mode inferensi yang didukung.
type ModelManifest struct {
	Architecture        string            `json:"architecture"`
	DescriptorID        string            `json:"descriptor_id"`
	DescriptorVersion   int               `json:"descriptor_version"`
	Revision            string            `json:"revision,omitempty"`
	TokenizerAssets     []string          `json:"tokenizer_assets,omitempty"`
	VocabularyDigest    string            `json:"vocabulary_digest,omitempty"`
	WeightSources       []string          `json:"weight_sources,omitempty"`
	SourceDType         string            `json:"source_dtype"`
	LoadDType           string            `json:"load_dtype"`
	TiedWeights         bool              `json:"tied_weights"`
	InferenceModes      []string          `json:"inference_modes"`
	SupportedOperations []string          `json:"supported_operations,omitempty"`
	Checksums           map[string]string `json:"checksums,omitempty"`
}

// Validate memeriksa kelengkapan dan keunikan manifest.
func (m *ModelManifest) Validate() error {
	if m == nil {
		return fmt.Errorf("%w: nil model manifest", errs.ErrInvalidArgument)
	}
	if strings.TrimSpace(m.Architecture) == "" {
		return fmt.Errorf("%w: model manifest architecture is required", errs.ErrInvalidArgument)
	}
	if strings.TrimSpace(m.DescriptorID) == "" {
		return fmt.Errorf("%w: model manifest descriptor id is required", errs.ErrInvalidArgument)
	}
	if m.DescriptorVersion < 1 {
		return fmt.Errorf("%w: model manifest descriptor version must be >= 1", errs.ErrInvalidArgument)
	}
	if len(m.InferenceModes) == 0 {
		return fmt.Errorf("%w: model manifest must declare at least one inference mode", errs.ErrInvalidArgument)
	}
	seen := make(map[string]struct{}, len(m.InferenceModes))
	for _, mode := range m.InferenceModes {
		if _, dup := seen[mode]; dup {
			return fmt.Errorf("%w: duplicate inference mode %q", errs.ErrInvalidSerialization, mode)
		}
		seen[mode] = struct{}{}
	}
	seenOps := make(map[string]struct{}, len(m.SupportedOperations))
	for _, op := range m.SupportedOperations {
		if _, dup := seenOps[op]; dup {
			return fmt.Errorf("%w: duplicate supported operation %q", errs.ErrInvalidSerialization, op)
		}
		seenOps[op] = struct{}{}
	}
	if len(m.Checksums) > 0 {
		for name, digest := range m.Checksums {
			if strings.TrimSpace(name) == "" || strings.TrimSpace(digest) == "" {
				return fmt.Errorf("%w: model manifest checksum entry must have non-empty name and digest", errs.ErrInvalidArgument)
			}
		}
	}
	return nil
}

// Clone mengembalikan salinan bebas alias dari manifest.
func (m *ModelManifest) Clone() *ModelManifest {
	if m == nil {
		return nil
	}
	cp := *m
	cp.TokenizerAssets = append([]string(nil), m.TokenizerAssets...)
	cp.WeightSources = append([]string(nil), m.WeightSources...)
	cp.InferenceModes = append([]string(nil), m.InferenceModes...)
	cp.SupportedOperations = append([]string(nil), m.SupportedOperations...)
	if m.Checksums != nil {
		cp.Checksums = make(map[string]string, len(m.Checksums))
		for k, v := range m.Checksums {
			cp.Checksums[k] = v
		}
	}
	return &cp
}

// LoadedModel adalah model yang sudah dibangun dan siap dieksekusi. Model
// menahan referensi ke bobot, tokenizer, dan sumber daya mapping. Close
// melepaskan semua sumber daya secara deterministik.
type LoadedModel interface {
	// Descriptor mengembalikan deskriptor model yang digunakan konstruksi.
	Descriptor() *ModelDescriptor
	// Manifest mengembalikan manifest muatan model.
	Manifest() *ModelManifest
	// Tokenizer mengembalikan tokenizer yang terikat pada model ini, atau nil
	// bila model tidak menyertakan tokenizer.
	Tokenizer() data.Tokenizer
	// Forward menjalankan forward model pada input token [batch, time].
	Forward(ctx context.Context, inputIDs []int64, cache any) (logits any, newCache any, err error)
	// Close melepaskan model dan semua sumber daya yang dimilikinya. Idempotent.
	Close(ctx context.Context) error
}

// SessionTrackedModel adalah LoadedModel opsional yang melacak sesi aktif.
// Implementasi dapat menolak unload saat sesi aktif dan dapat memangkas cache
// idle saat sesi dilepas.
type SessionTrackedModel interface {
	AcquireSession() error
	ReleaseSession() error
	TrimIdleCache()
}

// ModelSession adalah sesi inferensi terikat pada satu LoadedModel. Sesi
// menanggani pembatasan batch, antrean, pembatalan konteks, dan penutupan
// deterministik.
type ModelSession struct {
	mu           sync.RWMutex
	status       SessionStatus
	model        LoadedModel
	maxBatch     int
	infer        func(ctx context.Context, input any) (any, error)
	reqCh        chan func()
	wg           sync.WaitGroup
	ctx          context.Context
	cancel       context.CancelFunc
	stopping     chan struct{}
	done         chan struct{}
	stats        SessionStats
	budget       *memory.Budget
	requestBytes int64
}

// SessionOptions mengontrol pembuatan sesi model.
type SessionOptions struct {
	MaxBatch int
	// Budget, bila diisi bersama RequestBytes, dipakai untuk admission
	// control per-request di Infer: setiap panggilan Infer mereservasi
	// RequestBytes pada kategori request staging sebelum inferensi jalan
	// dan melepasnya setelah selesai.
	Budget       *memory.Budget
	RequestBytes int64
}

// NewModelSession membuat sesi inferensi baru untuk model yang dimuat.
// maxBatch harus positif; model harus non-nil.
func NewModelSession(model LoadedModel, maxBatch int) (*ModelSession, error) {
	return NewModelSessionWithOptions(model, SessionOptions{MaxBatch: maxBatch})
}

// NewModelSessionWithOptions membuat sesi dengan admission control
// per-request opsional (lihat SessionOptions.Budget). Pembuatan sesi
// sendiri tidak mereservasi budget; reservasi terjadi di setiap Infer.
func NewModelSessionWithOptions(model LoadedModel, opts SessionOptions) (*ModelSession, error) {
	if model == nil {
		return nil, fmt.Errorf("%w: loaded model is required", errs.ErrInvalidArgument)
	}
	if opts.MaxBatch < 1 {
		return nil, fmt.Errorf("%w: maxBatch must be positive, got %d", errs.ErrInvalidArgument, opts.MaxBatch)
	}
	if opts.RequestBytes < 0 {
		return nil, fmt.Errorf("%w: session request bytes must be non-negative", errs.ErrInvalidArgument)
	}
	if opts.RequestBytes > 0 && opts.Budget == nil {
		return nil, fmt.Errorf("%w: session request bytes requires a memory budget", errs.ErrInvalidArgument)
	}
	tracked, _ := model.(SessionTrackedModel)
	if tracked != nil {
		if err := tracked.AcquireSession(); err != nil {
			return nil, err
		}
	}
	return &ModelSession{
		status:       SessionStatusNew,
		model:        model,
		maxBatch:     opts.MaxBatch,
		reqCh:        make(chan func(), opts.MaxBatch),
		stopping:     make(chan struct{}),
		done:         make(chan struct{}),
		budget:       opts.Budget,
		requestBytes: opts.RequestBytes,
	}, nil
}

// Descriptor mengembalikan deskriptor model yang terikat pada sesi.
func (s *ModelSession) Descriptor() *ModelDescriptor {
	if s == nil || s.model == nil {
		return nil
	}
	return s.model.Descriptor()
}

// Manifest mengembalikan manifest model yang terikat pada sesi.
func (s *ModelSession) Manifest() *ModelManifest {
	if s == nil || s.model == nil {
		return nil
	}
	return s.model.Manifest()
}

// Tokenizer mengembalikan tokenizer yang terikat pada model sesi, atau nil
// bila model tidak menyertakan tokenizer.
func (s *ModelSession) Tokenizer() data.Tokenizer {
	if s == nil || s.model == nil {
		return nil
	}
	return s.model.Tokenizer()
}

// Start memulai pekerja sesi dan mengubah status ke Running.
func (s *ModelSession) Start(ctx context.Context) error {
	if ctx == nil {
		return fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.status != SessionStatusNew {
		return fmt.Errorf("%w: session already started or closed, current state %s", errs.ErrInvalidState, s.status)
	}
	s.status = SessionStatusRunning
	s.ctx, s.cancel = context.WithCancel(ctx)
	s.wg.Add(1)
	go s.worker()
	return nil
}

func (s *ModelSession) worker() {
	defer s.wg.Done()
	for {
		select {
		case <-s.stopping:
			return
		case work, ok := <-s.reqCh:
			if !ok {
				return
			}
			work()
		}
	}
}

// Stop menghentikan penerimaan permintaan baru tetapi menyelesaikan yang
// sedang berjalan. Mengubah status ke Stopped.
func (s *ModelSession) Stop() error {
	s.mu.Lock()
	if s.status != SessionStatusRunning {
		status := s.status
		s.mu.Unlock()
		return fmt.Errorf("%w: session is not running, current state %s", errs.ErrInvalidState, status)
	}
	s.status = SessionStatusStopped
	close(s.stopping)
	s.mu.Unlock()
	s.wg.Wait()
	return nil
}

// Close menutup sesi, membatalkan permintaan yang sedang berjalan, dan
// menunggu semua pekerja berhenti. Idempotent.
func (s *ModelSession) Close() error {
	s.mu.Lock()
	if s.status == SessionStatusClosed {
		s.mu.Unlock()
		<-s.done
		return nil
	}
	s.status = SessionStatusClosed
	s.mu.Unlock()

	if s.cancel != nil {
		s.cancel()
	}
	select {
	case <-s.stopping:
	default:
		close(s.stopping)
	}
	s.wg.Wait()
	if tracked, ok := s.model.(SessionTrackedModel); ok {
		// Lepas referensi sesi dan pangkas cache idle yang tidak lagi
		// dipakai sesi. Tidak menutup entry aktif. ReleaseSession
		// harus selesai sebelum done ditutup: Close konkuren kedua
		// menunggu done dan tidak boleh kembali (lalu meng-unload
		// model) selagi referensi sesi ini masih terpegang.
		tracked.TrimIdleCache()
		_ = tracked.ReleaseSession()
	}
	close(s.done)
	return nil
}

// Infer menjalankan satu permintaan inferensi melalui sesi.
func (s *ModelSession) Infer(ctx context.Context, input any) (any, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	s.mu.RLock()
	if s.status != SessionStatusRunning || s.infer == nil {
		status := s.status
		s.mu.RUnlock()
		return nil, fmt.Errorf("%w: session is not ready for inference, current state %s", errs.ErrInvalidState, status)
	}
	infer := s.infer
	budget := s.budget
	requestBytes := s.requestBytes
	s.mu.RUnlock()

	if budget != nil && requestBytes > 0 {
		// Admission control per-request: reservasi sebelum inferensi
		// jalan, dilepas setelah selesai (termasuk saat infer gagal).
		res, err := budget.Reserve(ctx, memory.MemoryRequestStage, requestBytes)
		if err != nil {
			return nil, err
		}
		if !res.Satisfied() {
			// Grant sebagian (policy bounded) tidak cukup untuk satu
			// request penuh; lepas kembali dan tolak secara eksplisit.
			granted, requested := res.Bytes(), res.Requested()
			_ = res.Release()
			return nil, fmt.Errorf("%w: request staging grant %d of %d bytes", memory.ErrMemoryLimit, granted, requested)
		}
		out, inferErr := infer(ctx, input)
		_ = res.Release()
		return out, inferErr
	}
	return infer(ctx, input)
}

// SetInferFunc menyetel fungsi inferensi inti untuk sesi. Hanya dapat
// dipanggil sebelum Start.
func (s *ModelSession) SetInferFunc(fn func(ctx context.Context, input any) (any, error)) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.status != SessionStatusNew {
		return fmt.Errorf("%w: cannot set infer function after session has started, current state %s", errs.ErrInvalidState, s.status)
	}
	if fn == nil {
		return fmt.Errorf("%w: infer function is required", errs.ErrInvalidArgument)
	}
	s.infer = fn
	return nil
}

// Status mengembalikan status siklus hidup sesi saat ini.
func (s *ModelSession) Status() SessionStatus {
	if s == nil {
		return SessionStatusNew
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.status
}

// Stats mengembalikan salinan statistik sesi.
func (s *ModelSession) Stats() SessionStats {
	if s == nil {
		return SessionStats{}
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.stats
}

// MaterializationPolicy mengontrol kapan bobot dimaterialisasi.
type MaterializationPolicy string

const (
	// MaterializeEager mematerialisasi bobot saat load (default).
	MaterializeEager MaterializationPolicy = "eager"
	// MaterializeLazy mematerialisasi bobot per tensor saat dibutuhkan loader.
	MaterializeLazy MaterializationPolicy = "lazy"
)

// PrefetchPolicy mengontrol prefetch opsional untuk materialisasi lazy.
type PrefetchPolicy string

const (
	// PrefetchNone tidak melakukan prefetch.
	PrefetchNone PrefetchPolicy = "none"
	// PrefetchSequential memberi hint prefetch berurutan.
	PrefetchSequential PrefetchPolicy = "sequential"
)

// LoadOptions mengontrol pemuatan artefak model.
type LoadOptions struct {
	// DescriptorID memilih deskriptor arsitektur; kosong berarti deduksi
	// dari metadata artefak.
	DescriptorID string `json:"descriptor_id,omitempty"`
	// TokenizerAlgorithm memaksa algoritme tokenizer; kosong berarti ikut
	// deskriptor.
	TokenizerAlgorithm string `json:"tokenizer_algorithm,omitempty"`
	// DType adalah dtype komputasi target; Invalid berarti ikut deskriptor.
	DType string `json:"dtype,omitempty"`
	// MaxContext menimpa batas konteks dari deskriptor bila positif.
	MaxContext int64 `json:"max_context,omitempty"`
	// StrictWeights bila true menolak bobot yang tidak cocok atau hilang
	// alih-alih memperingatkan.
	StrictWeights bool `json:"strict_weights,omitempty"`
	// Materialization mengontrol eager/lazy materialization bobot.
	Materialization MaterializationPolicy `json:"materialization,omitempty"`
	// Prefetch mengontrol hint prefetch untuk lazy materialization.
	Prefetch PrefetchPolicy `json:"prefetch,omitempty"`
	// PackedWeights, bila true, mengikat proyeksi rank-2 terkuantisasi
	// (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1) sebagai PackedLinear packed GGML
	// alih-alih materialisasi dense F32: load tidak mendekuanti tensor
	// tersebut dan decode membaca packed bytes langsung. Embedding,
	// norma, dan bias tetap dense. Hanya untuk materialisasi eager;
	// kombinasi dengan MaterializeLazy ditolak eksplisit. Default false
	// berarti jalur dense yang lama persis.
	PackedWeights bool `json:"packed_weights,omitempty"`
	// DirectWeights, bila true, mengikat proyeksi float (F32/F16) sebagai
	// DirectLinear yang mengeksekusi matmul lewat compute.Registry
	// langsung di atas tensor bobot. Memerlukan materialisasi eager.
	DirectWeights bool `json:"direct_weights,omitempty"`
	// ComputeRegistry adalah registry untuk DirectWeights; nil berarti
	// registry CPU default yang dibuat loader dan dimiliki LoadedModel
	// (ditutup saat model ditutup). Registry dari pemanggil tidak
	// pernah ditutup loader.
	ComputeRegistry *compute.Registry `json:"-"`
	// Budget, bila diisi, dipakai untuk admission control saat load:
	// mapped virtual bytes sebesar ukuran file dan estimasi byte heap
	// materialisasi direservasi sebelum bobot dimuat, dan dilepas saat
	// LoadedModel ditutup. Kegagalan reservasi menggagalkan load.
	Budget *memory.Budget `json:"-"`
	// Tracer, bila diisi, merekam span model.load untuk pemuatan.
	Tracer *observability.Tracer `json:"-"`
}
