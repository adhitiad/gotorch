package inference

import (
	"context"
	"fmt"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/transformer"
)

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
// Pada setiap jalur error cache lokal di-Trim: cache tidak dikembalikan
// kepada pemanggil pada kegagalan, sehingga tanpa Trim entry idle dan
// reservasi budget-nya bocor.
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
			cache.Trim()
			return nil, nil, nil, 0, fmt.Errorf("%w: no model parameter for logical name %q (GGUF tensor %q)", errs.ErrInvalidState, logicalName, ti.Name)
		}
		ti.Dimensions = bindDimsForParam(ti.Dimensions, paramShapes[actualName])
		src, err := NewGGUFTensorSource(l.file, ti)
		if err != nil {
			_ = state.Close()
			cache.Trim()
			return nil, nil, nil, 0, fmt.Errorf("tensor %q: %w", ti.Name, err)
		}
		sources[actualName] = src
		value, err := materializeForBind(ctx, cache, src, ti.Dimensions, targetDType)
		if err != nil {
			_ = state.Close()
			cache.Trim()
			return nil, nil, nil, 0, fmt.Errorf("tensor %q: %w", ti.Name, err)
		}
		if err := state.Put(actualName, value); err != nil {
			_ = value.Close()
			_ = state.Close()
			cache.Trim()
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
