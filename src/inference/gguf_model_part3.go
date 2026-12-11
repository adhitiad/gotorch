package inference

import (
	"context"
	"fmt"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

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
