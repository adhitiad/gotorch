package inference

import (
	"context"
	"fmt"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Forward menjalankan forward model GGUF melalui transformer.DecoderOnlyModel
// dan autograd.nn Backend. Input adalah token ID [batch, time]; output adalah
// logits [batch, time, vocab] (atau hidden states bila tidak ada LM head).
func (m *ggufLoadedModel) Forward(ctx context.Context, inputIDs []int64, cache any) (any, any, error) {
	if ctx == nil {
		return nil, nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	// Referensi sesi per panggilan: Close menolak selama ada sesi aktif
	// dan AcquireSession menolak sesudah closed, sehingga pembacaan
	// m.model/m.file di bawah tidak berlomba dengan penulisan nil Close.
	if err := m.AcquireSession(); err != nil {
		return nil, nil, err
	}
	defer m.ReleaseSession()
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

	step, err := acquireInferenceStep()
	if err != nil {
		return nil, nil, err
	}
	defer releaseInferenceStep(step)
	// Leaf borrowed: parameter inferensi tidak berubah selama forward,
	// jadi salinan per langkah atas seluruh bobot (termasuk embedding)
	// dihindari; step didaur ulang antar langkah agar registrasi operasi
	// tidak terulang, node dilepas lewat Reset, dan buffer aktivasi
	// dipakai ulang lewat memory.Pool milik step.
	nnCtx, err := nn.NewContextWithBorrowedLeaves(step.tape)
	if err != nil {
		return nil, nil, err
	}
	if err := nnCtx.SetAllocator(step.pool); err != nil {
		return nil, nil, err
	}

	tokens, err := tensor.From(inputIDs, 1, int64(len(inputIDs)))
	if err != nil {
		return nil, nil, err
	}
	input, err := step.tape.NewVariable(tokens, false)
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
	// Handle perantara dari Value() selalu dilepas (sukses/gagal):
	// sebelumnya satu handle bocor per panggilan Forward (D3-3).
	_ = value.Close()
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

// ReleaseSession melepas satu referensi sesi aktif. Saat sesi terakhir
// selesai, entry materialisasi idle dipangkas sehingga retensi cache
// mengikuti lifecycle sesi/KV. Entry yang masih aktif (dipakai KV sesi yang
// sedang berjalan) tidak pernah disentuh Trim; Trim dijalankan di luar
// sessionMu agar tidak menahan lock sesi.
func (m *ggufLoadedModel) ReleaseSession() error {
	if m == nil {
		return fmt.Errorf("%w: nil model", errs.ErrInvalidArgument)
	}
	m.sessionMu.Lock()
	if m.activeSessions <= 0 {
		m.sessionMu.Unlock()
		return fmt.Errorf("%w: session reference underflow", errs.ErrInvalidState)
	}
	m.activeSessions--
	last := m.activeSessions == 0
	m.sessionMu.Unlock()
	if last {
		m.TrimIdleCache()
	}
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
	seenMerges := make(map[[2]string]struct{}, len(rawMerges))
	for i, rule := range rawMerges {
		parts := strings.Split(rule, " ")
		if len(parts) != 2 || parts[0] == "" || parts[1] == "" {
			return nil, fmt.Errorf("%w: malformed GGUF merge rule %d %q (want \"left right\")", errs.ErrUnsupportedTokenizer, i, rule)
		}
		// Duplikat dibuang (pertama yang dipertahankan): aturan yang sama
		// tidak dapat cocok lagi setelah penerapan pertamanya, tetapi
		// berkas tak tepercaya dapat memuat ratusan ribu duplikat untuk
		// memaksa pemindaian ulang per aturan pada setiap Encode.
		key := [2]string{parts[0], parts[1]}
		if _, dup := seenMerges[key]; dup {
			continue
		}
		seenMerges[key] = struct{}{}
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
