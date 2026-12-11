package nncompile

import (
	"context"
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// decoderStepGraph adalah satu spesialisasi graph langkah decode/
// prefill yang sudah terkompilasi beserta identitas input/outputnya.
type decoderStepGraph struct {
	compiled    *compiler.CompiledGraph
	inputs      *DecoderGraphInputs
	paramsByID  map[compiler.ValueID]*nn.Parameter
	logitsOut   compiler.ValueID
	kvKeyOuts   []compiler.ValueID
	kvValueOuts []compiler.ValueID
}

// CompiledDecoderSession adalah runtime sesi inkremental untuk satu
// DecoderOnlyModel terpilih (TASK_33 T33.3). Ia memakai ulang
// lifecycle cache TASK_30: state KV disimpan dalam
// transformer.KVState yang transaksional — state hanya berubah bila
// satu langkah graph berhasil penuh, dan tensor cache lama hanya
// dilepas setelah state baru terbentuk. Operasi cache yang berada di
// dalam graph adalah penggabungan kontigu key/value baru di belakang
// cache (op concat) dan proyeksi/output KV per layer; kepemilikan,
// validasi bentuk/dtype, perpindahan state, isolasi antar stream,
// dan penutupan tetap dikelola runtime sesi di luar graph.
// Materialisasi kontigu ini bukan kernel paged-attention.
//
// Setiap langkah adalah spesialisasi bentuk statis tersendiri
// (batch, token baru, panjang KV total) sesuai DecoderLoweringContract;
// graph terkompilasi di-cache per spesialisasi dalam sesi. Semua
// parameter model masuk sebagai input seeded per eksekusi — graph
// yang ter-cache tidak pernah membekukan nilai parameter sebagai
// konstanta waktu kompilasi, sehingga mutasi parameter antar langkah
// teramati oleh langkah berikutnya. Step diserialisasi oleh mutex
// sesi (satu stream), sama seperti KVState eager; sesi-sesi berbeda
// boleh berjalan konkuren.
//
// Optimasi pipeline default compiler bersifat opt-in lewat
// DecoderSessionOptions.Optimize (T33.4): terukur ~1,5 detik per
// kompilasi graph pada model uji dua layer, sementara setiap langkah
// decode adalah spesialisasi baru — mengaktifkan pipeline secara
// default akan mendominasi latensi decode per token. Aktifkan hanya
// bila bentuk langkah yang sama dipakai ulang berkali-kali (mis.
// batch statis tetap); paritasnya terhadap graph referensi dan eager
// dipin oleh TestDecoderStepGraphPipelineDifferential dan
// TestCompiledDecoderSessionOptimizedParity.
type CompiledDecoderSession struct {
	mu        sync.Mutex
	model     *transformer.DecoderOnlyModel
	params    map[string]*nn.Parameter
	arch      DecoderArchitectureSpec
	dtype     dtype.DType
	key       generation.PrefixCacheKey
	compilerS *compiler.Session
	graphs    map[string]*decoderStepGraph
	state     *transformer.KVState
	batch     int64
	rotary    *transformer.RotaryEmbedding
	optimize  bool
	closed    bool
}

// DecoderSessionOptions mengonfigurasi CompiledDecoderSession.
// Nilai nol adalah perilaku default: tanpa pipeline optimasi.
type DecoderSessionOptions struct {
	// Optimize menjalankan pipeline optimasi default compiler
	// (shape propagation, constant fold, CSE, DCE, layout, fusion)
	// pada setiap graph langkah baru sebelum kompilasi. Pipeline
	// transaksional dan paritasnya terdiferensial-teruji, tetapi
	// biayanya per spesialisasi baru terukur besar relatif terhadap
	// kompilasi tanpa optimasi; aktifkan hanya bila spesialisasi
	// yang sama dipakai ulang cukup sering untuk mengimbanginya.
	Optimize bool
}

// NewCompiledDecoderSession membuat sesi dengan opsi default
// (tanpa pipeline optimasi); lihat NewCompiledDecoderSessionWithOptions.
func NewCompiledDecoderSession(model *transformer.DecoderOnlyModel, params map[string]*nn.Parameter, key generation.PrefixCacheKey) (*CompiledDecoderSession, error) {
	return NewCompiledDecoderSessionWithOptions(model, params, key, DecoderSessionOptions{})
}

// NewCompiledDecoderSessionWithOptions membuat sesi untuk model dengan parameter
// logis (nama sesuai DecoderLoweringContract.ExpectedParameterShapes).
// Kunci prefix: kunci nol berarti mode lokal legacy tanpa identitas
// semantik; kunci non-nol wajib terbukti (Proven) dalam pengertian
// TASK_30 — model revision, tokenizer, position, attention, dan
// tenant wajib terisi — karena kunci yang tidak terbukti tidak boleh
// dipakai untuk isolasi cache. Konstruksi memvalidasi arsitektur
// turunan model, himpunan parameter lengkap, dan keberadaan RoPE
// sebelum sesi siap dipakai. Parameter dan model tetap dimiliki
// pemanggil; sesi tidak menutupnya.
func NewCompiledDecoderSessionWithOptions(model *transformer.DecoderOnlyModel, params map[string]*nn.Parameter, key generation.PrefixCacheKey, opts DecoderSessionOptions) (*CompiledDecoderSession, error) {
	if model == nil || model.ModuleBase == nil {
		return nil, fmt.Errorf("%w: nil transformer DecoderOnlyModel", errs.ErrInvalidArgument)
	}
	if !key.IsZero() && !key.Proven() {
		return nil, fmt.Errorf("%w: decoder session prefix key is not proven (model revision, tokenizer, position, attention, tenant required)", errs.ErrInvalidArgument)
	}
	if len(model.Blocks) == 0 || model.Blocks[0] == nil || model.Blocks[0].Attention == nil || model.Blocks[0].Attention.Rotary == nil {
		return nil, fmt.Errorf("%w: compiled decoder session requires RoPE-positioned decoder blocks", errs.ErrUnsupportedOperation)
	}
	embedding, ok := params["embedding.weight"]
	if !ok || embedding == nil || embedding.Value() == nil {
		return nil, fmt.Errorf("%w: decoder session requires the embedding.weight parameter", errs.ErrInvalidArgument)
	}
	embeddingMeta, err := embedding.Value().Metadata()
	if err != nil {
		return nil, fmt.Errorf("%w: embedding.weight metadata: %v", errs.ErrInvalidState, err)
	}
	sessionDType := embeddingMeta.DType()
	if sessionDType != dtype.Float32 && sessionDType != dtype.Float64 {
		return nil, fmt.Errorf("%w: decoder session parameter dtype %s, supported float32/float64 only", errs.ErrUnsupportedDType, sessionDType)
	}
	arch, err := decoderArchSpecFromModel(model)
	if err != nil {
		return nil, err
	}
	probe := DecoderLoweringContract{
		Architecture:   arch,
		Specialization: DecoderSpecialization{Batch: 1, SeqLen: 1, KVLength: 1, DType: sessionDType},
	}
	probeBuilder := NewBuilder("decoder-session-probe")
	if _, err := probe.LowerInputs(probeBuilder, params); err != nil {
		return nil, fmt.Errorf("%w: decoder session parameters do not match model architecture: %v", errs.ErrInvalidArgument, err)
	}
	state, err := transformer.NewKVState(len(model.Blocks))
	if err != nil {
		return nil, err
	}
	compilerSession := compiler.NewSession(compiler.DefaultSessionConfig())
	if err := compilerSession.Start(context.Background()); err != nil {
		_ = state.Close()
		return nil, fmt.Errorf("start decoder compiler session: %w", err)
	}
	return &CompiledDecoderSession{
		model:     model,
		params:    params,
		arch:      arch,
		dtype:     sessionDType,
		key:       key,
		compilerS: compilerSession,
		graphs:    make(map[string]*decoderStepGraph),
		state:     state,
		rotary:    model.Blocks[0].Attention.Rotary,
		optimize:  opts.Optimize,
	}, nil
}

// Key mengembalikan identitas prefix sesi (provanance TASK_30).
func (s *CompiledDecoderSession) Key() generation.PrefixCacheKey {
	if s == nil {
		return generation.PrefixCacheKey{}
	}
	return s.key
}

// Len mengembalikan jumlah token yang sudah tercache dalam sesi.
func (s *CompiledDecoderSession) Len() int64 {
	if s == nil {
		return 0
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.state == nil {
		return 0
	}
	return s.state.Len()
}

// Reset membuang seluruh cache sesi dan mengembalikan sesi ke
// keadaan kosong (langkah berikutnya adalah prefill baru). Graph
// terkompilasi per spesialisasi dipertahankan.
func (s *CompiledDecoderSession) Reset() error {
	if s == nil {
		return fmt.Errorf("%w: nil compiled decoder session", errs.ErrInvalidArgument)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return fmt.Errorf("%w: compiled decoder session is closed", errs.ErrInvalidState)
	}
	next, err := transformer.NewKVState(len(s.model.Blocks))
	if err != nil {
		return err
	}
	old := s.state
	s.state = next
	s.batch = 0
	return old.Close()
}

// Close melepas cache sesi dan menghentikan sesi compiler internal.
// Close berulang aman; model dan parameter pemanggil tidak ditutup.
func (s *CompiledDecoderSession) Close() error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return nil
	}
	s.closed = true
	state := s.state
	s.state = nil
	compilerSession := s.compilerS
	s.mu.Unlock()
	var firstErr error
	if state != nil {
		if err := state.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	if compilerSession != nil {
		if err := compilerSession.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

func (s *CompiledDecoderSession) checkOpenLocked() error {
	if s.closed {
		return fmt.Errorf("%w: compiled decoder session is closed", errs.ErrInvalidState)
	}
	return nil
}

// Step menjalankan satu langkah prefill/decode untuk token baru
// berbentuk int64 [batch, seq] dan mengembalikan tensor logits
// [batch, seq, vocab] yang dimiliki pemanggil (owned: pemanggil
// wajib menutupnya). Tensor tokens adalah pinjaman (borrowed):
// sesi membacanya selama panggilan ini saja, tidak pernah menutup
// atau menyimpannya, dan pemanggil tetap pemiliknya — aman dipakai
// ulang untuk langkah berikutnya setelah Step kembali. Langkah pertama pada
// sesi kosong adalah prefill; langkah berikutnya memakai cache sesi
// dengan offset posisi absolut sebesar Len sebelum panggilan.
// State hanya berubah bila langkah berhasil penuh: pada error atau
// pembatalan konteks, cache dan panjang sesi tidak berubah dan
// pemanggil boleh mencoba lagi atau menutup sesi.
func (s *CompiledDecoderSession) Step(ctx context.Context, tokens *tensor.Tensor) (*tensor.Tensor, error) {
	if s == nil {
		return nil, fmt.Errorf("%w: nil compiled decoder session", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if tokens == nil {
		return nil, fmt.Errorf("%w: decoder step tokens are required", errs.ErrInvalidArgument)
	}
	tokenMeta, err := tokens.Metadata()
	if err != nil {
		return nil, fmt.Errorf("%w: decoder step tokens metadata: %v", errs.ErrInvalidArgument, err)
	}
	tokenDims := tokenMeta.Shape().Dims()
	if tokenMeta.DType() != dtype.Int64 || len(tokenDims) != 2 || tokenDims[0] <= 0 || tokenDims[1] <= 0 {
		return nil, fmt.Errorf("%w: decoder step tokens shape/dtype %v/%s, want int64 [batch, seq] positive", errs.ErrInvalidShape, tokenDims, tokenMeta.DType())
	}
	batch, seqLen := tokenDims[0], tokenDims[1]

	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.checkOpenLocked(); err != nil {
		return nil, err
	}
	if s.batch != 0 && s.batch != batch {
		return nil, fmt.Errorf("%w: decoder step batch %d does not match session batch %d", errs.ErrInvalidArgument, batch, s.batch)
	}
	startPos := s.state.Len()
	newLength := startPos + seqLen
	if newLength > s.arch.MaxSeqLen {
		return nil, fmt.Errorf("%w: decoder step at cached length %d + %d tokens exceeds max_seq_len %d", errs.ErrResourceExhausted, startPos, seqLen, s.arch.MaxSeqLen)
	}
	contract := DecoderLoweringContract{
		Architecture:   s.arch,
		Specialization: DecoderSpecialization{Batch: batch, SeqLen: seqLen, KVLength: newLength, DType: s.dtype},
	}
	entry, err := s.stepGraph(ctx, contract)
	if err != nil {
		return nil, err
	}
	cosTensor, sinTensor, err := s.ropeSliceLocked(startPos, seqLen)
	if err != nil {
		return nil, err
	}
	defer func() {
		_ = cosTensor.Close()
		_ = sinTensor.Close()
	}()
	runInputs, err := SeedParameterInputs(entry.compiled.Graph, entry.paramsByID)
	if err != nil {
		return nil, err
	}
	runInputs[entry.inputs.Tokens.ID] = tokens
	runInputs[entry.inputs.RopeCosine.ID] = cosTensor
	runInputs[entry.inputs.RopeSine.ID] = sinTensor
	if contract.Specialization.IsDecode() {
		for layer := range entry.inputs.KVKeys {
			layerState := s.state.Layer(layer)
			if layerState == nil || layerState.Key == nil || layerState.Value == nil {
				return nil, fmt.Errorf("%w: decoder session cache layer %d missing at length %d", errs.ErrInvalidState, layer, startPos)
			}
			runInputs[entry.inputs.KVKeys[layer].ID] = layerState.Key
			runInputs[entry.inputs.KVValues[layer].ID] = layerState.Value
		}
	}
	outs, _, err := s.compilerS.Run(ctx, entry.compiled, runInputs)
	if err != nil {
		return nil, err
	}
	logits, ok := outs[entry.logitsOut]
	if !ok || logits == nil {
		closeKVOutputs(entry, outs, nil)
		return nil, fmt.Errorf("%w: decoder step graph produced no logits output", errs.ErrInvalidState)
	}
	entries := make([]*transformer.LayerKVState, len(entry.kvKeyOuts))
	for layer := range entries {
		keyTensor, keyOK := outs[entry.kvKeyOuts[layer]]
		valueTensor, valueOK := outs[entry.kvValueOuts[layer]]
		if !keyOK || !valueOK || keyTensor == nil || valueTensor == nil {
			closeKVOutputs(entry, outs, nil)
			_ = logits.Close()
			return nil, fmt.Errorf("%w: decoder step graph missing KV output layer %d", errs.ErrInvalidState, layer)
		}
		entries[layer] = &transformer.LayerKVState{Key: keyTensor, Value: valueTensor}
	}
	nextState, err := transformer.NewKVStateFromEntries(entries, newLength)
	if err != nil {
		for _, layer := range entries {
			_ = layer.Key.Close()
			_ = layer.Value.Close()
		}
		_ = logits.Close()
		return nil, fmt.Errorf("%w: commit compiled decoder cache: %v", errs.ErrInvalidState, err)
	}
	oldState := s.state
	s.state = nextState
	s.batch = batch
	_ = oldState.Close()
	return logits, nil
}

// stepGraph membangun (atau mengambil dari cache sesi) graph
// terkompilasi untuk satu spesialisasi langkah. Kegagalan kompilasi
// tidak menyimpan entri apa pun.
func (s *CompiledDecoderSession) stepGraph(ctx context.Context, contract DecoderLoweringContract) (*decoderStepGraph, error) {
	key := contract.Specialization.Key()
	if entry, ok := s.graphs[key]; ok {
		return entry, nil
	}
	builder := NewBuilder("decoder-step-" + key)
	inputs, err := contract.LowerInputs(builder, s.params)
	if err != nil {
		return nil, err
	}
	logits, kvKeys, kvValues := builder.DecoderModelWithKV(s.model, contract, inputs)
	if logits == nil {
		return nil, builder.err
	}
	entry := &decoderStepGraph{inputs: inputs}
	entry.logitsOut = builder.Output(logits).ID
	for _, kvKey := range kvKeys {
		entry.kvKeyOuts = append(entry.kvKeyOuts, builder.Output(kvKey).ID)
	}
	for _, kvValue := range kvValues {
		entry.kvValueOuts = append(entry.kvValueOuts, builder.Output(kvValue).ID)
	}
	graph, err := builder.Build()
	if err != nil {
		return nil, err
	}
	// Pipeline optimasi default (T33.4, opt-in) dengan precondition
	// eksplisit: graph sudah lolos Build (output terinferensi penuh).
	// Pipeline transaksional — kegagalan pass apa pun membatalkan
	// kompilasi dan tidak ada entri cache yang disimpan, sehingga
	// state sesi tidak pernah berubah akibat kegagalan optimasi.
	// Paritas diferensial terhadap graph referensi dan eager dipin
	// oleh TestDecoderStepGraphPipelineDifferential dan
	// TestCompiledDecoderSessionOptimizedParity.
	if s.optimize {
		if _, err := compiler.RunPipeline(graph, &compiler.PassConfig{}); err != nil {
			return nil, fmt.Errorf("optimize decoder step graph %q: %w", key, err)
		}
	}
	compiled, err := s.compilerS.Compile(ctx, graph)
	if err != nil {
		return nil, err
	}
	entry.compiled = compiled
	entry.paramsByID = make(map[compiler.ValueID]*nn.Parameter, len(inputs.Parameters))
	for logical, value := range inputs.Parameters {
		entry.paramsByID[value.ID] = s.params[logical]
	}
	s.graphs[key] = entry
	return entry, nil
}
