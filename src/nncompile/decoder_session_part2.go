package nncompile

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// maxDecoderStepGraphs adalah batas cache graph per spesialisasi sesi.
const maxDecoderStepGraphs = 64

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
	// Jalur terbucket (ADR-0022): hanya langkah decode (ada cache) dan
	// hanya bila tensor cache state kontigu ber-offset 0; selain itu
	// jalur exact lama. Kapasitas adalah bucket pow2 untuk panjang baru.
	bucketed := false
	var kvCapacity int64
	if startPos > 0 && !s.exactShapes && s.bucketStateContiguousLocked() {
		kvCapacity = decoderKVBucket(newLength)
		bucketed = true
	}
	contract := DecoderLoweringContract{
		Architecture:   s.arch,
		Specialization: DecoderSpecialization{Batch: batch, SeqLen: seqLen, KVLength: newLength, DType: s.dtype, KVCapacity: kvCapacity},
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
		if bucketed {
			// Tensor terpadu dan masker adalah milik transien langkah ini;
			// defer menutupnya pada semua jalur keluar (sukses/gagal)
			// setelah tidak lagi dibutuhkan eksekusi graph.
			var transient []*tensor.Tensor
			defer func() {
				for _, t := range transient {
					_ = t.Close()
				}
			}()
			for layer := range entry.inputs.KVKeys {
				layerState := s.state.Layer(layer)
				if layerState == nil || layerState.Key == nil || layerState.Value == nil {
					return nil, fmt.Errorf("%w: decoder session cache layer %d missing at length %d", errs.ErrInvalidState, layer, startPos)
				}
				paddedKey, err := padKVExactToCapacity(layerState.Key, kvCapacity)
				if err != nil {
					return nil, fmt.Errorf("pad decoder cache key layer %d: %w", layer, err)
				}
				transient = append(transient, paddedKey)
				paddedValue, err := padKVExactToCapacity(layerState.Value, kvCapacity)
				if err != nil {
					return nil, fmt.Errorf("pad decoder cache value layer %d: %w", layer, err)
				}
				transient = append(transient, paddedValue)
				runInputs[entry.inputs.KVKeys[layer].ID] = paddedKey
				runInputs[entry.inputs.KVValues[layer].ID] = paddedValue
			}
			maskTensor, err := buildBucketedAttentionMask(s.dtype, batch, seqLen, startPos, kvCapacity)
			if err != nil {
				return nil, fmt.Errorf("build bucketed attention mask: %w", err)
			}
			transient = append(transient, maskTensor)
			if entry.inputs.AttentionMask == nil {
				return nil, fmt.Errorf("%w: bucketed decoder step graph has no attention mask input", errs.ErrInvalidState)
			}
			runInputs[entry.inputs.AttentionMask.ID] = maskTensor
		} else {
			for layer := range entry.inputs.KVKeys {
				layerState := s.state.Layer(layer)
				if layerState == nil || layerState.Key == nil || layerState.Value == nil {
					return nil, fmt.Errorf("%w: decoder session cache layer %d missing at length %d", errs.ErrInvalidState, layer, startPos)
				}
				runInputs[entry.inputs.KVKeys[layer].ID] = layerState.Key
				runInputs[entry.inputs.KVValues[layer].ID] = layerState.Value
			}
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
		if bucketed {
			// Output graph berkapasitas direpack ke bentuk exact kanonis;
			// tensor output graph ditutup di sini karena byte-nya sudah
			// disalin (atau langkah ini gagal dan tidak ada yang dikomit).
			repackedKey, repackErr := repackBucketedKV(keyTensor, startPos, kvCapacity, newLength)
			if repackErr == nil {
				var repackedValue *tensor.Tensor
				repackedValue, repackErr = repackBucketedKV(valueTensor, startPos, kvCapacity, newLength)
				if repackErr == nil {
					entries[layer] = &transformer.LayerKVState{Key: repackedKey, Value: repackedValue}
				} else {
					_ = repackedKey.Close()
				}
			}
			_ = keyTensor.Close()
			_ = valueTensor.Close()
			if repackErr != nil {
				for _, built := range entries {
					if built != nil {
						_ = built.Key.Close()
						_ = built.Value.Close()
					}
				}
				_ = logits.Close()
				return nil, fmt.Errorf("repack bucketed decoder cache layer %d: %w", layer, repackErr)
			}
			continue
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
	// Cache spesialisasi dibatasi: key memuat batch/seq/kv sehingga sesi
	// yang di-Reset dengan bentuk selalu baru akan menumbuhkan peta tanpa
	// batas. Saat penuh, seluruh cache dibuang (entri adalah plan murni
	// tanpa resource yang harus ditutup di sini).
	if len(s.graphs) >= maxDecoderStepGraphs {
		s.graphs = make(map[string]*decoderStepGraph)
	}
	s.graphs[key] = entry
	return entry, nil
}
