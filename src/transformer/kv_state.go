package transformer

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// LayerKVState menyimpan tensor key dan value satu layer dari state KV
// inkremental. Layout tensor mengikuti layout internal attention:
// [batch, kvHeads, sequence, headDim]. Tensor dimiliki oleh KVState yang
// menampungnya; pemakai tidak boleh menutup atau memutasi tensor ini di
// luar pemiliknya. Entri kosong (kedua tensor nil) berarti layer belum
// memiliki token tercache.
type LayerKVState struct {
	Key   *tensor.Tensor
	Value *tensor.Tensor
}

func (s *LayerKVState) empty() bool {
	return s == nil || (s.Key == nil && s.Value == nil)
}

func (s *LayerKVState) close() error {
	if s == nil {
		return nil
	}
	var firstErr error
	if s.Key != nil {
		if err := s.Key.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		s.Key = nil
	}
	if s.Value != nil {
		if err := s.Value.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		s.Value = nil
	}
	return firstErr
}

func closeLayerStates(entries []*LayerKVState) {
	for _, entry := range entries {
		_ = entry.close()
	}
}

// KVState adalah state key/value per layer untuk forward inkremental
// DecoderOnlyModel (T30.1). State dimiliki oleh satu stream generation:
// tidak aman dipakai bersamaan dari banyak goroutine, dan tidak boleh
// dipakai ulang lintas model/revisi yang tidak cocok (jumlah layer,
// batch, heads, headDim, dan dtype divalidasi pada setiap forward).
// Perubahan state bersifat transaksional: state hanya berubah bila satu
// langkah forward berhasil penuh.
type KVState struct {
	layers []*LayerKVState
	length int64
	closed bool
}

// NewKVState membuat state KV kosong untuk model dengan numLayers layer.
func NewKVState(numLayers int) (*KVState, error) {
	if numLayers <= 0 {
		return nil, fmt.Errorf("%w: KV state needs positive layer count, got %d", errs.ErrInvalidArgument, numLayers)
	}
	return &KVState{layers: make([]*LayerKVState, numLayers)}, nil
}

// NewKVStateFromEntries membangun state dari entri layer yang sudah ada
// (misalnya rekonstruksi dari generation.KVCache pada jalur prefix T30.1).
// Kepemilikan tensor pada entries berpindah ke state hanya bila konstruksi
// berhasil; pada error pemanggil tetap pemiliknya. Semua entri terisi wajib
// memiliki panjang sequence yang sama dengan length dan bentuk
// [batch, kvHeads, length, headDim] yang konsisten antar layer.
func NewKVStateFromEntries(entries []*LayerKVState, length int64) (*KVState, error) {
	if len(entries) == 0 {
		return nil, fmt.Errorf("%w: KV state needs at least one layer entry", errs.ErrInvalidArgument)
	}
	if length < 0 {
		return nil, fmt.Errorf("%w: negative KV state length %d", errs.ErrInvalidArgument, length)
	}
	var refDims []int64
	var refType dtype.DType
	for i, entry := range entries {
		if entry.empty() {
			if length > 0 {
				return nil, fmt.Errorf("%w: KV state layer %d is empty at length %d", errs.ErrInvalidState, i, length)
			}
			continue
		}
		if entry.Key == nil || entry.Value == nil {
			return nil, fmt.Errorf("%w: KV state layer %d has only one of key/value tensors", errs.ErrInvalidState, i)
		}
		for name, t := range map[string]*tensor.Tensor{"key": entry.Key, "value": entry.Value} {
			dims, dt, err := tensorDims(t)
			if err != nil {
				return nil, err
			}
			if len(dims) != 4 || dims[2] != length {
				return nil, fmt.Errorf("%w: KV state layer %d %s shape %v does not match length %d", errs.ErrInvalidShape, i, name, dims, length)
			}
			if refDims == nil {
				refDims, refType = dims, dt
				continue
			}
			if dt != refType || dims[0] != refDims[0] || dims[1] != refDims[1] || dims[3] != refDims[3] {
				return nil, fmt.Errorf("%w: KV state layer %d %s shape %v dtype %s inconsistent with first layer", errs.ErrInvalidShape, i, name, dims, dt)
			}
		}
	}
	layers := make([]*LayerKVState, len(entries))
	copy(layers, entries)
	return &KVState{layers: layers, length: length}, nil
}

// Len mengembalikan jumlah token yang sudah tercache di semua layer.
func (s *KVState) Len() int64 {
	if s == nil {
		return 0
	}
	return s.length
}

// Layers mengembalikan jumlah layer state.
func (s *KVState) Layers() int {
	if s == nil {
		return 0
	}
	return len(s.layers)
}

// Layer mengembalikan entri layer ke-i (nil bila belum ada). Tensor pada
// entri yang dikembalikan tetap dimiliki state; jangan ditutup atau
// dimutasi oleh pemakai.
func (s *KVState) Layer(i int) *LayerKVState {
	if s == nil || i < 0 || i >= len(s.layers) {
		return nil
	}
	return s.layers[i]
}

// Close melepas semua tensor tercache. Close berulang aman.
func (s *KVState) Close() error {
	if s == nil || s.closed {
		return nil
	}
	s.closed = true
	var firstErr error
	for _, entry := range s.layers {
		if err := entry.close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	s.layers = nil
	s.length = 0
	return firstErr
}

func (s *KVState) checkUsable() error {
	if s == nil {
		return fmt.Errorf("%w: nil KV state", errs.ErrInvalidArgument)
	}
	if s.closed {
		return fmt.Errorf("%w: KV state is closed", errs.ErrInvalidState)
	}
	return nil
}

// commit mengganti seluruh entri layer dengan nexts (kepemilikan berpindah
// ke state; entri lama ditutup) dan menetapkan panjang sequence baru.
func (s *KVState) commit(nexts []*LayerKVState, newLength int64) {
	for i, entry := range s.layers {
		_ = entry.close()
		s.layers[i] = nexts[i]
	}
	s.length = newLength
}

// prevSeqLen mengembalikan panjang sequence tercache dari entri layer
// sebelumnya (0 bila kosong).
func prevSeqLen(prev *LayerKVState) int64 {
	if prev.empty() {
		return 0
	}
	dims, _, err := tensorDims(prev.Key)
	if err != nil || len(dims) != 4 {
		return 0
	}
	return dims[2]
}

// validatePrevEntry memeriksa entri tercache terhadap bentuk yang
// diharapkan attention untuk panggilan berikutnya.
func validatePrevEntry(prev *LayerKVState, batch, kvHeads, headDim int64, elementType dtype.DType, wantSeq int64) error {
	if prev.empty() {
		return nil
	}
	if prev.Key == nil || prev.Value == nil {
		return fmt.Errorf("%w: cached KV entry has only one of key/value tensors", errs.ErrInvalidState)
	}
	for name, t := range map[string]*tensor.Tensor{"key": prev.Key, "value": prev.Value} {
		dims, dt, err := tensorDims(t)
		if err != nil {
			return err
		}
		if len(dims) != 4 || dims[0] != batch || dims[1] != kvHeads || dims[2] != wantSeq || dims[3] != headDim {
			return fmt.Errorf("%w: cached %s shape %v does not match batch %d, kv heads %d, cached length %d, head dim %d", errs.ErrInvalidShape, name, dims, batch, kvHeads, wantSeq, headDim)
		}
		if dt != elementType {
			return fmt.Errorf("%w: cached %s dtype %s does not match model dtype %s", errs.ErrUnsupportedDType, name, dt, elementType)
		}
	}
	return nil
}

// forwardWithOffset menerapkan RoPE dengan baris tabel mulai startPos.
// Forward memanggil varian ini dengan startPos=0.
func (r *RotaryEmbedding) forwardWithOffset(ctx *nn.Context, input *autograd.Variable, startPos int64) (*autograd.Variable, error) {
	if r == nil || r.ModuleBase == nil || ctx == nil {
		return nil, errs.ErrInvalidArgument
	}
	if startPos < 0 {
		return nil, fmt.Errorf("%w: negative RoPE start position %d", errs.ErrInvalidArgument, startPos)
	}
	value, err := input.Value()
	if err != nil {
		return nil, err
	}
	defer value.Close()
	dims, elementType, err := tensorDims(value)
	if err != nil {
		return nil, err
	}
	length, pairs := int64(0), r.HeadDim/2
	if len(dims) == 4 {
		length = dims[2]
	}
	if len(dims) != 4 || dims[3] != r.HeadDim || startPos > r.MaxLength || length > r.MaxLength-startPos {
		return nil, fmt.Errorf("%w: RoPE input %v at start position %d exceeds configured [*, *, %d, %d]", errs.ErrInvalidShape, dims, startPos, r.MaxLength, r.HeadDim)
	}
	cosineValues, err := sliceBufferRange(r.Cosine, startPos, length)
	if err != nil {
		return nil, err
	}
	sineValues, err := sliceBufferRange(r.Sine, startPos, length)
	if err != nil {
		return nil, err
	}
	cosineTensor, err := floatTensor(elementType, []int64{length, pairs}, cosineValues)
	if err != nil {
		return nil, err
	}
	sineTensor, err := floatTensor(elementType, []int64{length, pairs}, sineValues)
	if err != nil {
		_ = cosineTensor.Close()
		return nil, err
	}
	cosine, err := variableFromTensor(ctx, cosineTensor, false)
	if err != nil {
		_ = sineTensor.Close()
		return nil, err
	}
	sine, err := variableFromTensor(ctx, sineTensor, false)
	if err != nil {
		return nil, err
	}
	// nn.RoPE menghitung posisi dari indeks data multi-head, sehingga setiap
	// head harus diproses sebagai irisan satu head agar posisinya tidak bergeser.
	batch, heads := dims[0], dims[1]
	grouped, err := nn.Reshape(ctx, input, batch*heads, 1, length, r.HeadDim)
	if err != nil {
		return nil, err
	}
	rotated, err := nn.RoPE(ctx, grouped, cosine, sine)
	if err != nil {
		return nil, err
	}
	return nn.Reshape(ctx, rotated, batch, heads, length, r.HeadDim)
}

// sliceBufferRange membaca baris [start, start+length) dari buffer dua
// dimensi pasangan RoPE sebagai nilai float64.
func sliceBufferRange(buffer *nn.Buffer, start, length int64) ([]float64, error) {
	value := buffer.Value()
	if value == nil {
		return nil, errs.ErrInvalidState
	}
	metadata, err := value.Metadata()
	if err != nil {
		return nil, err
	}
	dims := metadata.Shape().Dims()
	if len(dims) != 2 || start < 0 || length < 0 || start+length > dims[0] {
		return nil, errs.ErrInvalidState
	}
	pairs := dims[1]
	count := int(length * pairs)
	// Baca hanya rentang yang diminta lewat view Narrow: membaca seluruh
	// tensor (tabel RoPE sebesar maxSeqLen) untuk satu posisi adalah
	// sumber churn alokasi dominan pada decode inkremental.
	view, err := value.Narrow(0, start, length)
	if err != nil {
		return nil, err
	}
	defer view.Close()
	if metadata.DType() == dtype.Float64 {
		values, err := tensor.Read[float64](view)
		if err != nil {
			return nil, err
		}
		if len(values) != count {
			return nil, errs.ErrInvalidState
		}
		return values, nil
	}
	items, err := tensor.Read[float32](view)
	if err != nil {
		return nil, err
	}
	if len(items) != count {
		return nil, errs.ErrInvalidState
	}
	values := make([]float64, count)
	for index := 0; index < count; index++ {
		values[index] = float64(items[index])
	}
	return values, nil
}

// forwardWithOffset menambahkan vektor posisi terpelajar yang dimulai pada
// baris startPos. Forward memanggil varian ini dengan startPos=0.
func (e *LearnedPositionEmbedding) forwardWithOffset(ctx *nn.Context, input *autograd.Variable, startPos int64) (*autograd.Variable, error) {
	if e == nil || e.ModuleBase == nil || ctx == nil || ctx.Tape == nil {
		return nil, errs.ErrInvalidArgument
	}
	if startPos < 0 {
		return nil, fmt.Errorf("%w: negative learned position start %d", errs.ErrInvalidArgument, startPos)
	}
	value, err := input.Value()
	if err != nil {
		return nil, err
	}
	dims, _, err := tensorDims(value)
	_ = value.Close()
	if err != nil {
		return nil, err
	}
	if len(dims) != 3 || dims[2] != e.Dim {
		return nil, fmt.Errorf("%w: learned position input %v, want [batch, time, %d]", errs.ErrInvalidShape, dims, e.Dim)
	}
	batch, length := dims[0], dims[1]
	if length > e.MaxLength-startPos {
		return nil, fmt.Errorf("%w: sequence length %d at start position %d exceeds learned position max %d", errs.ErrInvalidShape, length, startPos, e.MaxLength)
	}
	indices := make([]int64, int(batch*length))
	for b := int64(0); b < batch; b++ {
		for t := int64(0); t < length; t++ {
			indices[b*length+t] = startPos + t
		}
	}
	indexTensor, err := ctx.NewTensor(dtype.Int64, batch*length)
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(indexTensor, indices); err != nil {
		_ = indexTensor.Close()
		return nil, err
	}
	flat, err := variableFromTensor(ctx, indexTensor, false)
	if err != nil {
		return nil, err
	}
	weight, err := ctx.Variable(e.Weight)
	if err != nil {
		return nil, err
	}
	embedded, err := nn.Embedding(ctx, weight, flat)
	if err != nil {
		return nil, err
	}
	positioned, err := nn.Reshape(ctx, embedded, batch, length, e.Dim)
	if err != nil {
		return nil, err
	}
	return ctx.Tape.Add(input, positioned)
}
