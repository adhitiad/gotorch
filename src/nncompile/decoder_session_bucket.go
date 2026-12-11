package nncompile

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

// File ini mengimplementasikan sisi runtime jalur KV terbucket sesi
// decoder terkompilasi (ADR-0022): padding cache exact ke kapasitas
// bucket, konstruksi masker atensi lengkap per langkah, dan repacking
// output graph berkapasitas kembali ke panjang sejati. State kanonis
// sesi tetap transformer.KVState exact-length; tensor terpadu di sini
// hanya pinjaman transien selama satu Step.

// kvHeadSliceBytes mengembalikan byte segmen satu (batch, head) pada
// tensor KV rank-4 [batch, heads, length, headDim] kontigu untuk length
// posisi: segmen (b, h) menempati ((b*heads+h)*length .. +length) *
// headDim*elemSize. Copy per-(batch,head) wajib karena posisi sequence
// tidak kontigu lintas batch/head.
func kvHeadSliceBytes(dims []int64, dt dtype.DType, length int64) (int64, error) {
	if len(dims) != 4 {
		return 0, fmt.Errorf("%w: KV tensor rank %d, want 4", errs.ErrInvalidShape, len(dims))
	}
	elemSize, err := dt.Size()
	if err != nil {
		return 0, err
	}
	perPosition, err := checkedDecoderMul(dims[3], elemSize)
	if err != nil {
		return 0, err
	}
	return checkedDecoderMul(perPosition, length)
}

// kvCopySlices menyalin segmen per-(batch,head) antara dua tensor KV
// kontigu dari panjang srcLength ke dstLength, dimulai pada posisi
// srcStart di sumber dan dstStart di tujuan. Semua offset dihitung dari
// layout [batch, heads, length, headDim] masing-masing tensor.
func kvCopySlices(dst *tensor.Tensor, dstDims []int64, dstStart int64, src *tensor.Tensor, srcDims []int64, srcStart, count int64) error {
	if count < 0 || dstDims[0] != srcDims[0] || dstDims[1] != srcDims[1] || dstDims[3] != srcDims[3] {
		return fmt.Errorf("%w: KV slice copy shape mismatch dst=%v src=%v", errs.ErrInvalidShape, dstDims, srcDims)
	}
	if count == 0 {
		return nil
	}
	dstMeta, err := dst.Metadata()
	srcMeta, err2 := src.Metadata()
	if err != nil || err2 != nil {
		if err != nil {
			return err
		}
		return err2
	}
	segmentBytes, err := kvHeadSliceBytes(dstDims, dstMeta.DType(), count)
	if err != nil {
		return err
	}
	dstPosBytes, err := kvHeadSliceBytes(dstDims, dstMeta.DType(), dstStart)
	if err != nil {
		return err
	}
	srcPosBytes, err := kvHeadSliceBytes(srcDims, srcMeta.DType(), srcStart)
	if err != nil {
		return err
	}
	dstStride, err := kvHeadSliceBytes(dstDims, dstMeta.DType(), dstDims[2])
	if err != nil {
		return err
	}
	srcStride, err := kvHeadSliceBytes(srcDims, srcMeta.DType(), srcDims[2])
	if err != nil {
		return err
	}
	dstStorage, err := kvStorage(dst)
	if err != nil {
		return err
	}
	srcStorage, err := kvStorage(src)
	if err != nil {
		return err
	}
	batches, heads := dstDims[0], dstDims[1]
	for b := int64(0); b < batches; b++ {
		for h := int64(0); h < heads; h++ {
			segment := b*heads + h
			if err := copyStorageRange(dstStorage, segment*dstStride+dstPosBytes, srcStorage, segment*srcStride+srcPosBytes, segmentBytes); err != nil {
				return err
			}
		}
	}
	return nil
}

// kvTensorContiguous melaporkan apakah tensor KV kontigu dengan offset 0
// (prasyarat copy byte-range langsung pada padding/repack).
func kvTensorContiguous(t *tensor.Tensor) bool {
	if t == nil {
		return false
	}
	meta, err := t.Metadata()
	if err != nil || meta.Layout() != tensor.LayoutContiguous || len(meta.Shape().Dims()) != 4 {
		return false
	}
	_, offset, err := t.Storage()
	return err == nil && offset == 0
}

// copyStorageRange menyalin n byte dari src pada srcOff ke dst pada dstOff
// dengan buffer terbatas. Handle storage adalah pinjaman selama panggilan.
func copyStorageRange(dst storage.Storage, dstOff int64, src storage.Storage, srcOff int64, n int64) error {
	if n < 0 {
		return fmt.Errorf("%w: negative KV copy length %d", errs.ErrInvalidArgument, n)
	}
	buf := make([]byte, 65536)
	for done := int64(0); done < n; {
		chunk := n - done
		if chunk > int64(len(buf)) {
			chunk = int64(len(buf))
		}
		nr, err := src.ReadAt(buf[:chunk], srcOff+done)
		if err != nil {
			return fmt.Errorf("read KV range: %w", err)
		}
		if nr == 0 {
			return fmt.Errorf("%w: KV range read returned no bytes", errs.ErrInvalidState)
		}
		nw, err := dst.WriteAt(buf[:nr], dstOff+done)
		if err != nil {
			return fmt.Errorf("write KV range: %w", err)
		}
		if nw != nr {
			return errs.ErrInvalidState
		}
		done += int64(nr)
	}
	return nil
}

func kvStorage(t *tensor.Tensor) (storage.Storage, error) {
	st, offset, err := t.Storage()
	if err != nil {
		return nil, err
	}
	if offset != 0 {
		return nil, fmt.Errorf("%w: KV tensor offset %d, want 0 for bucket copy", errs.ErrInvalidState, offset)
	}
	return st, nil
}

// padKVExactToCapacity mengalokasikan tensor KV berkapasitas dengan kunci
// sejati src di segmen awal (left-aligned) dan nol di sisanya. Hasil
// dimiliki pemanggil (owned) dan harus ditutup pemanggil.
func padKVExactToCapacity(src *tensor.Tensor, capacity int64) (*tensor.Tensor, error) {
	meta, err := src.Metadata()
	if err != nil {
		return nil, err
	}
	dims := meta.Shape().Dims()
	if len(dims) != 4 || meta.Layout() != tensor.LayoutContiguous {
		return nil, fmt.Errorf("%w: KV padding requires contiguous rank-4 tensor, got shape %v layout %v", errs.ErrInvalidShape, dims, meta.Layout())
	}
	if capacity < dims[2] {
		return nil, fmt.Errorf("%w: KV capacity %d smaller than cached length %d", errs.ErrInvalidArgument, capacity, dims[2])
	}
	paddedDims := []int64{dims[0], dims[1], capacity, dims[3]}
	dst, err := tensor.NewTensor(meta.DType(), paddedDims...)
	if err != nil {
		return nil, err
	}
	if dims[2] == 0 {
		return dst, nil
	}
	if err := kvCopySlices(dst, paddedDims, 0, src, dims, 0, dims[2]); err != nil {
		_ = dst.Close()
		return nil, err
	}
	return dst, nil
}

// repackBucketedKV mengekstrak tensor KV exact-length dari output graph
// terbucket berbentuk [batch, heads, capacity+seq, headDim]: baris sejati
// lama [0:startPos] lalu baris baru pada offset capacity. Hasil dimiliki
// pemanggil (owned); graphOut tetap milik pemanggil dan harus ditutupnya.
func repackBucketedKV(graphOut *tensor.Tensor, startPos, capacity, newLength int64) (*tensor.Tensor, error) {
	meta, err := graphOut.Metadata()
	if err != nil {
		return nil, err
	}
	dims := meta.Shape().Dims()
	seqLen := newLength - startPos
	if len(dims) != 4 || meta.Layout() != tensor.LayoutContiguous || dims[2] != capacity+seqLen {
		return nil, fmt.Errorf("%w: bucketed KV output shape %v, want [batch heads %d headDim] contiguous", errs.ErrInvalidShape, dims, capacity+seqLen)
	}
	dstDims := []int64{dims[0], dims[1], newLength, dims[3]}
	dst, err := tensor.NewTensor(meta.DType(), dstDims...)
	if err != nil {
		return nil, err
	}
	if err := kvCopySlices(dst, dstDims, 0, graphOut, dims, 0, startPos); err != nil {
		_ = dst.Close()
		return nil, err
	}
	if err := kvCopySlices(dst, dstDims, startPos, graphOut, dims, capacity, seqLen); err != nil {
		_ = dst.Close()
		return nil, err
	}
	return dst, nil
}

// maxBucketedMaskElements membatasi alokasi masker atensi bucketed:
// 2^27 float (1 GiB sebagai float64, 512 MiB sebagai float32) adalah
// batas rekayasa yang menahan panic alokasi/OOM fatal pada dimensi
// user-controlled; di atasnya pemanggil menerima ErrResourceExhausted.
const maxBucketedMaskElements = int64(1) << 27

// buildBucketedAttentionMask membuat masker atensi lengkap aditif
// [batch, 1, seqLen, capacity+seqLen]: nilai 0 untuk kunci yang diizinkan,
// -Inf untuk kunci masa depan (kausal absolut) dan slot padding internal
// [startPos, capacity). Hasil dimiliki pemanggil (owned). Dimensi yang
// membuat jumlah elemen melebihi maxBucketedMaskElements ditolak dengan
// ErrResourceExhausted sebelum alokasi apa pun.
func buildBucketedAttentionMask(dt dtype.DType, batch, seqLen, startPos, capacity int64) (*tensor.Tensor, error) {
	total := capacity + seqLen
	count, err := checkedDecoderMul(batch, seqLen)
	if err != nil {
		return nil, err
	}
	count, err = checkedDecoderMul(count, total)
	if err != nil {
		return nil, err
	}
	if count < 0 || count > maxBucketedMaskElements {
		return nil, fmt.Errorf("%w: bucketed attention mask elements %d exceeds limit %d (batch=%d seq=%d capacity=%d)", errs.ErrResourceExhausted, count, maxBucketedMaskElements, batch, seqLen, capacity)
	}
	values := make([]float64, count)
	for b := int64(0); b < batch; b++ {
		for i := int64(0); i < seqLen; i++ {
			absQuery := startPos + i
			rowBase := (b*seqLen + i) * total
			for slot := int64(0); slot < total; slot++ {
				var absKey int64
				valid := true
				if slot < capacity {
					absKey = slot
					valid = slot < startPos
				} else {
					absKey = startPos + (slot - capacity)
				}
				if !valid || absKey > absQuery {
					values[rowBase+slot] = math.Inf(-1)
				}
			}
		}
	}
	dims := []int64{batch, 1, seqLen, total}
	if dt == dtype.Float32 {
		items := make([]float32, len(values))
		for i, v := range values {
			items[i] = float32(v)
		}
		return tensor.From(items, dims...)
	}
	return tensor.From(values, dims...)
}

// bucketStateContiguousLocked melaporkan apakah semua tensor KV state
// saat ini kontigu ber-offset 0 sehingga jalur terbucket dapat dipakai.
func (s *CompiledDecoderSession) bucketStateContiguousLocked() bool {
	if s.state == nil {
		return false
	}
	for layer := 0; layer < s.state.Layers(); layer++ {
		entry := s.state.Layer(layer)
		if entry == nil || entry.Key == nil || entry.Value == nil {
			return false
		}
		if !kvTensorContiguous(entry.Key) || !kvTensorContiguous(entry.Value) {
			return false
		}
	}
	return true
}
