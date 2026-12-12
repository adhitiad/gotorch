package inference

import (
	"context"
	"fmt"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
)

// Trim menutup semua entry idle. Entry aktif (refcount > 0) tidak disentuh,
// sehingga aman dipanggil saat sesi/model ditutup.
func (c *TensorMaterializationCache) Trim() {
	if c == nil {
		return
	}
	c.mu.Lock()
	var dead []*RefCountedTensor
	for name := range c.idle {
		if item, ok := c.items[name]; ok {
			dead = append(dead, item)
			delete(c.items, name)
		}
		delete(c.idle, name)
	}
	c.idleOrder = nil
	c.idleBytes = 0
	c.mu.Unlock()
	for _, e := range dead {
		e.releaseReservation()
		e.destroy()
	}
}

// IdleBytes mengembalikan total byte entry idle yang sedang ditahan.
func (c *TensorMaterializationCache) IdleBytes() int64 {
	if c == nil {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.idleBytes
}

// Len mengembalikan jumlah entry cache (aktif + idle).
func (c *TensorMaterializationCache) Len() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.items)
}

// prefetchSourcesSequential mematerialisasi semua sumber secara berurutan
// (urut nama tensor GGUF) dan menahan satu ref pin per sumber di cache.
// Caller wajib melepas pin lewat Release(name) setelah bind selesai.
func prefetchSourcesSequential(ctx context.Context, cache *TensorMaterializationCache, sources map[string]TensorSource) error {
	if cache == nil {
		return errs.ErrInvalidArgument
	}
	names := make([]string, 0, len(sources))
	bySourceName := make(map[string]TensorSource, len(sources))
	for _, src := range sources {
		names = append(names, src.Name())
		bySourceName[src.Name()] = src
	}
	sort.Strings(names)
	pinned := make([]string, 0, len(names))
	for _, name := range names {
		if _, err := cache.Acquire(ctx, bySourceName[name]); err != nil {
			for _, p := range pinned {
				_ = cache.Release(p)
			}
			return fmt.Errorf("prefetch tensor %q: %w", name, err)
		}
		pinned = append(pinned, name)
	}
	return nil
}

// MappedPackedBytes mengembalikan view packed bytes tanpa salinan bila sumber
// GGUF ter-map read-only. View read-only dan hanya valid selama file hidup.
func (s *GGUFTensorSource) MappedPackedBytes() ([]byte, bool, error) {
	if s == nil || s.file == nil {
		return nil, false, fmt.Errorf("%w: tensor source is not initialized", errs.ErrInvalidState)
	}
	return s.file.MappedTensorBytes(s.name)
}

// DotPackedFloat32 menghitung dot product memakai jalur packed-quantized terbatas
// (decode per blok, tanpa materialisasi tensor float32 penuh) bila tipe GGML didukung.
// Jika tidak didukung, caller harus memakai fallback materialisasi eksplisit.
func (s *GGUFTensorSource) DotPackedFloat32(ctx context.Context, input []float32) (float64, bool, error) {
	if s == nil || s.file == nil {
		return 0, false, fmt.Errorf("%w: tensor source is not initialized", errs.ErrInvalidState)
	}
	if ctx == nil {
		return 0, false, errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return 0, false, err
	}
	info, ok := s.file.Tensor(s.name)
	if !ok {
		return 0, false, fmt.Errorf("%w: GGUF tensor %q", errs.ErrInvalidArgument, s.name)
	}
	packed, mapped, err := s.file.MappedTensorBytes(s.name)
	if err != nil {
		return 0, false, err
	}
	if !mapped {
		packed, err = s.file.TensorBytes(s.name)
		if err != nil {
			return 0, false, err
		}
	}
	out, err := interop.DotGGMLTensorFloat32Context(ctx, input, info.Type, packed)
	if err != nil {
		// Fallback eksplisit: caller boleh materialisasi penuh bila perlu.
		return 0, false, err
	}
	return out, true, nil
}

// MatVecPackedFloat32 menghitung input @ W^T untuk tensor rank-2 memakai
// jalur packed terbatas. Bila source mmap tersedia, baris dibaca sebagai
// view (tanpa salinan penuh tensor). Bila tidak, baris dibaca bounded ke
// buffer yang dipakai ulang. Seluruh matriks tidak pernah didekuantisasi
// maupun disalin sebagai float penuh. Bila tipe/shape tidak didukung jalur
// packed, fungsi mengembalikan usedPacked=false beserta error agar caller
// memakai fallback materialisasi eksplisit.
func (s *GGUFTensorSource) MatVecPackedFloat32(ctx context.Context, input []float32) ([]float32, bool, error) {
	if s == nil || s.file == nil {
		return nil, false, fmt.Errorf("%w: tensor source is not initialized", errs.ErrInvalidState)
	}
	if ctx == nil {
		return nil, false, errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return nil, false, err
	}
	info, ok := s.file.Tensor(s.name)
	if !ok {
		return nil, false, fmt.Errorf("%w: GGUF tensor %q", errs.ErrInvalidArgument, s.name)
	}
	if len(info.Dimensions) != 2 {
		return nil, false, fmt.Errorf("%w: packed matvec requires rank-2 tensor, got rank %d", errs.ErrInvalidArgument, len(info.Dimensions))
	}
	inSize := int64(info.Dimensions[0])
	outSize := int64(info.Dimensions[1])
	if int64(len(input)) != inSize {
		return nil, false, fmt.Errorf("%w: packed matvec input size %d, want %d", errs.ErrInvalidArgument, len(input), inSize)
	}
	rowBytes, err := interop.GGMLTensorBytes(info.Type, inSize)
	if err != nil {
		return nil, false, err
	}
	mapped, hasMapped, err := s.file.MappedTensorBytes(s.name)
	if err != nil {
		return nil, false, err
	}
	var rowBuf []byte
	if !hasMapped {
		rowBuf = make([]byte, rowBytes)
	}
	out := make([]float32, outSize)
	for row := int64(0); row < outSize; row++ {
		// Periksa ctx per baris: tanpa ini cancel di tengah matriks
		// besar tidak berpengaruh sampai seluruh loop selesai, dan
		// fungsi dapat melaporkan sukses sesudah pembatalan.
		if err := ctx.Err(); err != nil {
			return nil, false, err
		}
		var rowView []byte
		if hasMapped {
			if rowBytes > 0 && row > (int64(^uint64(0)>>1))/rowBytes {
				return nil, false, fmt.Errorf("%w: GGUF tensor %q row offset overflow", errs.ErrShapeOverflow, s.name)
			}
			off := row * rowBytes
			end := off + rowBytes
			if off < 0 || end < off || end > int64(len(mapped)) {
				return nil, false, fmt.Errorf("%w: GGUF tensor %q row %d mapped range out of bounds", errs.ErrOutOfBounds, s.name, row)
			}
			rowView = mapped[off:end]
		} else {
			if err := s.file.ReadTensorRow(s.name, row, rowBuf); err != nil {
				return nil, false, err
			}
			rowView = rowBuf
		}
		dot, err := interop.DotGGMLTensorFloat32Context(ctx, input, info.Type, rowView)
		if err != nil {
			return nil, false, err
		}
		out[row] = float32(dot)
	}
	if err := ctx.Err(); err != nil {
		return nil, false, err
	}
	return out, true, nil
}
