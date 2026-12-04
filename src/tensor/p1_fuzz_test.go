package tensor

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

func FuzzTensorViewIndexNoPanic(f *testing.F) {
	f.Add(int8(2), int8(3), int8(0), int8(0), int8(1), int8(1))
	f.Add(int8(1), int8(1), int8(0), int8(0), int8(0), int8(1))
	f.Add(int8(4), int8(4), int8(1), int8(1), int8(2), int8(2))

	f.Fuzz(func(t *testing.T, r, c, axis, start, end, step int8) {
		rows := int64(r%8) + 1
		cols := int64(c%8) + 1
		if rows <= 0 || cols <= 0 {
			return
		}
		n := rows * cols
		vals := make([]float32, n)
		for i := range vals {
			vals[i] = float32(i)
		}
		tn, err := From(vals, rows, cols)
		if err != nil {
			t.Fatalf("From: %v", err)
		}
		defer tn.Close()

		a := int(axis)
		s := int64(start)
		e := int64(end)
		st := int64(step)
		if st == 0 {
			st = 1
		}
		if v, err := tn.Slice(a, s, e, st); err == nil {
			_ = v.Close()
		}
		if v, err := tn.Narrow(a, s, e-s); err == nil {
			_ = v.Close()
		}
		if v, err := tn.Select(a, s); err == nil {
			_ = v.Close()
		}
		if v, err := tn.Reshape(n); err == nil {
			_ = v.Close()
		}
		if v, err := tn.Transpose(); err == nil {
			_ = v.Close()
		}
		_, _ = At[float32](tn, s%rows, e%cols)
		_ = Set[float32](tn, 1, s%rows, e%cols)

		// metadata/offset juga tidak boleh panic
		md, err := NewMetadata(dtype.Float32, tn.metadata.shape)
		if err == nil {
			_ = md.Validate()
		}
	})
}

func FuzzTensorStridedMixedReadWrite(f *testing.F) {
	f.Add(int8(3), int8(4), int8(0), int8(1), int8(2), int8(1), int8(7))
	f.Add(int8(2), int8(2), int8(1), int8(0), int8(1), int8(1), int8(3))
	f.Add(int8(4), int8(1), int8(0), int8(0), int8(3), int8(1), int8(5))

	f.Fuzz(func(t *testing.T, r, c, axis, start, end, step, val int8) {
		rows := int64(uint8(r)%4) + 1
		cols := int64(uint8(c)%4) + 1
		n := rows * cols
		baseVals := make([]float32, n)
		for i := range baseVals {
			baseVals[i] = float32(i + 1)
		}
		base, err := From(baseVals, rows, cols)
		if err != nil {
			t.Fatalf("From: %v", err)
		}
		defer base.Close()

		views := []*Tensor{base}
		defer func() {
			for _, v := range views[1:] {
				if v != nil {
					_ = v.Close()
				}
			}
		}()

		addView := func(v *Tensor, err error) *Tensor {
			if err != nil || v == nil {
				return nil
			}
			views = append(views, v)
			return v
		}

		a := int(uint8(axis) % 2)
		s := int64(start)
		e := int64(end)
		st := int64(step)
		if st <= 0 {
			st = 1
		}
		dim := rows
		if a == 1 {
			dim = cols
		}
		if dim <= 0 {
			return
		}
		if s < 0 {
			s = -s
		}
		s %= dim
		if e < 0 {
			e = -e
		}
		rem := dim - s
		if rem <= 0 {
			e = dim
		} else {
			e = s + 1 + (e % rem)
		}
		if e <= s {
			e = s + 1
		}
		if e > dim {
			e = dim
		}

		addView(base.Transpose())
		sl := addView(base.Slice(a, s, e, st))
		nw := addView(base.Narrow(a, s, 1))
		sel := addView(base.Select(a, s))
		_ = addView(base.Reshape(n))

		if sl != nil {
			addView(sl.Transpose())
			if md, err := sl.Metadata(); err == nil && md.Shape().Rank() == 2 {
				// reshape hanya valid untuk contiguous; error diterima
				addView(sl.Reshape(md.NumelSafe()))
			}
		}

		// Aliasing: tulis melalui view, baca dari base bila indeks valid.
		if nw != nil {
			data, readErr := Read[float32](nw)
			if readErr == nil {
				for i := range data {
					data[i] = float32(val) + float32(i)
				}
				_ = Write(nw, data)
			}
		}
		if sel != nil {
			if got, err := Read[float32](sel); err == nil {
				_ = got
			}
		}
		if tr := addView(base.Transpose()); tr != nil {
			if data, err := Read[float32](tr); err == nil {
				_ = Write(tr, data) // boleh ErrOverlappingWrite/ErrUnsupportedOperation tergantung layout
			}
			if md, err := tr.Metadata(); err == nil && md.Shape().Rank() == 2 {
				dims := md.Shape().Dims()
				d0, d1 := dims[0], dims[1]
				if d0 > 0 && d1 > 0 {
					i0 := s % d0
					i1 := s % d1
					_, _ = At[float32](tr, i0, i1)
					_ = Set[float32](tr, float32(val), i0, i1)
				}
			}
		}

		// Broadcast view aliasing kompleks: bulk write harus ditolak bila overlap.
		brBase, err := base.Reshape(rows*cols, 1)
		if err == nil {
			defer brBase.Close()
			if br, err := brBase.BroadcastTo(rows*cols, 2); err == nil {
				defer br.Close()
				_ = Write(br, make([]float32, int(rows*cols*2)))
				_ = Set[float32](br, float32(val), 0, 0)
				_, _ = At[float32](br, 0, 1)
			}
		}

		for _, v := range views {
			if v == nil || !v.Valid() {
				continue
			}
			md, err := v.Metadata()
			if err != nil {
				continue
			}
			_ = md.Validate()
			_, _ = md.RequiredBytes()
			if md.Shape().Rank() > 0 {
				dims := md.Shape().Dims()
				idx := make([]int64, len(dims))
				for i := range dims {
					if dims[i] > 0 {
						idx[i] = s % dims[i]
					}
				}
				_, _ = md.ElementOffset(idx...)
				_, _ = v.ByteOffset(idx...)
			}
		}
	})
}

func (m Metadata) NumelSafe() int64 {
	n, err := m.Numel()
	if err != nil {
		return 0
	}
	return n
}
