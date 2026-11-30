package shape

import (
	"encoding/binary"
	"testing"
)

func encodeFuzzDims(dims ...int64) []byte {
	data := make([]byte, len(dims)*8)
	for i, dim := range dims {
		binary.LittleEndian.PutUint64(data[i*8:], uint64(dim))
	}
	return data
}

func FuzzShapeNew(f *testing.F) {
	f.Add(encodeFuzzDims())
	f.Add(encodeFuzzDims(2, 3, 4))
	f.Add(encodeFuzzDims(2, 0, 4))
	f.Add(encodeFuzzDims(-1))
	f.Add(encodeFuzzDims(1<<62, 4))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) == 0 || len(data) > 64 || len(data)%8 != 0 {
			return
		}
		dims := make([]int64, len(data)/8)
		for i := range dims {
			dims[i] = int64(binary.LittleEndian.Uint64(data[i*8:]))
		}
		s, err := New(dims...)
		if err != nil {
			return
		}
		if s.Rank() != len(dims) {
			t.Fatalf("Rank() = %d, want %d", s.Rank(), len(dims))
		}
		if !s.Equal(Shape{dims: dims}) {
			t.Fatal("New menghasilkan shape yang tidak sama dengan input")
		}
		numel, err := s.Numel()
		if err != nil || numel < 0 {
			t.Fatalf("Numel() = %d, %v", numel, err)
		}
		for axis := range dims {
			got, err := s.Dimension(axis)
			if err != nil || got != dims[axis] {
				t.Fatalf("Dimension(%d) = %d, %v, want %d", axis, got, err, dims[axis])
			}
		}
		if _, err := s.Dimension(-1); err == nil {
			t.Fatal("Dimension(-1) harus ditolak")
		}
		if _, err := s.Dimension(len(dims)); err == nil {
			t.Fatal("Dimension(rank) harus ditolak")
		}
		_ = s.String()
	})
}
