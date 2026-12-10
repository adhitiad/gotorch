package sparse

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// COO merepresentasikan tensor sparse dalam format Coordinate (indices per elemen).
// Invariants: shape rank >= 1, semua dim >= 0; indices shape [nnz, rank];
// values shape [nnz]; dtype valid; setiap index dalam batas dimensi.
type COO struct {
	Shape   []int64
	Indices []int64 // row-major [nnz*rank]
	Values  []float64
	DType   dtype.DType
}

// CSR merepresentasikan matriks sparse rank-2 dalam format Compressed Sparse Row.
// Invariants: shape [rows, cols]; rowPtr len rows+1; rowPtr[0]==0; rowPtr[rows]==nnz;
// rowPtr non-decreasing; colIndices/values len nnz; col index dalam [0,cols).
type CSR struct {
	Shape      [2]int64
	RowPtr     []int64
	ColIndices []int64
	Values     []float64
	DType      dtype.DType
}

// Validate memeriksa invariants dasar COO: shape, dtype, bounds, length, overflow.
func (c COO) Validate() error {
	if len(c.Shape) == 0 {
		return fmt.Errorf("%w: COO shape rank must be >= 1", errs.ErrInvalidShape)
	}
	for i, d := range c.Shape {
		if d < 0 {
			return fmt.Errorf("%w: COO dim %d negative", errs.ErrInvalidShape, i)
		}
	}
	if !c.DType.Valid() {
		return fmt.Errorf("%w: %d", errs.ErrUnsupportedDType, c.DType)
	}
	rank := len(c.Shape)
	nnz := len(c.Values)
	if nnz < 0 || len(c.Indices) != nnz*rank {
		return fmt.Errorf("%w: COO indices/values length mismatch", errs.ErrInvalidArgument)
	}
	if rank > 0 && nnz > math.MaxInt/rank {
		return fmt.Errorf("%w: COO indices size overflow", errs.ErrInvalidArgument)
	}
	for i := 0; i < nnz; i++ {
		base := i * rank
		for axis := 0; axis < rank; axis++ {
			idx := c.Indices[base+axis]
			if idx < 0 || idx >= c.Shape[axis] {
				return fmt.Errorf("%w: COO index out of bounds at element %d axis %d", errs.ErrOutOfBounds, i, axis)
			}
		}
	}
	return nil
}

// IsSorted melaporkan apakah indeks COO terurut leksikografis.
func (c COO) IsSorted() bool {
	if err := c.Validate(); err != nil {
		return false
	}
	rank := len(c.Shape)
	for i := 1; i < len(c.Values); i++ {
		a := c.Indices[(i-1)*rank : i*rank]
		b := c.Indices[i*rank : (i+1)*rank]
		cmp := compareIndexSlices(a, b)
		if cmp > 0 {
			return false
		}
	}
	return true
}

// HasDuplicates melaporkan apakah ada indeks duplikat.
func (c COO) HasDuplicates() bool {
	if err := c.Validate(); err != nil {
		return false
	}
	rank := len(c.Shape)
	seen := make(map[string]struct{}, len(c.Values))
	for i := 0; i < len(c.Values); i++ {
		key := indexKey(c.Indices[i*rank : (i+1)*rank])
		if _, ok := seen[key]; ok {
			return true
		}
		seen[key] = struct{}{}
	}
	return false
}

// ValidateCanonical memeriksa invariants COO kanonik: valid, terurut, tanpa duplikat.
func (c COO) ValidateCanonical() error {
	if err := c.Validate(); err != nil {
		return err
	}
	rank := len(c.Shape)
	seen := make(map[string]struct{}, len(c.Values))
	for i := 0; i < len(c.Values); i++ {
		idx := c.Indices[i*rank : (i+1)*rank]
		key := indexKey(idx)
		if _, ok := seen[key]; ok {
			return fmt.Errorf("%w: COO duplicate index at element %d", errs.ErrInvalidArgument, i)
		}
		seen[key] = struct{}{}
		if i > 0 {
			prev := c.Indices[(i-1)*rank : i*rank]
			if compareIndexSlices(prev, idx) > 0 {
				return fmt.Errorf("%w: COO indices not sorted at element %d", errs.ErrInvalidArgument, i)
			}
		}
	}
	return nil
}

// Coalesce menggabungkan duplikat COO dengan menjumlahkan value. Hasil terurut leksikografis.
func (c COO) Coalesce() (COO, error) {
	if err := c.Validate(); err != nil {
		return COO{}, err
	}
	rank := len(c.Shape)
	type entry struct {
		idx []int64
		val float64
	}
	entries := make([]entry, len(c.Values))
	for i := 0; i < len(c.Values); i++ {
		idx := make([]int64, rank)
		copy(idx, c.Indices[i*rank:(i+1)*rank])
		entries[i] = entry{idx: idx, val: c.Values[i]}
	}
	// simple insertion sort for small nnz; stable enough for determinism
	for i := 1; i < len(entries); i++ {
		for j := i; j > 0 && compareIndexSlices(entries[j-1].idx, entries[j].idx) > 0; j-- {
			entries[j-1], entries[j] = entries[j], entries[j-1]
		}
	}
	out := COO{Shape: append([]int64(nil), c.Shape...), DType: c.DType}
	for i := 0; i < len(entries); i++ {
		if len(out.Values) > 0 && compareIndexSlices(out.Indices[len(out.Indices)-rank:], entries[i].idx) == 0 {
			out.Values[len(out.Values)-1] += entries[i].val
			continue
		}
		out.Indices = append(out.Indices, entries[i].idx...)
		out.Values = append(out.Values, entries[i].val)
	}
	return out, nil
}

// NNZ mengembalikan jumlah elemen non-zero yang disimpan.
func (c COO) NNZ() int { return len(c.Values) }

// Validate memeriksa invariants dasar CSR: shape, dtype, rowPtr, bounds, overflow, empty rows.
func (c CSR) Validate() error {
	rows, cols := c.Shape[0], c.Shape[1]
	if rows < 0 || cols < 0 {
		return fmt.Errorf("%w: CSR shape negative", errs.ErrInvalidShape)
	}
	if !c.DType.Valid() {
		return fmt.Errorf("%w: %d", errs.ErrUnsupportedDType, c.DType)
	}
	if int64(len(c.RowPtr)) != rows+1 {
		return fmt.Errorf("%w: CSR rowPtr length mismatch", errs.ErrInvalidArgument)
	}
	if c.RowPtr[0] != 0 {
		return fmt.Errorf("%w: CSR rowPtr[0] must be 0", errs.ErrInvalidArgument)
	}
	nnz := c.RowPtr[rows]
	if nnz < 0 || int64(len(c.ColIndices)) != nnz || int64(len(c.Values)) != nnz {
		return fmt.Errorf("%w: CSR nnz length mismatch", errs.ErrInvalidArgument)
	}
	if nnz > int64(math.MaxInt) {
		return fmt.Errorf("%w: CSR nnz overflow", errs.ErrInvalidArgument)
	}
	for r := int64(0); r < rows; r++ {
		start, end := c.RowPtr[r], c.RowPtr[r+1]
		if start < 0 || end < start || end > nnz {
			return fmt.Errorf("%w: CSR rowPtr not monotonic at row %d", errs.ErrInvalidArgument, r)
		}
		for i := start; i < end; i++ {
			col := c.ColIndices[i]
			if col < 0 || col >= cols {
				return fmt.Errorf("%w: CSR col index out of bounds at row %d", errs.ErrOutOfBounds, r)
			}
		}
	}
	return nil
}

// ValidateCanonical memeriksa CSR kanonik: valid, col index terurut per row, tanpa duplikat.
func (c CSR) ValidateCanonical() error {
	if err := c.Validate(); err != nil {
		return err
	}
	rows := c.Shape[0]
	for r := int64(0); r < rows; r++ {
		start, end := c.RowPtr[r], c.RowPtr[r+1]
		for i := start + 1; i < end; i++ {
			if c.ColIndices[i-1] > c.ColIndices[i] {
				return fmt.Errorf("%w: CSR col indices not sorted at row %d", errs.ErrInvalidArgument, r)
			}
			if c.ColIndices[i-1] == c.ColIndices[i] {
				return fmt.Errorf("%w: CSR duplicate col index at row %d", errs.ErrInvalidArgument, r)
			}
		}
	}
	return nil
}

// NNZ mengembalikan jumlah elemen non-zero yang disimpan.
func (c CSR) NNZ() int64 {
	if len(c.RowPtr) == 0 {
		return 0
	}
	return c.RowPtr[len(c.RowPtr)-1]
}

func compareIndexSlices(a, b []int64) int {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	for i := 0; i < n; i++ {
		if a[i] < b[i] {
			return -1
		}
		if a[i] > b[i] {
			return 1
		}
	}
	if len(a) < len(b) {
		return -1
	}
	if len(a) > len(b) {
		return 1
	}
	return 0
}

func indexKey(idx []int64) string {
	// small, deterministic key for duplicate detection
	b := make([]byte, 0, len(idx)*8)
	var buf [8]byte
	for _, v := range idx {
		u := uint64(v)
		for i := 0; i < 8; i++ {
			buf[i] = byte(u >> (56 - 8*i))
		}
		b = append(b, buf[:]...)
	}
	return string(b)
}

func NewCOO(shape []int64, indices []int64, values []float64, dt dtype.DType) (COO, error) {
	c := COO{Shape: append([]int64(nil), shape...), Indices: append([]int64(nil), indices...), Values: append([]float64(nil), values...), DType: dt}
	if err := c.Validate(); err != nil {
		return COO{}, err
	}
	return c, nil
}

func NewCSR(shape [2]int64, rowPtr, colIndices []int64, values []float64, dt dtype.DType) (CSR, error) {
	c := CSR{Shape: shape, RowPtr: append([]int64(nil), rowPtr...), ColIndices: append([]int64(nil), colIndices...), Values: append([]float64(nil), values...), DType: dt}
	if err := c.Validate(); err != nil {
		return CSR{}, err
	}
	return c, nil
}

func (c COO) ToCSR() (CSR, error) {
	if err := c.Validate(); err != nil {
		return CSR{}, err
	}
	if len(c.Shape) != 2 {
		return CSR{}, fmt.Errorf("%w: COO->CSR requires rank-2 shape", errs.ErrInvalidShape)
	}
	co, err := c.Coalesce()
	if err != nil {
		return CSR{}, err
	}
	rows, cols := co.Shape[0], co.Shape[1]
	// rowPtr dan fill masing-masing membutuhkan rows+1 int64; batasi
	// jauh di bawah batas alokasi runtime (2^48 byte) agar baris
	// raksasa ditolak sebagai overflow, bukan panic makeslice.
	// Penjaga lama hanya menangani rows == MaxInt64.
	if rows < 0 || rows >= (1<<44) {
		return CSR{}, errs.ErrShapeOverflow
	}
	rowPtr := make([]int64, rows+1)
	for i := 0; i < len(co.Values); i++ {
		r := co.Indices[i*2]
		rowPtr[r+1]++
	}
	for r := int64(0); r < rows; r++ {
		rowPtr[r+1] += rowPtr[r]
	}
	colIndices := make([]int64, len(co.Values))
	values := make([]float64, len(co.Values))
	fill := make([]int64, rows+1)
	copy(fill, rowPtr)
	for i := 0; i < len(co.Values); i++ {
		r := co.Indices[i*2]
		col := co.Indices[i*2+1]
		pos := fill[r]
		colIndices[pos] = col
		values[pos] = co.Values[i]
		fill[r]++
	}
	return NewCSR([2]int64{rows, cols}, rowPtr, colIndices, values, co.DType)
}

func (c CSR) ToCOO() (COO, error) {
	if err := c.Validate(); err != nil {
		return COO{}, err
	}
	rows, cols := c.Shape[0], c.Shape[1]
	nnz := c.NNZ()
	indices := make([]int64, nnz*2)
	values := make([]float64, nnz)
	k := int64(0)
	for r := int64(0); r < rows; r++ {
		for i := c.RowPtr[r]; i < c.RowPtr[r+1]; i++ {
			indices[k*2] = r
			indices[k*2+1] = c.ColIndices[i]
			values[k] = c.Values[i]
			k++
		}
	}
	return NewCOO([]int64{rows, cols}, indices, values, c.DType)
}

func (c COO) ToDense() ([]float64, []int64, error) {
	if err := c.Validate(); err != nil {
		return nil, nil, err
	}
	n := int64(1)
	for _, d := range c.Shape {
		if d > 0 && n > math.MaxInt64/d {
			return nil, nil, fmt.Errorf("%w: dense size overflow", errs.ErrInvalidArgument)
		}
		n *= d
	}
	if n > int64(math.MaxInt) {
		return nil, nil, fmt.Errorf("%w: dense size overflow", errs.ErrInvalidArgument)
	}
	out := make([]float64, int(n))
	strides := make([]int64, len(c.Shape))
	stride := int64(1)
	for i := len(c.Shape) - 1; i >= 0; i-- {
		strides[i] = stride
		stride *= c.Shape[i]
	}
	rank := len(c.Shape)
	for i := 0; i < len(c.Values); i++ {
		off := int64(0)
		for ax := 0; ax < rank; ax++ {
			off += c.Indices[i*rank+ax] * strides[ax]
		}
		out[off] += c.Values[i]
	}
	return out, append([]int64(nil), c.Shape...), nil
}

func (c CSR) ToDense() ([]float64, []int64, error) {
	coo, err := c.ToCOO()
	if err != nil {
		return nil, nil, err
	}
	return coo.ToDense()
}

var sparseMagic = [4]byte{'G', 'S', 'P', '1'}

func (c COO) MarshalBinary() ([]byte, error) {
	if err := c.Validate(); err != nil {
		return nil, err
	}
	buf := bytes.NewBuffer(nil)
	buf.Write(sparseMagic[:])
	buf.WriteByte(1) // version
	buf.WriteByte(1) // kind COO
	_ = binary.Write(buf, binary.LittleEndian, uint16(c.DType))
	_ = binary.Write(buf, binary.LittleEndian, uint32(len(c.Shape)))
	for _, d := range c.Shape {
		_ = binary.Write(buf, binary.LittleEndian, d)
	}
	_ = binary.Write(buf, binary.LittleEndian, uint64(len(c.Values)))
	for _, idx := range c.Indices {
		_ = binary.Write(buf, binary.LittleEndian, idx)
	}
	for _, v := range c.Values {
		_ = binary.Write(buf, binary.LittleEndian, math.Float64bits(v))
	}
	return buf.Bytes(), nil
}

func (c *COO) UnmarshalBinary(data []byte) error {
	if c == nil {
		return errs.ErrInvalidArgument
	}
	r := bytes.NewReader(data)
	var magic [4]byte
	if _, err := r.Read(magic[:]); err != nil || magic != sparseMagic {
		return fmt.Errorf("%w: invalid sparse magic", errs.ErrInvalidArgument)
	}
	ver, err := r.ReadByte()
	if err != nil || ver != 1 {
		return fmt.Errorf("%w: unsupported sparse version", errs.ErrInvalidArgument)
	}
	kind, err := r.ReadByte()
	if err != nil || kind != 1 {
		return fmt.Errorf("%w: not a COO payload", errs.ErrInvalidArgument)
	}
	var dt uint16
	var rank uint32
	if err := binary.Read(r, binary.LittleEndian, &dt); err != nil {
		return err
	}
	if err := binary.Read(r, binary.LittleEndian, &rank); err != nil {
		return err
	}
	if uint64(rank) > uint64(r.Len())/8 {
		return fmt.Errorf("%w: COO rank %d exceeds payload", errs.ErrInvalidSerialization, rank)
	}
	shape := make([]int64, rank)
	for i := range shape {
		if err := binary.Read(r, binary.LittleEndian, &shape[i]); err != nil {
			return err
		}
	}
	var nnz uint64
	if err := binary.Read(r, binary.LittleEndian, &nnz); err != nil {
		return err
	}
	// Setiap entri nnz memakai 8 byte per dimensi indices plus 8 byte value.
	if nnz > uint64(r.Len())/(8*(uint64(rank)+1)) {
		return fmt.Errorf("%w: COO nnz %d exceeds payload", errs.ErrInvalidSerialization, nnz)
	}
	indices := make([]int64, int(nnz)*int(rank))
	for i := range indices {
		if err := binary.Read(r, binary.LittleEndian, &indices[i]); err != nil {
			return err
		}
	}
	values := make([]float64, nnz)
	for i := range values {
		var bits uint64
		if err := binary.Read(r, binary.LittleEndian, &bits); err != nil {
			return err
		}
		values[i] = math.Float64frombits(bits)
	}
	if r.Len() != 0 {
		return fmt.Errorf("%w: COO payload has %d trailing bytes", errs.ErrInvalidSerialization, r.Len())
	}
	out := COO{Shape: shape, Indices: indices, Values: values, DType: dtype.DType(dt)}
	if err := out.Validate(); err != nil {
		return err
	}
	*c = out
	return nil
}

func (c CSR) MarshalBinary() ([]byte, error) {
	if err := c.Validate(); err != nil {
		return nil, err
	}
	buf := bytes.NewBuffer(nil)
	buf.Write(sparseMagic[:])
	buf.WriteByte(1)
	buf.WriteByte(2) // kind CSR
	_ = binary.Write(buf, binary.LittleEndian, uint16(c.DType))
	_ = binary.Write(buf, binary.LittleEndian, c.Shape[0])
	_ = binary.Write(buf, binary.LittleEndian, c.Shape[1])
	_ = binary.Write(buf, binary.LittleEndian, uint64(len(c.RowPtr)))
	for _, v := range c.RowPtr {
		_ = binary.Write(buf, binary.LittleEndian, v)
	}
	_ = binary.Write(buf, binary.LittleEndian, uint64(len(c.Values)))
	for _, v := range c.ColIndices {
		_ = binary.Write(buf, binary.LittleEndian, v)
	}
	for _, v := range c.Values {
		_ = binary.Write(buf, binary.LittleEndian, math.Float64bits(v))
	}
	return buf.Bytes(), nil
}

func (c *CSR) UnmarshalBinary(data []byte) error {
	if c == nil {
		return errs.ErrInvalidArgument
	}
	r := bytes.NewReader(data)
	var magic [4]byte
	if _, err := r.Read(magic[:]); err != nil || magic != sparseMagic {
		return fmt.Errorf("%w: invalid sparse magic", errs.ErrInvalidArgument)
	}
	ver, err := r.ReadByte()
	if err != nil || ver != 1 {
		return fmt.Errorf("%w: unsupported sparse version", errs.ErrInvalidArgument)
	}
	kind, err := r.ReadByte()
	if err != nil || kind != 2 {
		return fmt.Errorf("%w: not a CSR payload", errs.ErrInvalidArgument)
	}
	var dt uint16
	var rows, cols int64
	if err := binary.Read(r, binary.LittleEndian, &dt); err != nil {
		return err
	}
	if err := binary.Read(r, binary.LittleEndian, &rows); err != nil {
		return err
	}
	if err := binary.Read(r, binary.LittleEndian, &cols); err != nil {
		return err
	}
	var rpLen, nnz uint64
	if err := binary.Read(r, binary.LittleEndian, &rpLen); err != nil {
		return err
	}
	if rpLen > uint64(r.Len())/8 {
		return fmt.Errorf("%w: CSR row pointer length %d exceeds payload", errs.ErrInvalidSerialization, rpLen)
	}
	rowPtr := make([]int64, rpLen)
	for i := range rowPtr {
		if err := binary.Read(r, binary.LittleEndian, &rowPtr[i]); err != nil {
			return err
		}
	}
	if err := binary.Read(r, binary.LittleEndian, &nnz); err != nil {
		return err
	}
	if nnz > uint64(r.Len())/16 {
		return fmt.Errorf("%w: CSR nnz %d exceeds payload", errs.ErrInvalidSerialization, nnz)
	}
	colsIdx := make([]int64, nnz)
	for i := range colsIdx {
		if err := binary.Read(r, binary.LittleEndian, &colsIdx[i]); err != nil {
			return err
		}
	}
	vals := make([]float64, nnz)
	for i := range vals {
		var bits uint64
		if err := binary.Read(r, binary.LittleEndian, &bits); err != nil {
			return err
		}
		vals[i] = math.Float64frombits(bits)
	}
	if r.Len() != 0 {
		return fmt.Errorf("%w: CSR payload has %d trailing bytes", errs.ErrInvalidSerialization, r.Len())
	}
	out := CSR{Shape: [2]int64{rows, cols}, RowPtr: rowPtr, ColIndices: colsIdx, Values: vals, DType: dtype.DType(dt)}
	if err := out.Validate(); err != nil {
		return err
	}
	*c = out
	return nil
}

func (c COO) Scale(alpha float64) (COO, error) {
	if err := c.Validate(); err != nil {
		return COO{}, err
	}
	out := COO{Shape: append([]int64(nil), c.Shape...), Indices: append([]int64(nil), c.Indices...), Values: make([]float64, len(c.Values)), DType: c.DType}
	for i, v := range c.Values {
		out.Values[i] = v * alpha
	}
	return out, nil
}

func (c CSR) Scale(alpha float64) (CSR, error) {
	if err := c.Validate(); err != nil {
		return CSR{}, err
	}
	out := CSR{Shape: c.Shape, RowPtr: append([]int64(nil), c.RowPtr...), ColIndices: append([]int64(nil), c.ColIndices...), Values: make([]float64, len(c.Values)), DType: c.DType}
	for i, v := range c.Values {
		out.Values[i] = v * alpha
	}
	return out, nil
}

func (c CSR) MatMulDense(dense []float64, k, n int64) ([]float64, [2]int64, error) {
	if err := c.Validate(); err != nil {
		return nil, [2]int64{}, err
	}
	rows, cols := c.Shape[0], c.Shape[1]
	if cols != k {
		return nil, [2]int64{}, fmt.Errorf("%w: CSR/dense inner dim mismatch", errs.ErrInvalidShape)
	}
	if k < 0 || n < 0 {
		return nil, [2]int64{}, fmt.Errorf("%w: dense shape mismatch", errs.ErrInvalidShape)
	}
	if k > 0 && n > math.MaxInt64/k {
		return nil, [2]int64{}, errs.ErrShapeOverflow
	}
	if rows > 0 && n > math.MaxInt64/rows {
		return nil, [2]int64{}, errs.ErrShapeOverflow
	}
	if int64(len(dense)) != k*n {
		return nil, [2]int64{}, fmt.Errorf("%w: dense shape mismatch", errs.ErrInvalidShape)
	}
	out := make([]float64, rows*n)
	for r := int64(0); r < rows; r++ {
		for i := c.RowPtr[r]; i < c.RowPtr[r+1]; i++ {
			col := c.ColIndices[i]
			v := c.Values[i]
			for j := int64(0); j < n; j++ {
				out[r*n+j] += v * dense[col*n+j]
			}
		}
	}
	return out, [2]int64{rows, n}, nil
}

// MatMulDenseBackward mengembalikan gradDense dan gradValues (sparse, same positions as CSR).
// Aturan: out = A*B, dB = A^T*dOut, dA_values[i,j] = sum_k dOut[i,k]*B[j,k].
func (c CSR) MatMulDenseBackward(dense []float64, k, n int64, gradOut []float64) ([]float64, []float64, error) {
	if err := c.Validate(); err != nil {
		return nil, nil, err
	}
	rows, cols := c.Shape[0], c.Shape[1]
	if k < 0 || n < 0 || rows < 0 {
		return nil, nil, fmt.Errorf("%w: shape mismatch", errs.ErrInvalidShape)
	}
	if (k > 0 && n > math.MaxInt64/k) || (rows > 0 && n > math.MaxInt64/rows) {
		return nil, nil, errs.ErrShapeOverflow
	}
	if cols != k || int64(len(dense)) != k*n || int64(len(gradOut)) != rows*n {
		return nil, nil, fmt.Errorf("%w: shape mismatch", errs.ErrInvalidShape)
	}
	gradDense := make([]float64, k*n)
	for r := int64(0); r < rows; r++ {
		for i := c.RowPtr[r]; i < c.RowPtr[r+1]; i++ {
			col := c.ColIndices[i]
			a := c.Values[i]
			for j := int64(0); j < n; j++ {
				gradDense[col*n+j] += a * gradOut[r*n+j]
			}
		}
	}
	gradValues := make([]float64, len(c.Values))
	for r := int64(0); r < rows; r++ {
		for i := c.RowPtr[r]; i < c.RowPtr[r+1]; i++ {
			col := c.ColIndices[i]
			var sum float64
			for j := int64(0); j < n; j++ {
				sum += gradOut[r*n+j] * dense[col*n+j]
			}
			gradValues[i] = sum
		}
	}
	return gradDense, gradValues, nil
}
