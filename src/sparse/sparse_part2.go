package sparse

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
)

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
	if rows > 0 && n > (storage.MaxAllocationBytes/8)/rows {
		return nil, [2]int64{}, fmt.Errorf("%w: matmul output %d x %d exceeds allocation limit", errs.ErrResourceExhausted, rows, n)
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
