package ragged

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
)

// Ragged merepresentasikan sequence batch dengan panjang variabel.
// Layout: Offsets memiliki panjang nseq+1, Offsets[0]==0, Offsets[nseq]==nrows.
// Values menyimpan nrows * innerNumel elemen dalam urutan row-major per row.
// InnerDims mendeskripsikan shape elemen per row (bisa kosong untuk scalar).
type Ragged struct {
	DType     dtype.DType
	InnerDims []int64
	Offsets   []int64 // row splits
	Values    []float64
}

func innerNumel(dims []int64) (int64, error) {
	n := int64(1)
	for _, d := range dims {
		if d < 0 {
			return 0, fmt.Errorf("%w: negative inner dim", errs.ErrInvalidShape)
		}
		if d == 0 {
			return 0, nil
		}
		if n > math.MaxInt64/d {
			return 0, fmt.Errorf("%w: inner numel overflow", errs.ErrInvalidArgument)
		}
		n *= d
	}
	return n, nil
}

func (r Ragged) Validate() error {
	if !r.DType.Valid() {
		return fmt.Errorf("%w: %d", errs.ErrUnsupportedDType, r.DType)
	}
	if len(r.Offsets) < 1 {
		return fmt.Errorf("%w: offsets required", errs.ErrInvalidArgument)
	}
	if r.Offsets[0] != 0 {
		return fmt.Errorf("%w: offsets[0] must be 0", errs.ErrInvalidArgument)
	}
	for i := 1; i < len(r.Offsets); i++ {
		if r.Offsets[i] < r.Offsets[i-1] {
			return fmt.Errorf("%w: offsets not monotonic", errs.ErrInvalidArgument)
		}
	}
	in, err := innerNumel(r.InnerDims)
	if err != nil {
		return err
	}
	nrows := r.Offsets[len(r.Offsets)-1]
	if nrows < 0 {
		return fmt.Errorf("%w: negative nrows", errs.ErrInvalidArgument)
	}
	if in == 0 && nrows != 0 {
		// Dengan dimensi dalam kosong setiap baris memiliki nol elemen,
		// sehingga offset mana pun selain nol tidak bermakna; payload
		// semacam itu akan mengalokasikan mask rapat raksasa dari
		// offset yang dideklarasikan penyerang.
		return fmt.Errorf("%w: offsets must be zero when inner dims are empty", errs.ErrInvalidArgument)
	}
	want := nrows * in
	if in != 0 && nrows > int64(math.MaxInt)/in {
		return fmt.Errorf("%w: values size overflow", errs.ErrInvalidArgument)
	}
	if int64(len(r.Values)) != want {
		return fmt.Errorf("%w: values length mismatch", errs.ErrInvalidArgument)
	}
	return nil
}

func (r Ragged) NumSequences() int {
	if len(r.Offsets) == 0 {
		return 0
	}
	return len(r.Offsets) - 1
}

func (r Ragged) Lengths() ([]int64, error) {
	if err := r.Validate(); err != nil {
		return nil, err
	}
	out := make([]int64, r.NumSequences())
	for i := range out {
		out[i] = r.Offsets[i+1] - r.Offsets[i]
	}
	return out, nil
}

// Mask mengembalikan mask [nseq, maxLen] float64 (1=valid, 0=pad).
func (r Ragged) Mask() ([]float64, int64, int64, error) {
	lengths, err := r.Lengths()
	if err != nil {
		return nil, 0, 0, err
	}
	var maxLen int64
	for _, l := range lengths {
		if l > maxLen {
			maxLen = l
		}
	}
	nseq := int64(len(lengths))
	if nseq > 0 && maxLen > 0 && nseq > math.MaxInt64/maxLen {
		return nil, 0, 0, fmt.Errorf("%w: mask overflow", errs.ErrInvalidArgument)
	}
	if nseq*maxLen > storage.MaxAllocationBytes/8 {
		return nil, 0, 0, fmt.Errorf("%w: mask element count %d exceeds allocation limit", errs.ErrResourceExhausted, nseq*maxLen)
	}
	mask := make([]float64, nseq*maxLen)
	for i, l := range lengths {
		for j := int64(0); j < l; j++ {
			mask[int64(i)*maxLen+j] = 1
		}
	}
	return mask, nseq, maxLen, nil
}

// Padded mengembalikan dense padded [nseq, maxLen, inner...] dan mask.
func (r Ragged) Padded(pad float64) ([]float64, []int64, []float64, error) {
	if err := r.Validate(); err != nil {
		return nil, nil, nil, err
	}
	mask, nseq, maxLen, err := r.Mask()
	if err != nil {
		return nil, nil, nil, err
	}
	in, _ := innerNumel(r.InnerDims)
	denseCount := nseq * maxLen
	if in > 0 && denseCount > math.MaxInt64/in {
		return nil, nil, nil, fmt.Errorf("%w: padded overflow", errs.ErrInvalidArgument)
	}
	total := denseCount * in
	if total > storage.MaxAllocationBytes/8 {
		return nil, nil, nil, fmt.Errorf("%w: padded element count %d exceeds allocation limit", errs.ErrResourceExhausted, total)
	}
	out := make([]float64, int(total))
	for i := range out {
		out[i] = pad
	}
	for i := int64(0); i < nseq; i++ {
		start, end := r.Offsets[i], r.Offsets[i+1]
		for row := start; row < end; row++ {
			dstBase := (i*maxLen + (row - start)) * in
			srcBase := row * in
			copy(out[dstBase:dstBase+in], r.Values[srcBase:srcBase+in])
		}
	}
	shape := []int64{nseq, maxLen}
	shape = append(shape, r.InnerDims...)
	return out, shape, mask, nil
}

// FromSlices membuat Ragged dari slice-slice nilai per sequence. Setiap sequence
// adalah flat row-major dengan panjang kelipatan innerNumel.
func FromSlices(dt dtype.DType, innerDims []int64, seqs [][]float64) (Ragged, error) {
	in, err := innerNumel(innerDims)
	if err != nil {
		return Ragged{}, err
	}
	// Inner dim nol valid, tetapi setiap sequence harus kosong; guard di
	// bawah menolak nilai yang tidak sesuai.
	offsets := make([]int64, len(seqs)+1)
	values := []float64{}
	for i, s := range seqs {
		if in == 0 {
			if len(s) != 0 {
				return Ragged{}, fmt.Errorf("%w: sequence length incompatible with inner dims", errs.ErrInvalidShape)
			}
			offsets[i+1] = offsets[i]
			continue
		}
		if int64(len(s))%in != 0 {
			return Ragged{}, fmt.Errorf("%w: sequence length not multiple of inner numel", errs.ErrInvalidShape)
		}
		rows := int64(len(s)) / in
		offsets[i+1] = offsets[i] + rows
		values = append(values, s...)
	}
	r := Ragged{DType: dt, InnerDims: append([]int64(nil), innerDims...), Offsets: offsets, Values: values}
	if err := r.Validate(); err != nil {
		return Ragged{}, err
	}
	return r, nil
}

var raggedMagic = [4]byte{'G', 'R', 'G', '1'}

func (r Ragged) MarshalBinary() ([]byte, error) {
	if err := r.Validate(); err != nil {
		return nil, err
	}
	buf := bytes.NewBuffer(nil)
	buf.Write(raggedMagic[:])
	buf.WriteByte(1)
	_ = binary.Write(buf, binary.LittleEndian, uint16(r.DType))
	_ = binary.Write(buf, binary.LittleEndian, uint32(len(r.InnerDims)))
	for _, d := range r.InnerDims {
		_ = binary.Write(buf, binary.LittleEndian, d)
	}
	_ = binary.Write(buf, binary.LittleEndian, uint32(len(r.Offsets)))
	for _, o := range r.Offsets {
		_ = binary.Write(buf, binary.LittleEndian, o)
	}
	_ = binary.Write(buf, binary.LittleEndian, uint64(len(r.Values)))
	for _, v := range r.Values {
		_ = binary.Write(buf, binary.LittleEndian, math.Float64bits(v))
	}
	return buf.Bytes(), nil
}

func (r *Ragged) UnmarshalBinary(data []byte) error {
	if r == nil {
		return errs.ErrInvalidArgument
	}
	rd := bytes.NewReader(data)
	var magic [4]byte
	if _, err := rd.Read(magic[:]); err != nil || magic != raggedMagic {
		return fmt.Errorf("%w: invalid ragged magic", errs.ErrInvalidArgument)
	}
	ver, err := rd.ReadByte()
	if err != nil || ver != 1 {
		return fmt.Errorf("%w: unsupported ragged version", errs.ErrInvalidArgument)
	}
	var dt uint16
	var nInner, nOff uint32
	if err := binary.Read(rd, binary.LittleEndian, &dt); err != nil {
		return err
	}
	if err := binary.Read(rd, binary.LittleEndian, &nInner); err != nil {
		return err
	}
	if uint64(nInner) > uint64(rd.Len())/8 {
		return fmt.Errorf("%w: ragged inner dims %d exceeds payload", errs.ErrInvalidSerialization, nInner)
	}
	inner := make([]int64, nInner)
	for i := range inner {
		if err := binary.Read(rd, binary.LittleEndian, &inner[i]); err != nil {
			return err
		}
	}
	if err := binary.Read(rd, binary.LittleEndian, &nOff); err != nil {
		return err
	}
	if uint64(nOff) > uint64(rd.Len())/8 {
		return fmt.Errorf("%w: ragged offsets %d exceeds payload", errs.ErrInvalidSerialization, nOff)
	}
	offs := make([]int64, nOff)
	for i := range offs {
		if err := binary.Read(rd, binary.LittleEndian, &offs[i]); err != nil {
			return err
		}
	}
	var nVal uint64
	if err := binary.Read(rd, binary.LittleEndian, &nVal); err != nil {
		return err
	}
	if nVal > uint64(rd.Len())/8 {
		return fmt.Errorf("%w: ragged values %d exceeds payload", errs.ErrInvalidSerialization, nVal)
	}
	vals := make([]float64, nVal)
	for i := range vals {
		var bits uint64
		if err := binary.Read(rd, binary.LittleEndian, &bits); err != nil {
			return err
		}
		vals[i] = math.Float64frombits(bits)
	}
	if rd.Len() != 0 {
		return fmt.Errorf("%w: ragged payload has %d trailing bytes", errs.ErrInvalidSerialization, rd.Len())
	}
	out := Ragged{DType: dtype.DType(dt), InnerDims: inner, Offsets: offs, Values: vals}
	if err := out.Validate(); err != nil {
		return err
	}
	*r = out
	return nil
}
