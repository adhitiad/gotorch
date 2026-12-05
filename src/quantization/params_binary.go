package quantization

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
)

const quantParamsVersion uint32 = 1

// MarshalBinary menyandikan QuantParams affine metadata.
func (p QuantParams) MarshalBinary() ([]byte, error) {
	if err := p.Validate(); err != nil {
		return nil, err
	}
	n := len(p.Scales)
	buf := make([]byte, 4+1+1+1+1+8+8+4+8*n+8*n)
	binary.LittleEndian.PutUint32(buf[0:4], quantParamsVersion)
	buf[4] = byte(p.Scheme)
	buf[5] = byte(p.Signedness)
	buf[6] = byte(p.Rounding)
	buf[7] = 0
	binary.LittleEndian.PutUint64(buf[8:16], uint64(p.Axis))
	binary.LittleEndian.PutUint64(buf[16:24], uint64(p.BlockSize))
	binary.LittleEndian.PutUint32(buf[24:28], uint32(n))
	off := 28
	for i := 0; i < n; i++ {
		binary.LittleEndian.PutUint64(buf[off:off+8], math.Float64bits(p.Scales[i]))
		off += 8
		binary.LittleEndian.PutUint64(buf[off:off+8], uint64(p.ZeroPoints[i]))
		off += 8
	}
	return buf, nil
}

// UnmarshalBinary mendekode QuantParams affine metadata.
func (p *QuantParams) UnmarshalBinary(data []byte) error {
	if p == nil {
		return errs.ErrInvalidArgument
	}
	if len(data) < 28 {
		return fmt.Errorf("%w: truncated quant params", errs.ErrInvalidSerialization)
	}
	ver := binary.LittleEndian.Uint32(data[0:4])
	if ver != quantParamsVersion {
		return fmt.Errorf("%w: unsupported quant params version %d", errs.ErrInvalidSerialization, ver)
	}
	qp := QuantParams{
		Scheme:     Scheme(data[4]),
		Signedness: Signedness(data[5]),
		Rounding:   RoundingPolicy(data[6]),
		Axis:       int64(binary.LittleEndian.Uint64(data[8:16])),
		BlockSize:  int64(binary.LittleEndian.Uint64(data[16:24])),
	}
	n := int(binary.LittleEndian.Uint32(data[24:28]))
	need := 28 + n*16
	if len(data) != need {
		return fmt.Errorf("%w: invalid quant params length", errs.ErrInvalidSerialization)
	}
	qp.Scales = make([]float64, n)
	qp.ZeroPoints = make([]int64, n)
	off := 28
	for i := 0; i < n; i++ {
		qp.Scales[i] = math.Float64frombits(binary.LittleEndian.Uint64(data[off : off+8]))
		off += 8
		qp.ZeroPoints[i] = int64(binary.LittleEndian.Uint64(data[off : off+8]))
		off += 8
	}
	if err := qp.Validate(); err != nil {
		return err
	}
	*p = qp
	return nil
}
