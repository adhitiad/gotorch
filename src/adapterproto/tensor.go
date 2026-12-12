package adapterproto

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// Batas metadata tensor wire.
const (
	// MaxTensorRank membatasi rank tensor pada protokol ini.
	MaxTensorRank = 16
	// MaxTensors membatasi jumlah tensor dalam satu panggilan/hasil.
	MaxTensors = 1024
	// MaxDimension membatasi satu dimensi shape yang dinyatakan.
	MaxDimension = int64(1) << 31
)

// TensorMeta adalah metadata tensor wire versi protokol 1: hanya layout
// contiguous row-major yang didukung. Layout kosong berarti contiguous;
// strides kosong berarti strides contiguous hasil hitungan. Tensor
// strided ditolak eksplisit pada versi ini.
type TensorMeta struct {
	Shape   []int64 `json:"shape"`
	Strides []int64 `json:"strides,omitempty"`
	DType   string  `json:"dtype"`
	Layout  string  `json:"layout,omitempty"`
}

// TensorPayload adalah satu tensor lengkap: metadata tervalidasi dan
// payload byte contiguous yang panjangnya persis ByteLen metadata.
type TensorPayload struct {
	Meta TensorMeta
	Data []byte
}

var dtypeByName = buildDTypeByName()

func buildDTypeByName() map[string]dtype.DType {
	all := []dtype.DType{
		dtype.Bool, dtype.Int8, dtype.Int16, dtype.Int32, dtype.Int64,
		dtype.Uint8, dtype.Uint16, dtype.Uint32, dtype.Uint64,
		dtype.Float16, dtype.BFloat16, dtype.Float32, dtype.Float64,
		dtype.Complex64, dtype.Complex128,
	}
	out := make(map[string]dtype.DType, len(all))
	for _, d := range all {
		out[d.String()] = d
	}
	return out
}

// ContiguousStrides menghitung strides row-major contiguous untuk shape.
func ContiguousStrides(shape []int64) []int64 {
	if len(shape) == 0 {
		return []int64{}
	}
	strides := make([]int64, len(shape))
	stride := int64(1)
	for i := len(shape) - 1; i >= 0; i-- {
		strides[i] = stride
		stride *= shape[i]
	}
	return strides
}

// ByteLen menghitung panjang payload contiguous dengan pemeriksaan
// overflow pada setiap perkalian.
func (m TensorMeta) ByteLen() (int64, error) {
	if err := m.validateShapeAndDType(); err != nil {
		return 0, err
	}
	numel := int64(1)
	for _, dim := range m.Shape {
		if dim > 0 && numel > (1<<63-1)/dim {
			return 0, fmt.Errorf("%w: tensor element count overflows int64", errs.ErrInvalidArgument)
		}
		numel *= dim
	}
	size, err := dtypeByName[m.DType].Size()
	if err != nil {
		return 0, err
	}
	if numel > (1<<63-1)/size {
		return 0, fmt.Errorf("%w: tensor byte length overflows int64", errs.ErrInvalidArgument)
	}
	return numel * size, nil
}

func (m TensorMeta) validateShapeAndDType() error {
	if _, ok := dtypeByName[m.DType]; !ok {
		return fmt.Errorf("%w: unknown tensor dtype %q", errs.ErrInvalidArgument, m.DType)
	}
	if len(m.Shape) > MaxTensorRank {
		return fmt.Errorf("%w: tensor rank %d exceeds %d", errs.ErrResourceExhausted, len(m.Shape), MaxTensorRank)
	}
	for _, dim := range m.Shape {
		if dim < 0 || dim > MaxDimension {
			return fmt.Errorf("%w: tensor dimension %d out of range", errs.ErrInvalidArgument, dim)
		}
	}
	return nil
}

// Validate memeriksa metadata tensor: dtype kanonik dikenal, shape
// berbatas, layout hanya contiguous (atau kosong), dan strides bila
// dinyatakan harus persis strides contiguous.
func (m TensorMeta) Validate() error {
	if err := m.validateShapeAndDType(); err != nil {
		return err
	}
	switch m.Layout {
	case "", "contiguous":
	default:
		return fmt.Errorf("%w: tensor layout %q is unsupported by protocol version 1 (contiguous only)", errs.ErrInvalidArgument, m.Layout)
	}
	// Overflow jumlah elemen ditolak sebelum strides dibandingkan,
	// karena ContiguousStrides untuk shape raksasa dapat overflow.
	if _, err := m.ByteLen(); err != nil {
		return err
	}
	if len(m.Strides) != 0 {
		want := ContiguousStrides(m.Shape)
		if len(m.Strides) != len(want) {
			return fmt.Errorf("%w: tensor strides rank does not match shape", errs.ErrInvalidArgument)
		}
		for i := range want {
			if m.Strides[i] != want[i] {
				return fmt.Errorf("%w: tensor strides must be the contiguous row-major strides in protocol version 1", errs.ErrInvalidArgument)
			}
		}
	}
	_, err := m.ByteLen()
	return err
}

// Validate memeriksa satu payload tensor utuh.
func (t TensorPayload) Validate() error {
	if err := t.Meta.Validate(); err != nil {
		return err
	}
	want, err := t.Meta.ByteLen()
	if err != nil {
		return err
	}
	if int64(len(t.Data)) != want {
		return fmt.Errorf("%w: tensor payload has %d bytes, metadata requires %d", errs.ErrInvalidArgument, len(t.Data), want)
	}
	return nil
}

type tensorWire struct {
	Meta   TensorMeta `json:"meta"`
	Offset int64      `json:"offset"`
	Length int64      `json:"length"`
}

// encodeTensors mengenkode daftar payload sebagai satu blob:
// [uint32 BE panjang JSON][JSON []tensorWire][data semua tensor].
func encodeTensors(payloads []TensorPayload) ([]byte, error) {
	if len(payloads) > MaxTensors {
		return nil, fmt.Errorf("%w: too many tensors %d", errs.ErrResourceExhausted, len(payloads))
	}
	wires := make([]tensorWire, 0, len(payloads))
	var total int64
	for _, payload := range payloads {
		if err := payload.Validate(); err != nil {
			return nil, err
		}
		wires = append(wires, tensorWire{Meta: payload.Meta, Offset: total, Length: int64(len(payload.Data))})
		total += int64(len(payload.Data))
	}
	metaJSON, err := json.Marshal(wires)
	if err != nil {
		return nil, err
	}
	if int64(len(metaJSON)) > (1<<32)-1 {
		return nil, fmt.Errorf("%w: tensor metadata too large", errs.ErrResourceExhausted)
	}
	out := make([]byte, 0, 4+len(metaJSON)+int(total))
	var lenBuf [4]byte
	binary.BigEndian.PutUint32(lenBuf[:], uint32(len(metaJSON)))
	out = append(out, lenBuf[:]...)
	out = append(out, metaJSON...)
	for _, payload := range payloads {
		out = append(out, payload.Data...)
	}
	return out, nil
}

// decodeTensors membalik encodeTensors dengan batas keras pada setiap
// offset dan panjang. Data yang didekode adalah salinan bebas alias
// dari blob masukan.
func decodeTensors(blob []byte, limits Limits) ([]TensorPayload, error) {
	if int64(len(blob)) > limits.MaxPayloadBytes {
		return nil, newError(CodePayloadTooLarge, "tensor payload exceeds limit")
	}
	if len(blob) < 4 {
		return nil, newError(CodeInvalidRequest, "tensor payload truncated")
	}
	metaLen := int64(binary.BigEndian.Uint32(blob[:4]))
	if metaLen < 0 || metaLen > int64(len(blob))-4 {
		return nil, newError(CodeInvalidRequest, "tensor metadata length out of range")
	}
	var wires []tensorWire
	dec := json.NewDecoder(bytes.NewReader(blob[4 : 4+metaLen]))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&wires); err != nil {
		return nil, newError(CodeInvalidRequest, "invalid tensor metadata")
	}
	if len(wires) > MaxTensors {
		return nil, newError(CodePayloadTooLarge, "too many tensors")
	}
	data := blob[4+metaLen:]
	payloads := make([]TensorPayload, 0, len(wires))
	// Salinan tidak boleh teramplifikasi oleh rentang tumpang tindih:
	// total byte hasil salinan dibatasi MaxPayloadBytes yang sama dengan
	// batas blob, sehingga wire yang semuanya menunjuk rentang yang sama
	// ditolak sebelum alokasi salinan tumbuh tak terbatas.
	var copiedBytes int64
	for _, wire := range wires {
		if err := wire.Meta.Validate(); err != nil {
			return nil, newError(CodeInvalidRequest, "invalid tensor metadata")
		}
		want, err := wire.Meta.ByteLen()
		if err != nil {
			return nil, newError(CodeInvalidRequest, "invalid tensor metadata")
		}
		if wire.Length != want || wire.Offset < 0 || wire.Offset > int64(len(data)) || wire.Length > int64(len(data))-wire.Offset {
			return nil, newError(CodeInvalidRequest, "tensor data range out of bounds")
		}
		copiedBytes += wire.Length
		if copiedBytes > limits.MaxPayloadBytes {
			return nil, newError(CodePayloadTooLarge, "tensor payload copies exceed limit")
		}
		cp := make([]byte, wire.Length)
		copy(cp, data[wire.Offset:wire.Offset+wire.Length])
		payloads = append(payloads, TensorPayload{Meta: wire.Meta, Data: cp})
	}
	return payloads, nil
}
