package quantization

import (
	"bytes"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestT49_GoldenInt8PerTensorPerChannelBlockwise(t *testing.T) {
	// per-tensor
	ts, err := tensor.From[float32]([]float32{-1, 0, 1, 2}, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer ts.Close()
	pt, err := QuantizeInt8(ts, QuantParams{Scheme: SchemePerTensor, Scales: []float64{0.5}, ZeroPoints: []int64{0}, Rounding: RoundingNearest, Signedness: SignednessSigned})
	if err != nil {
		t.Fatal(err)
	}
	defer pt.Close()
	got, _ := tensor.Read[int8](pt)
	want := []int8{-2, 0, 2, 4}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("per-tensor[%d]=%d want %d", i, got[i], want[i])
		}
	}

	// per-channel (axis 0, 2x2)
	ts2, err := tensor.NewTensor(dtype.Float32, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer ts2.Close()
	if err := tensor.Write(ts2, []float32{1, 2, 1, 2}); err != nil {
		t.Fatal(err)
	}
	pc, err := QuantizeInt8(ts2, QuantParams{Scheme: SchemePerChannel, Scales: []float64{1, 0.5}, ZeroPoints: []int64{0, 0}, Axis: 0, Signedness: SignednessSigned})
	if err != nil {
		t.Fatal(err)
	}
	defer pc.Close()
	gotc, _ := tensor.Read[int8](pc)
	wantc := []int8{1, 2, 2, 4}
	for i := range wantc {
		if gotc[i] != wantc[i] {
			t.Fatalf("per-channel[%d]=%d want %d", i, gotc[i], wantc[i])
		}
	}

	// blockwise
	ts3, err := tensor.From[float32]([]float32{1, 2, 3, 4}, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer ts3.Close()
	pb, err := QuantizeInt8(ts3, QuantParams{Scheme: SchemePerBlock, Scales: []float64{1, 2}, ZeroPoints: []int64{0, 0}, BlockSize: 2, Signedness: SignednessSigned})
	if err != nil {
		t.Fatal(err)
	}
	defer pb.Close()
	gotb, _ := tensor.Read[int8](pb)
	wantb := []int8{1, 2, 2, 2}
	for i := range wantb {
		if gotb[i] != wantb[i] {
			t.Fatalf("blockwise[%d]=%d want %d", i, gotb[i], wantb[i])
		}
	}
}

func TestT49_GoldenSaturationScaleMetadata(t *testing.T) {
	ts, err := tensor.From[float32]([]float32{1000, -1000}, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer ts.Close()
	p := QuantParams{Scheme: SchemePerTensor, Scales: []float64{1}, ZeroPoints: []int64{0}, Signedness: SignednessSigned}
	out, err := QuantizeInt8(ts, p)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	got, _ := tensor.Read[int8](out)
	if got[0] != 127 || got[1] != -128 {
		t.Fatalf("saturation got %v", got)
	}
	if err := p.Validate(); err != nil {
		t.Fatal(err)
	}
}

func TestT49_GoldenInt4PackingUnpacking(t *testing.T) {
	// values: [-8,7,-1,0,1] with scale 1 zp 0 -> packed nibbles
	ts, err := tensor.From[float32]([]float32{-8, 7, -1, 0, 1}, 5)
	if err != nil {
		t.Fatal(err)
	}
	defer ts.Close()
	params := QuantParams{Scheme: SchemePerTensor, Scales: []float64{1}, ZeroPoints: []int64{0}, Signedness: SignednessSigned}
	q, err := QuantizeInt4(ts, params)
	if err != nil {
		t.Fatal(err)
	}
	defer q.Close()
	packed, err := tensor.Read[uint8](q)
	if err != nil {
		t.Fatal(err)
	}
	// 5 elems => 3 bytes. high,low per byte: (-8,7), (-1,0), (1,0-pad)
	wantPacked := []uint8{packInt4Bytes(-8, 7), packInt4Bytes(-1, 0), packInt4Bytes(1, 0)}
	if len(packed) != len(wantPacked) {
		t.Fatalf("len=%d want %d", len(packed), len(wantPacked))
	}
	for i := range wantPacked {
		if packed[i] != wantPacked[i] {
			t.Fatalf("packed[%d]=%#x want %#x", i, packed[i], wantPacked[i])
		}
	}

	// unpack roundtrip first 4 exact, 5th exact, padding ignored by caller when using numel; current dequant returns numel bytes*2.
	back, err := DequantizeInt4(q, params)
	if err != nil {
		t.Fatal(err)
	}
	defer back.Close()
	vals, err := tensor.Read[float32](back)
	if err != nil {
		t.Fatal(err)
	}
	wantVals := []float32{-8, 7, -1, 0, 1, 0} // includes padded nibble
	for i := range wantVals {
		if vals[i] != wantVals[i] {
			t.Fatalf("unpacked[%d]=%v want %v", i, vals[i], wantVals[i])
		}
	}
}

func TestT49_QuantParamsSerializationGolden(t *testing.T) {
	p := QuantParams{Scheme: SchemePerBlock, Scales: []float64{0.5, 0.25}, ZeroPoints: []int64{1, -2}, Axis: 0, BlockSize: 32, Signedness: SignednessUnsigned, Rounding: RoundingNearest}
	b, err := p.MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}
	var p2 QuantParams
	if err := p2.UnmarshalBinary(b); err != nil {
		t.Fatal(err)
	}
	if p2.Scheme != p.Scheme || p2.Signedness != p.Signedness || p2.Rounding != p.Rounding || p2.Axis != p.Axis || p2.BlockSize != p.BlockSize {
		t.Fatalf("metadata mismatch: %+v vs %+v", p2, p)
	}
	if len(p2.Scales) != 2 || p2.Scales[0] != 0.5 || p2.Scales[1] != 0.25 || p2.ZeroPoints[0] != 1 || p2.ZeroPoints[1] != -2 {
		t.Fatalf("payload mismatch: %+v", p2)
	}
	b2, err := p2.MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(b, b2) {
		t.Fatalf("roundtrip bytes differ")
	}

	// invalid version
	bad := append([]byte(nil), b...)
	bad[0] = 99
	var p3 QuantParams
	if err := p3.UnmarshalBinary(bad); err == nil {
		t.Fatal("expected version error")
	}
}
