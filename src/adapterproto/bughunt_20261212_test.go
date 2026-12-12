package adapterproto

import (
	"encoding/binary"
	"encoding/json"
	"testing"
)

// Bug hunt 2026-12-12: rentang tumpang tindih tidak boleh teramplifikasi
// menjadi salinan tanpa batas total.
func TestDecodeTensorsRejectsOverlappingCopyAmplification(t *testing.T) {
	wires := make([]tensorWire, 100)
	for i := range wires {
		wires[i] = tensorWire{
			Meta:   TensorMeta{Shape: []int64{16}, DType: "float32"},
			Offset: 0,
			Length: 64,
		}
	}
	metaJSON, err := json.Marshal(wires)
	if err != nil {
		t.Fatal(err)
	}
	blob := make([]byte, 4, 4+len(metaJSON)+64)
	binary.BigEndian.PutUint32(blob, uint32(len(metaJSON)))
	blob = append(blob, metaJSON...)
	blob = append(blob, make([]byte, 64)...)
	limits := Limits{MaxPayloadBytes: 1024}
	_, err = decodeTensors(blob, limits)
	if err == nil {
		t.Fatal("decodeTensors with 100 overlapping copies succeeded, want rejection")
	}
	protoErr, ok := err.(*Error)
	if !ok || protoErr.Code != CodePayloadTooLarge {
		t.Fatalf("decodeTensors error = %v, want CodePayloadTooLarge", err)
	}
}
