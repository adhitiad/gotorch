package distributed

import (
	"bytes"
	"testing"
)

func TestCollectiveWireRoundTrip(t *testing.T) {
	header := collectiveWireHeader{
		Op:         CollectiveTypeAllReduce,
		Kind:       collectiveMessageData,
		ChunkIndex: 1,
		ChunkCount: 2,
		TotalBytes: 100,
		DType:      collectiveDTypeFloat64,
		ChunkSize:  60,
	}
	data := bytes.Repeat([]byte{0xAB}, 40)
	payload := encodeCollectivePayload(header, data)
	got, chunk, err := decodeCollectivePayload(payload)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	if got != header {
		t.Fatalf("header = %+v, want %+v", got, header)
	}
	if !bytes.Equal(chunk, data) {
		t.Fatalf("chunk tidak sama dengan data asli")
	}

	ack := encodeCollectivePayload(collectiveWireHeader{
		Op: CollectiveTypeBroadcast, Kind: collectiveMessageAck, DType: collectiveDTypeFloat32,
	}, nil)
	if _, chunk, err := decodeCollectivePayload(ack); err != nil || len(chunk) != 0 {
		t.Fatalf("ack decode: chunk=%d err=%v", len(chunk), err)
	}
}

func TestCollectiveWireRejectsMalformed(t *testing.T) {
	valid := encodeCollectivePayload(collectiveWireHeader{
		Op:         CollectiveTypeAllReduce,
		Kind:       collectiveMessageData,
		ChunkIndex: 0,
		ChunkCount: 2,
		TotalBytes: 100,
		DType:      collectiveDTypeFloat64,
		ChunkSize:  60,
	}, bytes.Repeat([]byte{1}, 60))
	mutate := func(index int, value byte) []byte {
		payload := append([]byte(nil), valid...)
		payload[index] = value
		return payload
	}
	cases := []struct {
		name    string
		payload []byte
	}{
		{"kosong", nil},
		{"header pendek", valid[:collectiveHeaderBytes-1]},
		{"magic salah", mutate(0, 0)},
		{"versi salah", mutate(1, 2)},
		{"op tidak dikenal", mutate(2, 99)},
		{"kind tidak dikenal", mutate(3, 99)},
		{"dtype tidak dikenal", mutate(12, 99)},
		{"chunk count nol", mutate(6, 0)},
		{"chunk size nol", mutate(13, 0)},
		{"payload terpotong", valid[:len(valid)-1]},
	}
	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			if _, _, err := decodeCollectivePayload(testCase.payload); err == nil {
				t.Fatal("decode harus menolak payload malformed")
			}
		})
	}

	ackWithData := encodeCollectivePayload(collectiveWireHeader{
		Op: CollectiveTypeBroadcast, Kind: collectiveMessageAck, DType: collectiveDTypeFloat32,
	}, []byte{1})
	if _, _, err := decodeCollectivePayload(ackWithData); err == nil {
		t.Fatal("ack dengan data harus ditolak")
	}
}

func TestCollectiveAssemblerRejectsDuplicateChunk(t *testing.T) {
	engine := &NetworkCollectiveEngine{cfg: NetworkCollectiveConfig{Limits: DefaultResourceLimits()}}
	header := collectiveWireHeader{
		Op:         CollectiveTypeAllReduce,
		Kind:       collectiveMessageData,
		ChunkIndex: 0,
		ChunkCount: 2,
		TotalBytes: 8,
		DType:      collectiveDTypeFloat64,
		ChunkSize:  4,
	}
	assembler, err := engine.newAssembler(header)
	if err != nil {
		t.Fatalf("newAssembler: %v", err)
	}
	chunk := []byte{1, 2, 3, 4}
	if err := assembler.add(header, chunk); err != nil {
		t.Fatalf("chunk pertama: %v", err)
	}
	if err := assembler.add(header, chunk); err == nil {
		t.Fatal("chunk duplikat harus ditolak")
	}
	if assembler.complete() {
		t.Fatal("assembler tidak boleh lengkap hanya dari chunk duplikat")
	}
	inconsistent := header
	inconsistent.ChunkIndex = 1
	inconsistent.ChunkSize = 5
	if err := assembler.add(inconsistent, chunk); err == nil {
		t.Fatal("metadata chunk tidak konsisten harus ditolak")
	}
	second := header
	second.ChunkIndex = 1
	if err := assembler.add(second, chunk); err != nil {
		t.Fatalf("chunk kedua: %v", err)
	}
	if !assembler.complete() {
		t.Fatal("assembler harus lengkap setelah semua chunk unik diterima")
	}
}
