package adapterproto

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"net"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/polyglot"
)

func TestFrameRoundTripAndHeaderLimit(t *testing.T) {
	limits := DefaultLimits()
	var buf bytes.Buffer
	header := Header{Kind: KindCall, ProtocolVersion: ProtocolVersion, RequestID: "r1", Operation: "op"}
	if err := writeFrame(&buf, limits, header, []byte("payload")); err != nil {
		t.Fatal(err)
	}
	gotHeader, gotPayload, err := readFrame(&buf, limits)
	if err != nil {
		t.Fatal(err)
	}
	if gotHeader.Kind != KindCall || string(gotPayload) != "payload" {
		t.Fatalf("round trip mismatch: %+v %q", gotHeader, gotPayload)
	}

	// Header length di luar limit harus gagal sebelum payload dibaca.
	var oversized bytes.Buffer
	var lenBuf [4]byte
	binary.BigEndian.PutUint32(lenBuf[:], uint32(limits.MaxHeaderBytes+1))
	oversized.Write(lenBuf[:])
	if _, _, err := readFrame(&oversized, limits); err == nil {
		t.Fatal("oversized frame header must be rejected")
	}
}

func TestAssemblerEnforcesOrderTotalAndDigest(t *testing.T) {
	limits := DefaultLimits()
	limits.MaxChunkBytes = 2
	payload := []byte("abcdef")
	header := Header{Kind: KindCall, ProtocolVersion: ProtocolVersion, RequestID: "r1", ChunkCount: chunkCountFor(len(payload), 2), PayloadLen: 2, TotalPayloadLen: int64(len(payload))}
	assembler := &messageAssembler{header: header, nextSeq: 1}
	done, err := assembler.add(Header{Kind: KindChunk, Seq: 2}, []byte("cd"), limits)
	if err == nil || done {
		t.Fatal("out-of-order chunk must be rejected")
	}

	// Frame pembuka sudah membawa chunk pertama ("ab", seq 0); dua
	// chunk berikutnya menyusul sebagai seq 1 dan 2.
	assembler = &messageAssembler{header: header, buf: []byte("ab"), nextSeq: 1}
	for seq, chunk := range []string{"cd", "ef"} {
		done, err = assembler.add(Header{Kind: KindChunk, Seq: seq + 1}, []byte(chunk), limits)
		if err != nil {
			t.Fatalf("chunk %d: %v", seq, err)
		}
	}
	if !done || string(assembler.payload()) != "abcdef" {
		t.Fatalf("assembled = %v %q", done, assembler.payload())
	}

	bad := Header{Kind: KindCall, ProtocolVersion: ProtocolVersion, RequestID: "r1", ChunkCount: 1, PayloadLen: 3, PayloadSHA256: "0000000000000000000000000000000000000000000000000000000000000000"}
	if err := verifyPayloadDigest(bad, []byte("abc")); err == nil {
		t.Fatal("digest mismatch must be rejected")
	}
}

func TestAssemblerRejectsTotalBeyondPayloadLimit(t *testing.T) {
	limits := DefaultLimits()
	limits.MaxPayloadBytes = 8
	header := Header{
		Kind: KindCall, ProtocolVersion: ProtocolVersion, RequestID: "r1",
		ChunkCount: 3, PayloadLen: 2, TotalPayloadLen: 1024,
	}
	assembler := &messageAssembler{header: header, buf: []byte("ab"), nextSeq: 1}
	_, err := assembler.add(Header{Kind: KindChunk, Seq: 1}, []byte("cd"), limits)
	if err == nil {
		t.Fatal("assembled total beyond MaxPayloadBytes must be rejected before buffering grows")
	}
	var protoErr *Error
	if !errors.As(err, &protoErr) || protoErr.Code != CodePayloadTooLarge {
		t.Fatalf("error = %v, want payload-too-large", err)
	}
}

func TestDeliverClearsAssemblerState(t *testing.T) {
	client := &Client{
		pending:   map[string]chan callOutcome{"req-1": make(chan callOutcome, 1)},
		assembler: map[string]*messageAssembler{"req-1": {}},
	}
	client.deliver("req-1", callOutcome{err: newError(CodeHandlerError, "operation failed")})
	if len(client.assembler) != 0 {
		t.Fatalf("assembler state leaked after error delivery: %v", client.assembler)
	}
	if len(client.pending) != 0 {
		t.Fatalf("pending state leaked after delivery: %v", client.pending)
	}
}

func TestTensorMetaValidation(t *testing.T) {
	scalar := TensorMeta{Shape: nil, DType: "float32"}
	if n, err := scalar.ByteLen(); err != nil || n != 4 {
		t.Errorf("scalar float32 ByteLen = %d, %v; want 4", n, err)
	}
	if err := (TensorMeta{Shape: []int64{2, 3}, DType: "float32", Layout: "strided"}).Validate(); err == nil {
		t.Error("strided layout must be rejected in protocol v1")
	}
	if err := (TensorMeta{Shape: []int64{2, 3}, DType: "float32", Strides: []int64{1, 1}}).Validate(); err == nil {
		t.Error("non-contiguous strides must be rejected")
	}
	if err := (TensorMeta{Shape: []int64{2, 3}, DType: "float32", Strides: []int64{3, 1}}).Validate(); err != nil {
		t.Errorf("contiguous strides rejected: %v", err)
	}
	if err := (TensorMeta{Shape: make([]int64, MaxTensorRank+1), DType: "float32"}).Validate(); err == nil {
		t.Error("rank beyond limit must be rejected")
	}
	if err := (TensorMeta{Shape: []int64{1 << 31, 1 << 31}, DType: "float64"}).Validate(); err == nil {
		t.Error("element count overflow must be rejected")
	}
	if err := (TensorMeta{Shape: []int64{1}, DType: "float128"}).Validate(); err == nil {
		t.Error("unknown dtype must be rejected")
	}
	if err := (TensorPayload{Meta: TensorMeta{Shape: []int64{2}, DType: "float32"}, Data: []byte{1}}).Validate(); err == nil {
		t.Error("payload length mismatch must be rejected")
	}
}

func TestEncodeDecodeTensorsRejectsCorruption(t *testing.T) {
	limits := DefaultLimits()
	payloads := []TensorPayload{
		{Meta: TensorMeta{Shape: []int64{2}, DType: "int32"}, Data: []byte{1, 0, 0, 0, 2, 0, 0, 0}},
	}
	blob, err := encodeTensors(payloads)
	if err != nil {
		t.Fatal(err)
	}
	got, err := decodeTensors(blob, limits)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || len(got[0].Data) != 8 {
		t.Fatalf("decode mismatch: %+v", got)
	}
	// Payload hasil decode adalah salinan bebas alias dari blob sumber.
	for i := range blob {
		blob[i] = 0xff
	}
	if got[0].Data[0] == 0xff {
		t.Fatal("decodeTensors must copy tensor data, not alias the input blob")
	}
	if _, err := decodeTensors(blob[:len(blob)-2], limits); err == nil {
		t.Fatal("truncated tensor blob must be rejected")
	}
}

func BenchmarkEncodeTensors1MiB(b *testing.B) {
	payloads := []TensorPayload{{
		Meta: TensorMeta{Shape: []int64{262144}, DType: "float32", Layout: "contiguous"},
		Data: make([]byte, 262144*4),
	}}
	b.SetBytes(int64(len(payloads[0].Data)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := encodeTensors(payloads); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkDecodeTensors1MiB(b *testing.B) {
	limits := DefaultLimits()
	blob, err := encodeTensors([]TensorPayload{{
		Meta: TensorMeta{Shape: []int64{262144}, DType: "float32", Layout: "contiguous"},
		Data: make([]byte, 262144*4),
	}})
	if err != nil {
		b.Fatal(err)
	}
	b.SetBytes(int64(len(blob)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := decodeTensors(blob, limits); err != nil {
			b.Fatal(err)
		}
	}
}

func TestRawProtocolMismatchIsRejected(t *testing.T) {
	auth := func(context.Context, string) (string, error) { return "worker-1", nil }
	server, err := NewServer(ServerOptions{
		Advertisement: polyglot.Advertisement{
			AdapterID:             "raw-worker",
			Language:              polyglot.LanguageRust,
			ProtocolVersion:       polyglot.ProtocolVersion,
			ImplementationVersion: "1.0.0",
			Operations:            []polyglot.OperationCapability{{Name: "op.ping", Level: polyglot.IntegrationOptional}},
		},
		Authenticator: auth,
		Handlers: map[string]Handler{
			"op.ping": func(context.Context, *Call) ([]TensorPayload, error) { return nil, nil },
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	clientConn, serverConn := net.Pipe()
	done := make(chan error, 1)
	go func() { done <- server.ServeConn(context.Background(), serverConn) }()
	hello := Header{Kind: KindHello, ProtocolVersion: ProtocolVersion + 41, Credential: "x"}
	if err := writeFrame(clientConn, DefaultLimits(), hello, nil); err != nil {
		t.Fatal(err)
	}
	_ = clientConn.SetReadDeadline(time.Now().Add(5 * time.Second))
	header, _, err := readFrame(clientConn, DefaultLimits())
	if err != nil {
		t.Fatalf("read mismatch error frame: %v", err)
	}
	if header.Kind != KindError || header.ErrorCode != CodeProtocolMismatch {
		t.Fatalf("expected protocol-mismatch error frame, got %+v", header)
	}
	select {
	case err := <-done:
		if !errors.Is(err, errs.ErrUnsupportedSerializationVersion) {
			t.Fatalf("ServeConn error = %v, want version sentinel", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("ServeConn did not return after mismatch")
	}
	_ = clientConn.Close()
}
