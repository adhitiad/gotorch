package adapterproto

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// advertisementWire adalah bentuk JSON advertisement polyglot pada wire.
// Konversi eksplisit menjaga nama field JSON protokol tetap snake_case
// dan stabil, terlepas dari tag JSON tipe polyglot.
type advertisementWire struct {
	AdapterID             string          `json:"adapter_id"`
	Language              string          `json:"language"`
	ProtocolVersion       int             `json:"protocol_version"`
	ImplementationVersion string          `json:"implementation_version"`
	Operations            []operationWire `json:"operations"`
}

type operationWire struct {
	Name  string `json:"name"`
	Level string `json:"level"`
}

// writeFrame menulis satu frame: [uint32 BE headerLen][header JSON][payload].
// Header.PayloadLen diisi dari payload; header hasil marshal yang
// melebihi MaxHeaderBytes ditolak sebelum ditulis.
func writeFrame(w io.Writer, limits Limits, header Header, payload []byte) error {
	header.PayloadLen = int64(len(payload))
	headerJSON, err := marshalHeader(header)
	if err != nil {
		return err
	}
	if len(headerJSON) > limits.MaxHeaderBytes {
		return fmt.Errorf("%w: frame header exceeds %d bytes", errs.ErrResourceExhausted, limits.MaxHeaderBytes)
	}
	var lenBuf [4]byte
	binary.BigEndian.PutUint32(lenBuf[:], uint32(len(headerJSON)))
	if _, err := w.Write(lenBuf[:]); err != nil {
		return err
	}
	if _, err := w.Write(headerJSON); err != nil {
		return err
	}
	if len(payload) > 0 {
		if _, err := w.Write(payload); err != nil {
			return err
		}
	}
	return nil
}

func marshalHeader(header Header) ([]byte, error) {
	return json.Marshal(header)
}

func decodeHeader(data []byte) (Header, error) {
	var header Header
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&header); err != nil {
		return Header{}, newError(CodeInvalidRequest, "invalid frame header")
	}
	if err := dec.Decode(&struct{}{}); err != io.EOF {
		return Header{}, newError(CodeInvalidRequest, "trailing frame header data")
	}
	if err := header.Kind.Validate(); err != nil {
		return Header{}, newError(CodeInvalidRequest, "unknown frame kind")
	}
	if header.PayloadLen < 0 {
		return Header{}, newError(CodeInvalidRequest, "negative payload length")
	}
	return header, nil
}

// readFrame membaca satu frame penuh dengan batas header dan payload.
// Payload dibaca utuh ke memori hanya sesudah PayloadLen terbukti berada
// di dalam limit.
func readFrame(r io.Reader, limits Limits) (Header, []byte, error) {
	var lenBuf [4]byte
	if _, err := io.ReadFull(r, lenBuf[:]); err != nil {
		return Header{}, nil, err
	}
	headerLen := binary.BigEndian.Uint32(lenBuf[:])
	if int64(headerLen) > int64(limits.MaxHeaderBytes) {
		return Header{}, nil, newError(CodePayloadTooLarge, "frame header exceeds limit")
	}
	headerJSON := make([]byte, headerLen)
	if _, err := io.ReadFull(r, headerJSON); err != nil {
		return Header{}, nil, err
	}
	header, err := decodeHeader(headerJSON)
	if err != nil {
		return Header{}, nil, err
	}
	if header.PayloadLen > limits.MaxPayloadBytes {
		return Header{}, nil, newError(CodePayloadTooLarge, "frame payload exceeds limit")
	}
	payload := make([]byte, header.PayloadLen)
	if header.PayloadLen > 0 {
		if _, err := io.ReadFull(r, payload); err != nil {
			return Header{}, nil, err
		}
	}
	return header, payload, nil
}

// frameWriter menserialkan penulisan frame dari banyak goroutine.
type frameWriter struct {
	mu     sync.Mutex
	w      io.Writer
	limits Limits
}

func (fw *frameWriter) writeFrame(header Header, payload []byte) error {
	fw.mu.Lock()
	defer fw.mu.Unlock()
	return writeFrame(fw.w, fw.limits, header, payload)
}

// sendMessage menulis satu pesan utuh: frame pembuka (kind dari header)
// untuk payload yang muat satu frame, atau frame pembuka plus frame
// chunk berurutan bila payload melebihi MaxChunkBytes. Header pembuka
// membawa PayloadLen total, ChunkCount, dan SHA-256 payload gabungan.
func (fw *frameWriter) sendMessage(header Header, payload []byte) error {
	fw.mu.Lock()
	defer fw.mu.Unlock()
	return sendMessageLocked(fw.w, fw.limits, header, payload)
}

func sendMessageLocked(w io.Writer, limits Limits, header Header, payload []byte) error {
	if int64(len(payload)) > limits.MaxPayloadBytes {
		return newError(CodePayloadTooLarge, "message payload exceeds limit")
	}
	sum := sha256.Sum256(payload)
	header.PayloadSHA256 = hex.EncodeToString(sum[:])
	header.TotalPayloadLen = int64(len(payload))
	header.ChunkCount = chunkCountFor(len(payload), limits.MaxChunkBytes)
	header.Seq = 0
	if err := writeFrame(w, limits, header, payload[:min(len(payload), limits.MaxChunkBytes)]); err != nil {
		return err
	}
	if header.ChunkCount <= 1 {
		return nil
	}
	rest := payload[limits.MaxChunkBytes:]
	for seq := 1; seq < header.ChunkCount; seq++ {
		end := min(len(rest), limits.MaxChunkBytes)
		chunkHeader := Header{Kind: KindChunk, ProtocolVersion: header.ProtocolVersion, RequestID: header.RequestID, Seq: seq}
		if err := writeFrame(w, limits, chunkHeader, rest[:end]); err != nil {
			return err
		}
		rest = rest[end:]
	}
	return nil
}

func chunkCountFor(totalLen, chunkBytes int) int {
	if totalLen <= chunkBytes {
		return 1
	}
	return (totalLen + chunkBytes - 1) / chunkBytes
}

// messageAssembler menyusun kembali payload terchunk satu pesan. Urutan
// frame chunk ditegakkan ketat (0,1,2,...); pelanggaran urutan,
// total, atau digest menggagalkan assembly.
type messageAssembler struct {
	header  Header
	buf     []byte
	nextSeq int
	done    bool
}

// add mengonsumsi satu frame sesudah frame pembuka. Mengembalikan true
// bila pesan utuh dan digest terverifikasi.
func (a *messageAssembler) add(header Header, payload []byte, limits Limits) (bool, error) {
	if a.done {
		return false, newError(CodeInvalidRequest, "chunk after completed message")
	}
	if header.Seq != a.nextSeq {
		return false, newError(CodeInvalidRequest, "chunk sequence out of order")
	}
	if int64(len(payload)) > int64(limits.MaxChunkBytes) {
		return false, newError(CodePayloadTooLarge, "chunk exceeds limit")
	}
	total := a.header.TotalPayloadLen
	if total == 0 {
		total = a.header.PayloadLen
	}
	if total > limits.MaxPayloadBytes {
		return false, newError(CodePayloadTooLarge, "chunked payload exceeds limit")
	}
	if int64(len(a.buf))+int64(len(payload)) > total || int64(len(a.buf))+int64(len(payload)) > limits.MaxPayloadBytes {
		return false, newError(CodeInvalidRequest, "chunked payload exceeds declared length")
	}
	a.buf = append(a.buf, payload...)
	a.nextSeq++
	if a.nextSeq < a.header.ChunkCount {
		return false, nil
	}
	if int64(len(a.buf)) != total {
		return false, newError(CodeInvalidRequest, "chunked payload length mismatch")
	}
	sum := sha256.Sum256(a.buf)
	if a.header.PayloadSHA256 != "" && hex.EncodeToString(sum[:]) != a.header.PayloadSHA256 {
		return false, newError(CodeInvalidRequest, "payload digest mismatch")
	}
	a.done = true
	return true, nil
}

func (a *messageAssembler) payload() []byte { return a.buf }
