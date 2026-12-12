// Package adapterproto mendefinisikan protokol worker compute eksternal
// yang berversi, terikat, dan terautentikasi untuk GoTorch.
//
// Protokol ini adalah lapisan transport di atas kebijakan negosiasi
// src/polyglot: handshake menukar advertisement polyglot, server
// mengautentikasi kredensial lewat callback Authenticator yang dipasok
// aplikasi (mis. adaptor dari gateway.WorkerAuthenticator atau kredensial
// fleet), dan setiap operasi tensor berjalan sebagai pesan berbingkai
// dengan batas ukuran, deadline, pembatalan, chunking, dan cache
// idempotensi yang eksplisit.
//
// Paket ini tidak menjalankan kode dari jaringan: handler operasi adalah
// fungsi Go yang diregistrasikan aplikasi, dipanggil hanya untuk operasi
// yang diiklankan server dan lolos negosiasi. Tidak ada eksekusi perintah
// arbitrer, tidak ada muat kode, dan tidak ada jalur pintas yang melewati
// autentikasi handshake.
package adapterproto

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// ProtocolVersion adalah versi protokol wire yang diimplementasikan
// paket ini. Client dan server dengan versi berbeda gagal pada handshake.
const ProtocolVersion = 1

// Kind adalah jenis pesan dalam satu frame protokol.
type Kind string

const (
	// KindHello adalah pesan handshake pertama client.
	KindHello Kind = "hello"
	// KindHelloAck adalah jawaban handshake server berisi advertisement.
	KindHelloAck Kind = "hello_ack"
	// KindCall membuka satu panggilan operasi; payload utuhnya dapat
	// menyusul sebagai frame KindChunk.
	KindCall Kind = "call"
	// KindChunk membawa satu potongan payload panggilan/hasil.
	KindChunk Kind = "chunk"
	// KindResult membawa hasil satu panggilan; payload utuhnya dapat
	// menyusul sebagai frame KindChunk.
	KindResult Kind = "result"
	// KindError membawa kegagalan terstruktur satu panggilan.
	KindError Kind = "error"
	// KindCancel membatalkan satu panggilan yang sedang berjalan.
	KindCancel Kind = "cancel"
	// KindShutdown memulai graceful shutdown connection.
	KindShutdown Kind = "shutdown"
	// KindBye adalah jawaban shutdown setelah handler berhenti.
	KindBye Kind = "bye"
)

// String mengembalikan nama kanonik jenis pesan.
func (k Kind) String() string { return string(k) }

// Validate memeriksa apakah jenis pesan dikenal.
func (k Kind) Validate() error {
	switch k {
	case KindHello, KindHelloAck, KindCall, KindChunk, KindResult, KindError, KindCancel, KindShutdown, KindBye:
		return nil
	default:
		return fmt.Errorf("%w: unknown message kind %q", errs.ErrInvalidArgument, string(k))
	}
}

// Kode kegagalan terstruktur. Himpunan tertutup; teks bebas hanya pada
// pesan, yang tidak boleh membocorkan payload atau kredensial.
const (
	// CodeUnauthorized menandai kegagalan autentikasi handshake.
	CodeUnauthorized = "unauthorized"
	// CodeProtocolMismatch menandai versi protokol yang tidak didukung.
	CodeProtocolMismatch = "protocol-version-mismatch"
	// CodeUnsupportedOperation menandai operasi di luar advertisement.
	CodeUnsupportedOperation = "unsupported-operation"
	// CodeInvalidRequest menandai pesan yang melanggar kontrak protokol.
	CodeInvalidRequest = "invalid-request"
	// CodePayloadTooLarge menandai payload yang melampaui Limits.
	CodePayloadTooLarge = "payload-too-large"
	// CodeResourceExhausted menandai batas konkurensi/cache yang penuh.
	CodeResourceExhausted = "resource-exhausted"
	// CodeCancelled menandai panggilan yang dibatalkan pemanggil.
	CodeCancelled = "cancelled"
	// CodeTimeout menandai panggilan yang melewati deadline-nya.
	CodeTimeout = "timeout"
	// CodeNegotiationIncompatible menandai negosiasi polyglot yang gagal.
	CodeNegotiationIncompatible = "negotiation-incompatible"
	// CodeDuplicateRequest menandai RequestID yang sedang berjalan.
	CodeDuplicateRequest = "duplicate-request"
	// CodeHandlerError menandai handler operasi mengembalikan error.
	CodeHandlerError = "handler-error"
	// CodeInternal menandai kegagalan internal yang tidak terklasifikasi.
	CodeInternal = "internal"
)

// Sentinel untuk kegagalan protokol yang khas. Error yang dikembalikan
// API paket ini adalah *Error dan mendukung errors.Is terhadap sentinel
// ini maupun sentinel errs terkait.
var (
	// ErrUnauthorized menandai kredensial handshake yang ditolak.
	ErrUnauthorized = errors.New("gotorch: adapter worker unauthorized")
	// ErrNegotiationIncompatible menandai kegagalan negosiasi polyglot.
	ErrNegotiationIncompatible = errors.New("gotorch: adapter negotiation incompatible")
	// ErrTransport menandai kegagalan koneksi transport. Kegagalan ini
	// retriable oleh client sesuai RetryPolicy.
	ErrTransport = errors.New("gotorch: adapter transport failure")
)

// Error adalah kegagalan terstruktur protokol. Code adalah himpunan
// tertutup yang stabil untuk otomasi; Message adalah teks bebas
// berbatas yang tidak pernah berisi payload tensor atau kredensial.
type Error struct {
	Code     string
	Message  string
	sentinel error
}

// Error mengembalikan ringkasan kode dan pesan.
func (e *Error) Error() string {
	if e == nil {
		return "<nil>"
	}
	if e.Message != "" {
		return fmt.Sprintf("gotorch: adapter %s: %s", e.Code, e.Message)
	}
	return fmt.Sprintf("gotorch: adapter %s", e.Code)
}

// Unwrap mengembalikan sentinel yang sesuai dengan Code.
func (e *Error) Unwrap() error {
	if e == nil || e.sentinel == nil {
		return errs.ErrInternal
	}
	return e.sentinel
}

func newError(code, message string) *Error {
	return &Error{Code: code, Message: message, sentinel: sentinelFor(code)}
}

func sentinelFor(code string) error {
	switch code {
	case CodeUnauthorized:
		return ErrUnauthorized
	case CodeProtocolMismatch:
		return errs.ErrUnsupportedSerializationVersion
	case CodeUnsupportedOperation:
		return errs.ErrUnsupportedOperation
	case CodeInvalidRequest:
		return errs.ErrInvalidArgument
	case CodePayloadTooLarge, CodeResourceExhausted:
		return errs.ErrResourceExhausted
	case CodeCancelled:
		return context.Canceled
	case CodeTimeout:
		return context.DeadlineExceeded
	case CodeNegotiationIncompatible:
		return ErrNegotiationIncompatible
	default:
		return errs.ErrInternal
	}
}

// Authenticator memverifikasi kredensial handshake dan mengembalikan
// identitas worker yang terautentikasi. Implementasi aplikasi mengikat
// callback ini ke batas kepercayaan yang ada (mis. adaptor tipis dari
// gateway.WorkerAuthenticator atau credential provider fleet); paket ini
// tidak menyimpan token dan nil Authenticator berarti semua handshake
// ditolak.
type Authenticator func(ctx context.Context, credential string) (string, error)

// Header adalah metadata satu frame. Payload frame tidak termasuk dalam
// header; panjangnya dinyatakan PayloadLen dan (untuk pesan utuh yang
// terchunk) dicakup PayloadSHA256 atas payload gabungan.
type Header struct {
	Kind            Kind   `json:"kind"`
	ProtocolVersion int    `json:"protocol_version"`
	RequestID       string `json:"request_id,omitempty"`
	Operation       string `json:"operation,omitempty"`
	// Credential hanya terisi pada KindHello dan tidak pernah dicatat.
	Credential string `json:"credential,omitempty"`
	// Identity hanya terisi pada KindHelloAck: identitas yang
	// terautentikasi oleh server untuk connection ini.
	Identity string `json:"identity,omitempty"`
	// TenantID dan CorrelationID adalah klaim propagasi dari konteks
	// observability pemanggil (lihat context.go). Keduanya hanya pada
	// frame call/result; tenant bukan autentikasi — autentikasi tetap
	// kredensial handshake — dan nilainya tidak pernah dipakai sebagai
	// bukti izin di server.
	TenantID      string `json:"tenant_id,omitempty"`
	CorrelationID string `json:"correlation_id,omitempty"`
	// Advertisement hanya terisi pada KindHelloAck.
	Advertisement *advertisementWire `json:"advertisement,omitempty"`
	Seq           int                `json:"seq,omitempty"`
	ChunkCount    int                `json:"chunk_count,omitempty"`
	// PayloadLen adalah panjang payload frame ini saja (diisi ulang
	// writeFrame dari payload yang sebenarnya ditulis).
	PayloadLen int64 `json:"payload_len"`
	// TotalPayloadLen adalah panjang payload gabungan satu pesan utuh;
	// hanya bermakna pada frame pembuka call/result. Nol berarti sama
	// dengan PayloadLen frame pembuka.
	TotalPayloadLen int64  `json:"total_payload_len,omitempty"`
	PayloadSHA256   string `json:"payload_sha256,omitempty"`
	TimeoutMillis   int64  `json:"timeout_millis,omitempty"`
	ErrorCode       string `json:"error_code,omitempty"`
	ErrorMessage    string `json:"error_message,omitempty"`
}

// Limits membatasi semua ukuran dan jumlah dalam protokol. Nilai nol
// pada konstruktor Server/Client berarti DefaultLimits untuk field itu.
type Limits struct {
	// MaxHeaderBytes membatasi header JSON satu frame.
	MaxHeaderBytes int
	// MaxPayloadBytes membatasi payload utuh satu panggilan/hasil.
	MaxPayloadBytes int64
	// MaxChunkBytes membatasi payload satu frame chunk.
	MaxChunkBytes int
	// MaxConcurrentCalls membatasi handler yang berjalan bersamaan per server.
	MaxConcurrentCalls int
	// MaxPendingCalls membatasi panggilan client yang menunggu hasil
	// secara bersamaan; kelebihan ditolak lokal sebagai
	// resource-exhausted sebelum dikirim.
	MaxPendingCalls int
	// MaxCachedResults membatasi cache idempotensi server (0 menonaktifkan).
	MaxCachedResults int
	// MaxCachedBytes membatasi total byte payload cache idempotensi.
	MaxCachedBytes int64
	// HandshakeTimeout membatasi durasi handshake per connection.
	HandshakeTimeout time.Duration
	// MaxCallDuration membatasi TimeoutMillis yang diterima server.
	MaxCallDuration time.Duration
	// MaxConnections membatasi connection konkuren yang diterima Serve;
	// kelebihan ditutup segera tanpa handshake.
	MaxConnections int
}

// DefaultLimits mengembalikan batas default yang diterapkan paket ini.
func DefaultLimits() Limits {
	return Limits{
		MaxHeaderBytes:     64 << 10,
		MaxPayloadBytes:    64 << 20,
		MaxChunkBytes:      1 << 20,
		MaxConcurrentCalls: 4,
		MaxPendingCalls:    64,
		MaxCachedResults:   128,
		MaxCachedBytes:     64 << 20,
		HandshakeTimeout:   5 * time.Second,
		MaxCallDuration:    5 * time.Minute,
		MaxConnections:     128,
	}
}

const maxHeaderHardLimit = 1 << 20

// Validate memeriksa Limits setelah pengisian default oleh withDefaults.
func (l Limits) Validate() error {
	if l.MaxHeaderBytes <= 0 || l.MaxHeaderBytes > maxHeaderHardLimit {
		return fmt.Errorf("%w: MaxHeaderBytes must be in (0,%d]", errs.ErrInvalidArgument, maxHeaderHardLimit)
	}
	if l.MaxPayloadBytes <= 0 {
		return fmt.Errorf("%w: MaxPayloadBytes must be positive", errs.ErrInvalidArgument)
	}
	if l.MaxChunkBytes <= 0 || int64(l.MaxChunkBytes) > l.MaxPayloadBytes {
		return fmt.Errorf("%w: MaxChunkBytes must be in (0,MaxPayloadBytes]", errs.ErrInvalidArgument)
	}
	if l.MaxConcurrentCalls <= 0 || l.MaxConcurrentCalls > 1024 {
		return fmt.Errorf("%w: MaxConcurrentCalls must be in [1,1024]", errs.ErrInvalidArgument)
	}
	if l.MaxPendingCalls <= 0 || l.MaxPendingCalls > 10000 {
		return fmt.Errorf("%w: MaxPendingCalls must be in [1,10000]", errs.ErrInvalidArgument)
	}
	if l.MaxCachedResults < 0 || l.MaxCachedResults > 4096 {
		return fmt.Errorf("%w: MaxCachedResults must be in [0,4096]", errs.ErrInvalidArgument)
	}
	if l.MaxCachedBytes < 0 {
		return fmt.Errorf("%w: MaxCachedBytes must not be negative", errs.ErrInvalidArgument)
	}
	if l.HandshakeTimeout <= 0 || l.HandshakeTimeout > time.Minute {
		return fmt.Errorf("%w: HandshakeTimeout must be in (0,1m]", errs.ErrInvalidArgument)
	}
	if l.MaxCallDuration <= 0 || l.MaxCallDuration > 24*time.Hour {
		return fmt.Errorf("%w: MaxCallDuration must be in (0,24h]", errs.ErrInvalidArgument)
	}
	if l.MaxConnections <= 0 || l.MaxConnections > 10000 {
		return fmt.Errorf("%w: MaxConnections must be in [1,10000]", errs.ErrInvalidArgument)
	}
	return nil
}

func (l Limits) withDefaults() Limits {
	def := DefaultLimits()
	if l.MaxHeaderBytes == 0 {
		l.MaxHeaderBytes = def.MaxHeaderBytes
	}
	if l.MaxPayloadBytes == 0 {
		l.MaxPayloadBytes = def.MaxPayloadBytes
	}
	if l.MaxChunkBytes == 0 {
		l.MaxChunkBytes = def.MaxChunkBytes
	}
	if l.MaxConcurrentCalls == 0 {
		l.MaxConcurrentCalls = def.MaxConcurrentCalls
	}
	if l.MaxPendingCalls == 0 {
		l.MaxPendingCalls = def.MaxPendingCalls
	}
	if l.MaxCachedResults == 0 {
		l.MaxCachedResults = def.MaxCachedResults
	}
	if l.MaxCachedBytes == 0 {
		l.MaxCachedBytes = def.MaxCachedBytes
	}
	if l.HandshakeTimeout == 0 {
		l.HandshakeTimeout = def.HandshakeTimeout
	}
	if l.MaxCallDuration == 0 {
		l.MaxCallDuration = def.MaxCallDuration
	}
	if l.MaxConnections == 0 {
		l.MaxConnections = def.MaxConnections
	}
	return l
}
