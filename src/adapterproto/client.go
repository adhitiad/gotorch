package adapterproto

import (
	"context"
	"fmt"
	"net"
	"sync"
	"sync/atomic"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/polyglot"
)

// RetryPolicy membatasi percobaan ulang client. Retry hanya terjadi
// pada kegagalan transport (connection hilang/putus di tengah jalan),
// tidak pada error frame aplikasi yang terstruktur. RequestID yang sama
// dipakai ulang pada setiap percobaan sehingga cache idempotensi server
// dapat mengenali pengiriman ulang panggilan yang sudah selesai.
type RetryPolicy struct {
	// MaxAttempts adalah jumlah percobaan maksimum termasuk percobaan
	// pertama. Nol berarti satu percobaan.
	MaxAttempts int
	// Backoff adalah jeda dasar antarpercobaan; percobaan berikutnya
	// menunggu dua kali lipat, dibatasi 8x lipat. Nol berarti tanpa jeda.
	Backoff time.Duration
}

func (p RetryPolicy) validate() error {
	if p.MaxAttempts < 0 || p.MaxAttempts > 5 {
		return fmt.Errorf("%w: MaxAttempts must be in [0,5]", errs.ErrInvalidArgument)
	}
	if p.Backoff < 0 || p.Backoff > time.Minute {
		return fmt.Errorf("%w: Backoff must be in [0,1m]", errs.ErrInvalidArgument)
	}
	return nil
}

func (p RetryPolicy) attempts() int {
	if p.MaxAttempts <= 0 {
		return 1
	}
	return p.MaxAttempts
}

// ClientOptions mengonfigurasi Client. Dial dan Host wajib diisi:
// Dial memasok connection baru (loopback, TCP, atau pipe uji), Host
// adalah kebutuhan negosiasi polyglot yang dinyatakan host.
type ClientOptions struct {
	Dial       func(ctx context.Context) (net.Conn, error)
	Credential string
	Host       polyglot.HostRequirements
	Limits     Limits
	Retry      RetryPolicy
	// RequestTimeout adalah deadline default per panggilan bila ctx
	// pemanggil tidak memiliki deadline. Nol berarti tanpa deadline
	// tambahan dari client (tetap tunduk pada MaxCallDuration server).
	RequestTimeout time.Duration
}

// Client adalah sisi host protokol. Satu Client memakai satu connection
// aktif dan mendukung panggilan konkuren dengan RequestID berbeda.
type Client struct {
	opts   ClientOptions
	limits Limits

	connectMu  sync.Mutex
	mu         sync.Mutex
	conn       net.Conn
	writer     *frameWriter
	adv        polyglot.Advertisement
	identity   string
	pending    map[string]chan callOutcome
	assembler  map[string]*messageAssembler
	closed     bool
	readerDone chan struct{}
	counter    atomic.Uint64
}

type callOutcome struct {
	payload []byte
	err     error
}

// NewClient memvalidasi opsi client tanpa membuka connection.
func NewClient(opts ClientOptions) (*Client, error) {
	if opts.Dial == nil {
		return nil, fmt.Errorf("%w: nil Dial", errs.ErrInvalidArgument)
	}
	if err := opts.Host.Validate(); err != nil {
		return nil, fmt.Errorf("host requirements: %w", err)
	}
	if err := opts.Retry.validate(); err != nil {
		return nil, err
	}
	if opts.RequestTimeout < 0 {
		return nil, fmt.Errorf("%w: RequestTimeout must not be negative", errs.ErrInvalidArgument)
	}
	limits := opts.Limits.withDefaults()
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	return &Client{opts: opts, limits: limits, pending: make(map[string]chan callOutcome), assembler: make(map[string]*messageAssembler)}, nil
}

// Connect membuka connection, melakukan handshake terautentikasi, dan
// menegosiasikan advertisement server terhadap HostRequirements.
// Connect idempoten: panggilan berikutnya pada client yang sudah
// terhubung langsung kembali.
func (c *Client) Connect(ctx context.Context) error {
	c.connectMu.Lock()
	defer c.connectMu.Unlock()
	c.mu.Lock()
	already := c.conn != nil && !c.closed
	c.mu.Unlock()
	if already {
		return nil
	}
	conn, err := c.opts.Dial(ctx)
	if err != nil {
		return fmt.Errorf("%w: dial: %w", ErrTransport, err)
	}
	identity, adv, err := c.handshake(ctx, conn)
	if err != nil {
		_ = conn.Close()
		return err
	}
	result, err := polyglot.Negotiate(adv, c.opts.Host)
	if err != nil {
		_ = conn.Close()
		return err
	}
	if result.Status != polyglot.NegotiationCompatible {
		_ = conn.Close()
		return &Error{
			Code:     CodeNegotiationIncompatible,
			Message:  fmt.Sprintf("negotiation failed: %v", result.Reasons),
			sentinel: ErrNegotiationIncompatible,
		}
	}
	c.mu.Lock()
	c.conn = conn
	c.writer = &frameWriter{w: conn, limits: c.limits}
	c.adv = adv
	c.identity = identity
	c.closed = false
	c.readerDone = make(chan struct{})
	c.mu.Unlock()
	go c.readLoop(conn)
	return nil
}

func (c *Client) handshake(ctx context.Context, conn net.Conn) (string, polyglot.Advertisement, error) {
	helloTimeout := c.limits.HandshakeTimeout
	if deadline, ok := ctx.Deadline(); ok {
		if until := time.Until(deadline); until > 0 && until < helloTimeout {
			helloTimeout = until
		}
	}
	if err := conn.SetDeadline(time.Now().Add(helloTimeout)); err != nil {
		return "", polyglot.Advertisement{}, err
	}
	defer func() { _ = conn.SetDeadline(time.Time{}) }()
	hello := Header{Kind: KindHello, ProtocolVersion: ProtocolVersion, Credential: c.opts.Credential}
	if err := writeFrame(conn, c.limits, hello, nil); err != nil {
		return "", polyglot.Advertisement{}, fmt.Errorf("%w: %w", ErrTransport, err)
	}
	header, _, err := readFrame(conn, c.limits)
	if err != nil {
		return "", polyglot.Advertisement{}, fmt.Errorf("%w: %w", ErrTransport, err)
	}
	switch header.Kind {
	case KindError:
		return "", polyglot.Advertisement{}, &Error{Code: header.ErrorCode, Message: header.ErrorMessage, sentinel: sentinelFor(header.ErrorCode)}
	case KindHelloAck:
	default:
		return "", polyglot.Advertisement{}, newError(CodeInvalidRequest, "expected hello_ack from server")
	}
	if header.ProtocolVersion != ProtocolVersion {
		return "", polyglot.Advertisement{}, newError(CodeProtocolMismatch, "server protocol version mismatch")
	}
	adv, err := advertisementFromWire(header.Advertisement)
	if err != nil {
		return "", polyglot.Advertisement{}, newError(CodeInvalidRequest, "server advertisement is missing")
	}
	if err := adv.Validate(); err != nil {
		return "", polyglot.Advertisement{}, newError(CodeInvalidRequest, "server advertisement is invalid")
	}
	return header.Identity, adv, nil
}

// Advertisement mengembalikan advertisement yang dinegosiasikan.
// Memanggilnya sebelum Connect berhasil mengembalikan advertisement kosong.
func (c *Client) Advertisement() polyglot.Advertisement {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.adv.Clone()
}

// Identity mengembalikan identitas worker terautentikasi dari handshake.
func (c *Client) Identity() string {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.identity
}

func (c *Client) readLoop(conn net.Conn) {
	defer close(c.readerDone)
	for {
		header, payload, err := readFrame(conn, c.limits)
		if err != nil {
			c.failAllPending(fmt.Errorf("%w: %w", ErrTransport, err))
			return
		}
		switch header.Kind {
		case KindResult:
			if err := c.validateResultHeader(header, payload); err != nil {
				c.deliver(header.RequestID, callOutcome{err: err})
				continue
			}
			if header.ChunkCount <= 1 {
				c.deliver(header.RequestID, callOutcome{payload: payload})
			} else {
				total := header.TotalPayloadLen
				if total == 0 {
					total = header.PayloadLen
				}
				c.mu.Lock()
				if total > c.limits.MaxPayloadBytes {
					c.mu.Unlock()
					c.deliver(header.RequestID, callOutcome{err: newError(CodePayloadTooLarge, "chunked payload exceeds limit")})
					continue
				}
				if _, exists := c.assembler[header.RequestID]; !exists && len(c.assembler) >= c.limits.MaxPendingCalls {
					c.mu.Unlock()
					c.deliver(header.RequestID, callOutcome{err: newError(CodePayloadTooLarge, "too many in-flight chunked assemblies")})
					continue
				}
				c.assembler[header.RequestID] = &messageAssembler{header: header, buf: append([]byte(nil), payload...), nextSeq: 1}
				c.mu.Unlock()
			}
		case KindChunk:
			c.mu.Lock()
			assembler, ok := c.assembler[header.RequestID]
			c.mu.Unlock()
			if !ok {
				continue
			}
			done, err := assembler.add(header, payload, c.limits)
			if err != nil {
				c.mu.Lock()
				delete(c.assembler, header.RequestID)
				c.mu.Unlock()
				c.deliver(header.RequestID, callOutcome{err: err})
				continue
			}
			if done {
				c.mu.Lock()
				delete(c.assembler, header.RequestID)
				c.mu.Unlock()
				c.deliver(header.RequestID, callOutcome{payload: assembler.payload()})
			}
		case KindError:
			code := header.ErrorCode
			if code == "" {
				code = CodeInternal
			}
			c.deliver(header.RequestID, callOutcome{err: &Error{Code: code, Message: header.ErrorMessage, sentinel: sentinelFor(code)}})
		default:
			// Frame tak dikenal dari server setelah handshake adalah
			// pelanggaran protokol: putuskan connection dan gagalkan
			// semua panggilan tertunda agar tidak ada yang menggantung.
			c.failAllPending(fmt.Errorf("%w: unknown frame kind %v", ErrTransport, header.Kind))
			_ = conn.Close()
			return
		}
	}
}

func (c *Client) validateResultHeader(header Header, payload []byte) error {
	if !validRequestID(header.RequestID) {
		return newError(CodeInvalidRequest, "result with invalid request id")
	}
	if header.ChunkCount <= 1 {
		return verifyPayloadDigest(header, payload)
	}
	return nil
}

func (c *Client) deliver(requestID string, outcome callOutcome) {
	c.mu.Lock()
	ch, ok := c.pending[requestID]
	if ok {
		delete(c.pending, requestID)
	}
	// Outcome apa pun mengakhiri panggilan itu: buang state assembler
	// yang mungkin tertinggal (mis. error frame setelah chunk hasil
	// sebagian) agar tidak menumpuk antar-panggilan.
	delete(c.assembler, requestID)
	c.mu.Unlock()
	if ok {
		ch <- outcome
	}
}

func (c *Client) failAllPending(err error) {
	c.mu.Lock()
	pending := c.pending
	c.pending = make(map[string]chan callOutcome)
	c.assembler = make(map[string]*messageAssembler)
	if c.conn != nil {
		c.conn = nil
	}
	c.mu.Unlock()
	for _, ch := range pending {
		ch <- callOutcome{err: err}
	}
}
