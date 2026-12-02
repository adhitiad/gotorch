package distributed

import (
	"context"
	"crypto/tls"
	"encoding/binary"
	"fmt"
	"io"
	"net"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// TCPTransport adalah transport jaringan berbasis TCP untuk komunikasi antar worker.
// Setiap worker mendengarkan pada satu alamat dan terhubung ke peer berdasarkan
// buku alamat peer. Pesan dikirim dengan framing length-prefix (uint32 little-endian).
type TCPTransport struct {
	self      WorkerID
	ln        net.Listener
	auth      Authenticator
	limits    ResourceLimits
	tlsConfig *tls.Config

	mu     sync.RWMutex
	peers  map[WorkerID]string   // workerID -> address
	conns  map[WorkerID]net.Conn // workerID -> outbound connection
	closed bool

	incoming chan *Message
	done     chan struct{}
	wg       sync.WaitGroup
}

// TCPTransportConfig adalah konfigurasi untuk TCPTransport.
type TCPTransportConfig struct {
	Self      WorkerID
	Listen    string
	Peers     map[WorkerID]string
	Auth      Authenticator
	Limits    ResourceLimits
	QueueSize int
	TLS       TLSConfig
}

// NewTCPTransport membuat TCP transport baru yang mendengarkan pada alamat yang ditentukan.
func NewTCPTransport(cfg TCPTransportConfig) (*TCPTransport, error) {
	if cfg.Self == "" {
		return nil, fmt.Errorf("%w: self worker ID must not be empty", errs.ErrInvalidArgument)
	}
	if cfg.Listen == "" {
		return nil, fmt.Errorf("%w: listen address must not be empty", errs.ErrInvalidArgument)
	}
	if cfg.Auth == nil {
		cfg.Auth = NoopAuthenticator{}
	}
	if err := cfg.Limits.Validate(); err != nil {
		cfg.Limits = DefaultResourceLimits()
	}
	if cfg.QueueSize <= 0 {
		cfg.QueueSize = 128
	}

	var tlsCfg *tls.Config
	if cfg.TLS.IsTLSEnabled() {
		var err error
		tlsCfg, err = cfg.TLS.BuildTLSConfig()
		if err != nil {
			return nil, fmt.Errorf("build tls config: %w", err)
		}
	}

	var ln net.Listener
	var err error
	if tlsCfg != nil {
		ln, err = tls.Listen("tcp", cfg.Listen, tlsCfg)
		if err != nil {
			return nil, fmt.Errorf("listen tls %s: %w", cfg.Listen, err)
		}
	} else {
		ln, err = net.Listen("tcp", cfg.Listen)
		if err != nil {
			return nil, fmt.Errorf("listen tcp %s: %w", cfg.Listen, err)
		}
	}

	t := &TCPTransport{
		self:      cfg.Self,
		ln:        ln,
		auth:      cfg.Auth,
		limits:    cfg.Limits,
		tlsConfig: tlsCfg,
		peers:     make(map[WorkerID]string, len(cfg.Peers)),
		conns:     make(map[WorkerID]net.Conn),
		incoming:  make(chan *Message, cfg.QueueSize),
		done:      make(chan struct{}),
	}
	for id, addr := range cfg.Peers {
		if id == "" || addr == "" {
			ln.Close()
			return nil, fmt.Errorf("%w: peer id and address must not be empty", errs.ErrInvalidArgument)
		}
		t.peers[id] = addr
	}

	t.wg.Add(1)
	go t.acceptLoop()
	return t, nil
}

// Addr mengembalikan alamat listen aktual.
func (t *TCPTransport) Addr() string {
	if t == nil || t.ln == nil {
		return ""
	}
	return t.ln.Addr().String()
}

// RegisterPeer mendaftarkan atau memperbarui alamat peer.
func (t *TCPTransport) RegisterPeer(id WorkerID, addr string) error {
	if t == nil {
		return fmt.Errorf("%w: nil transport", errs.ErrInvalidArgument)
	}
	if id == "" || addr == "" {
		return fmt.Errorf("%w: peer id and address must not be empty", errs.ErrInvalidArgument)
	}
	t.mu.Lock()
	t.peers[id] = addr
	// Tutup koneksi lama agar koneksi baru dibuat saat send berikutnya.
	if conn, ok := t.conns[id]; ok {
		_ = conn.Close()
		delete(t.conns, id)
	}
	t.mu.Unlock()
	return nil
}

// Send mengirim pesan ke worker target melalui TCP.
func (t *TCPTransport) Send(ctx context.Context, target WorkerID, msg *Message) error {
	if t == nil {
		return fmt.Errorf("%w: nil transport", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if msg == nil {
		return fmt.Errorf("%w: nil message", errs.ErrInvalidArgument)
	}
	if err := msg.Validate(); err != nil {
		return err
	}
	if int64(len(msg.Payload)) > t.limits.MaxMessageSize {
		return &ResourceLimitError{Limit: "message_bytes", Actual: int64(len(msg.Payload)), Allowed: t.limits.MaxMessageSize}
	}

	t.mu.RLock()
	closed := t.closed
	t.mu.RUnlock()
	if closed {
		return fmt.Errorf("%w: transport closed", errs.ErrInvalidState)
	}

	conn, err := t.getOrDial(ctx, target)
	if err != nil {
		return err
	}

	wire, err := msg.MarshalBinary()
	if err != nil {
		return err
	}
	if len(wire) > MaxMessageSize+64 {
		return fmt.Errorf("%w: wire message too large", errs.ErrInvalidArgument)
	}

	if dl, ok := ctx.Deadline(); ok {
		_ = conn.SetWriteDeadline(dl)
	} else {
		_ = conn.SetWriteDeadline(time.Now().Add(DefaultRPCTimeout))
	}
	defer conn.SetWriteDeadline(time.Time{})

	var hdr [4]byte
	binary.LittleEndian.PutUint32(hdr[:], uint32(len(wire)))
	if _, err := conn.Write(hdr[:]); err != nil {
		t.dropConn(target, conn)
		return fmt.Errorf("write tcp header to %s: %w", target, err)
	}
	if _, err := conn.Write(wire); err != nil {
		t.dropConn(target, conn)
		return fmt.Errorf("write tcp payload to %s: %w", target, err)
	}
	return nil
}

// Recv menerima pesan berikutnya dari peer mana pun.
func (t *TCPTransport) Recv(ctx context.Context) (*Message, error) {
	if t == nil {
		return nil, fmt.Errorf("%w: nil transport", errs.ErrInvalidArgument)
	}
	select {
	case msg, ok := <-t.incoming:
		if !ok {
			return nil, fmt.Errorf("%w: transport closed", errs.ErrInvalidState)
		}
		return msg, nil
	case <-t.done:
		return nil, fmt.Errorf("%w: transport closed", errs.ErrInvalidState)
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// Close menutup transport dan semua koneksi.
func (t *TCPTransport) Close() error {
	if t == nil {
		return nil
	}
	t.mu.Lock()
	if t.closed {
		t.mu.Unlock()
		return nil
	}
	t.closed = true
	close(t.done)
	if t.ln != nil {
		_ = t.ln.Close()
	}
	for id, conn := range t.conns {
		_ = conn.Close()
		delete(t.conns, id)
	}
	t.mu.Unlock()

	t.wg.Wait()
	return nil
}

func (t *TCPTransport) acceptLoop() {
	defer t.wg.Done()
	for {
		conn, err := t.ln.Accept()
		if err != nil {
			select {
			case <-t.done:
				return
			default:
			}
			continue
		}
		t.wg.Add(1)
		go t.readLoop(conn)
	}
}

func (t *TCPTransport) readLoop(conn net.Conn) {
	defer t.wg.Done()
	defer conn.Close()
	for {
		select {
		case <-t.done:
			return
		default:
		}

		_ = conn.SetReadDeadline(time.Now().Add(5 * time.Second))
		var hdr [4]byte
		if _, err := io.ReadFull(conn, hdr[:]); err != nil {
			if ne, ok := err.(net.Error); ok && ne.Timeout() {
				select {
				case <-t.done:
					return
				default:
					continue
				}
			}
			return
		}

		n := binary.LittleEndian.Uint32(hdr[:])
		if n == 0 || int64(n) > MaxMessageSize+64 {
			return
		}
		buf := make([]byte, int(n))
		_ = conn.SetReadDeadline(time.Now().Add(DefaultRPCTimeout))
		if _, err := io.ReadFull(conn, buf); err != nil {
			return
		}

		var msg Message
		if err := msg.UnmarshalBinary(buf); err != nil {
			continue
		}
		if err := t.auth.AuthenticateMessage(context.Background(), &msg); err != nil {
			continue
		}

		select {
		case t.incoming <- &msg:
		case <-t.done:
			return
		}
	}
}

func (t *TCPTransport) getOrDial(ctx context.Context, target WorkerID) (net.Conn, error) {
	t.mu.RLock()
	if conn, ok := t.conns[target]; ok {
		t.mu.RUnlock()
		return conn, nil
	}
	addr, ok := t.peers[target]
	closed := t.closed
	t.mu.RUnlock()
	if closed {
		return nil, fmt.Errorf("%w: transport closed", errs.ErrInvalidState)
	}
	if !ok {
		return nil, fmt.Errorf("%w: unknown peer %s", errs.ErrInvalidArgument, target)
	}

	var (
		conn net.Conn
		err  error
	)
	if t.tlsConfig != nil {
		cfg := t.tlsConfig.Clone()
		if cfg.ServerName == "" && !cfg.InsecureSkipVerify {
			host, _, splitErr := net.SplitHostPort(addr)
			if splitErr == nil {
				cfg.ServerName = host
			}
		}
		d := tls.Dialer{NetDialer: &net.Dialer{Timeout: DefaultDialTimeout}, Config: cfg}
		conn, err = d.DialContext(ctx, "tcp", addr)
		if err != nil {
			return nil, fmt.Errorf("dial tls peer %s (%s): %w", target, addr, err)
		}
	} else {
		d := net.Dialer{Timeout: DefaultDialTimeout}
		conn, err = d.DialContext(ctx, "tcp", addr)
		if err != nil {
			return nil, fmt.Errorf("dial peer %s (%s): %w", target, addr, err)
		}
	}

	if _, err := t.auth.AuthenticatePeer(ctx, conn.RemoteAddr().String()); err != nil {
		conn.Close()
		return nil, fmt.Errorf("authenticate peer %s: %w", target, err)
	}

	t.mu.Lock()
	defer t.mu.Unlock()
	if t.closed {
		conn.Close()
		return nil, fmt.Errorf("%w: transport closed", errs.ErrInvalidState)
	}
	if existing, ok := t.conns[target]; ok {
		// Another goroutine dialed concurrently; keep existing.
		conn.Close()
		return existing, nil
	}
	t.conns[target] = conn
	return conn, nil
}

func (t *TCPTransport) dropConn(target WorkerID, conn net.Conn) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if current, ok := t.conns[target]; ok && current == conn {
		delete(t.conns, target)
		_ = conn.Close()
	}
}
