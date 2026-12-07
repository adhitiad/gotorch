package distributed

import (
	"context"
	"crypto/tls"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"net"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

const defaultMaxInboundConnections = 256

// transientSendError menandai kegagalan dial/tulis yang aman diulang:
// tidak ada frame lengkap yang terkirim sebelum error terjadi.
type transientSendError struct{ err error }

func (e *transientSendError) Error() string { return e.err.Error() }
func (e *transientSendError) Unwrap() error { return e.err }

// TCPTransport adalah transport jaringan berbasis TCP untuk komunikasi antar worker.
// Setiap worker mendengarkan pada satu alamat dan terhubung ke peer berdasarkan
// buku alamat peer. Pesan dikirim dengan framing length-prefix (uint32 little-endian).
type TCPTransport struct {
	self      WorkerID
	ln        net.Listener
	auth      Authenticator
	limits    ResourceLimits
	tlsConfig *tls.Config
	retry     RetryPolicy

	mu           sync.RWMutex
	peers        map[WorkerID]string   // workerID -> address
	conns        map[WorkerID]net.Conn // workerID -> outbound connection
	inboundConns map[net.Conn]struct{}
	closed       bool

	incoming  chan *Message
	connSlots chan struct{}
	done      chan struct{}
	wg        sync.WaitGroup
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
	// Retry membatasi pengulangan pengiriman saat dial/tulis gagal.
	// Nilai nol memakai DefaultRetryPolicy; MaxAttempts=1 menonaktifkan retry.
	Retry RetryPolicy
	// MaxInboundConnections membatasi koneksi masuk yang dilayani bersamaan.
	// Nilai nol memakai default 256; koneksi di atas batas langsung ditutup.
	MaxInboundConnections int
	// AllowInsecure mengizinkan transport plaintext atau TLS tanpa verifikasi
	// identitas peer. Hanya untuk pengujian lokal; endpoint jaringan wajib TLS+mTLS.
	AllowInsecure bool
}

// NewTCPTransport membuat TCP transport baru yang mendengarkan pada alamat yang ditentukan.
func NewTCPTransport(cfg TCPTransportConfig) (*TCPTransport, error) {
	if cfg.Self == "" {
		return nil, fmt.Errorf("%w: self worker ID must not be empty", errs.ErrInvalidArgument)
	}
	if cfg.Listen == "" {
		return nil, fmt.Errorf("%w: listen address must not be empty", errs.ErrInvalidArgument)
	}
	if err := validateTransportSecurity(cfg); err != nil {
		return nil, err
	}
	if cfg.Auth == nil {
		// Hanya tercapai pada jalur lokal opt-in (AllowInsecure): jalur aman
		// sudah ditolak validateTransportSecurity bila Auth kosong/noop.
		cfg.Auth = NoopAuthenticator{}
	}
	if err := cfg.Limits.Validate(); err != nil {
		cfg.Limits = DefaultResourceLimits()
	}
	if cfg.QueueSize <= 0 {
		cfg.QueueSize = 128
	}
	retry, err := normalizeTransportRetry(cfg.Retry)
	if err != nil {
		return nil, err
	}
	maxInbound := cfg.MaxInboundConnections
	if maxInbound == 0 {
		maxInbound = defaultMaxInboundConnections
	}
	if maxInbound < 0 {
		return nil, fmt.Errorf("%w: max inbound connections must not be negative", errs.ErrInvalidArgument)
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
		self:         cfg.Self,
		ln:           ln,
		auth:         cfg.Auth,
		limits:       cfg.Limits,
		tlsConfig:    tlsCfg,
		retry:        retry,
		peers:        make(map[WorkerID]string, len(cfg.Peers)),
		conns:        make(map[WorkerID]net.Conn),
		inboundConns: make(map[net.Conn]struct{}, maxInbound),
		incoming:     make(chan *Message, cfg.QueueSize),
		connSlots:    make(chan struct{}, maxInbound),
		done:         make(chan struct{}),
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

// Send mengirim pesan ke worker target melalui TCP. Pengiriman diulang untuk
// kegagalan dial/tulis yang bersifat sementara, dibatasi RetryPolicy dan context.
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

	wire, err := msg.MarshalBinary()
	if err != nil {
		return err
	}
	if len(wire) > MaxMessageSize+64 {
		return fmt.Errorf("%w: wire message too large", errs.ErrInvalidArgument)
	}

	attempts := t.retry.MaxAttempts
	if attempts < 1 {
		attempts = 1
	}
	var lastErr error
	for attempt := 1; attempt <= attempts; attempt++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		lastErr = t.sendFrame(ctx, target, wire)
		if lastErr == nil {
			return nil
		}
		var transient *transientSendError
		if !errors.As(lastErr, &transient) || attempt == attempts {
			break
		}
		if err := t.waitRetry(ctx, t.retry.ComputeBackoff(attempt)); err != nil {
			return err
		}
	}
	return lastErr
}

// sendFrame menulis satu frame utuh (header+payload) dalam satu Write agar
// pengiriman konkuren ke peer yang sama tidak saling menyisip.
func (t *TCPTransport) sendFrame(ctx context.Context, target WorkerID, wire []byte) error {
	conn, err := t.getOrDial(ctx, target)
	if err != nil {
		return err
	}

	deadline := time.Now().Add(t.limits.RPCTimeout)
	if dl, ok := ctx.Deadline(); ok && dl.Before(deadline) {
		deadline = dl
	}
	_ = conn.SetWriteDeadline(deadline)

	frame := make([]byte, 4+len(wire))
	binary.LittleEndian.PutUint32(frame[:4], uint32(len(wire)))
	copy(frame[4:], wire)
	if _, err := conn.Write(frame); err != nil {
		t.dropConn(target, conn)
		return &transientSendError{err: fmt.Errorf("write tcp frame to %s: %w", target, err)}
	}
	return nil
}

func (t *TCPTransport) waitRetry(ctx context.Context, backoff time.Duration) error {
	if backoff <= 0 {
		return ctx.Err()
	}
	timer := time.NewTimer(backoff)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.done:
		return fmt.Errorf("%w: transport closed", errs.ErrInvalidState)
	case <-timer.C:
		return nil
	}
}

// validateTransportSecurity menolak endpoint jaringan yang tidak punya
// kontrol akses. Plaintext atau TLS satu arah hanya boleh lewat opt-in eksplisit.
func validateTransportSecurity(cfg TCPTransportConfig) error {
	if cfg.AllowInsecure {
		return nil
	}
	if !cfg.TLS.IsTLSEnabled() {
		return fmt.Errorf("%w: plaintext transport requires AllowInsecure", errs.ErrInvalidArgument)
	}
	if cfg.TLS.Policy != TLSPolicyRequired {
		return fmt.Errorf("%w: secure transport requires TLSPolicyRequired", errs.ErrInvalidArgument)
	}
	if cfg.TLS.InsecureSkipVerify {
		return fmt.Errorf("%w: InsecureSkipVerify is not allowed for a secure transport", errs.ErrInvalidArgument)
	}
	if cfg.TLS.ClientAuth != tls.RequireAndVerifyClientCert {
		return fmt.Errorf("%w: secure transport requires tls.RequireAndVerifyClientCert", errs.ErrInvalidArgument)
	}
	if cfg.TLS.MinVersion != 0 && cfg.TLS.MinVersion < tls.VersionTLS12 {
		return fmt.Errorf("%w: secure transport requires TLS 1.2 or newer", errs.ErrInvalidArgument)
	}
	if cfg.TLS.CertFile == "" || cfg.TLS.KeyFile == "" {
		return fmt.Errorf("%w: secure transport requires a certificate and key", errs.ErrInvalidArgument)
	}
	if cfg.TLS.CAFile == "" {
		return fmt.Errorf("%w: secure transport requires a CA file for peer verification", errs.ErrInvalidArgument)
	}
	if isNoopAuthenticator(cfg.Auth) {
		return fmt.Errorf("%w: secure transport requires an explicit Authenticator; NoopAuthenticator accepts all peers and is for local testing only", errs.ErrInvalidArgument)
	}
	return nil
}

// isNoopAuthenticator melaporkan apakah authenticator kosong atau accept-all.
func isNoopAuthenticator(auth Authenticator) bool {
	switch auth.(type) {
	case nil, NoopAuthenticator, *NoopAuthenticator:
		return true
	default:
		return false
	}
}

func normalizeTransportRetry(policy RetryPolicy) (RetryPolicy, error) {
	if policy == (RetryPolicy{}) {
		return DefaultRetryPolicy(), nil
	}
	defaults := DefaultRetryPolicy()
	if policy.MaxAttempts <= 0 {
		policy.MaxAttempts = defaults.MaxAttempts
	}
	if policy.InitialBackoff <= 0 {
		policy.InitialBackoff = defaults.InitialBackoff
	}
	if policy.MaxBackoff <= 0 {
		policy.MaxBackoff = defaults.MaxBackoff
	}
	if policy.Multiplier <= 0 {
		policy.Multiplier = defaults.Multiplier
	}
	if policy.MaxBackoff < policy.InitialBackoff {
		policy.MaxBackoff = policy.InitialBackoff
	}
	if policy.Jitter < 0 || policy.Jitter > 1 {
		return RetryPolicy{}, fmt.Errorf("%w: retry jitter must be within [0,1]", errs.ErrInvalidArgument)
	}
	return policy, nil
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
	for conn := range t.inboundConns {
		_ = conn.Close()
		delete(t.inboundConns, conn)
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
		select {
		case t.connSlots <- struct{}{}:
		default:
			// Batas koneksi masuk tercapai; tolak tanpa memblokir accept loop.
			_ = conn.Close()
			continue
		}
		t.mu.Lock()
		if t.closed {
			t.mu.Unlock()
			<-t.connSlots
			_ = conn.Close()
			return
		}
		t.inboundConns[conn] = struct{}{}
		t.mu.Unlock()
		t.wg.Add(1)
		go t.handleInbound(conn)
	}
}

func (t *TCPTransport) handleInbound(conn net.Conn) {
	defer t.wg.Done()
	defer func() { <-t.connSlots }()
	defer func() {
		t.mu.Lock()
		delete(t.inboundConns, conn)
		t.mu.Unlock()
	}()
	defer conn.Close()
	if err := t.authenticateInbound(conn); err != nil {
		return
	}
	t.readLoop(conn)
}

// authenticateInbound menyelesaikan handshake TLS (termasuk verifikasi
// sertifikat klien) dan menjalankan Authenticator sebelum pesan apa pun dibaca.
func (t *TCPTransport) authenticateInbound(conn net.Conn) error {
	ctx, cancel := context.WithTimeout(context.Background(), t.limits.DialTimeout)
	defer cancel()
	if tlsConn, ok := conn.(*tls.Conn); ok {
		if err := tlsConn.HandshakeContext(ctx); err != nil {
			return fmt.Errorf("tls handshake from %s: %w", conn.RemoteAddr(), err)
		}
	}
	if _, err := t.auth.AuthenticatePeer(ctx, conn.RemoteAddr().String()); err != nil {
		return fmt.Errorf("authenticate inbound peer %s: %w", conn.RemoteAddr(), err)
	}
	return nil
}

func (t *TCPTransport) readLoop(conn net.Conn) {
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
		_ = conn.SetReadDeadline(time.Now().Add(t.limits.RPCTimeout))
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
	dialer := net.Dialer{Timeout: t.limits.DialTimeout}
	if t.tlsConfig != nil {
		cfg := t.tlsConfig.Clone()
		if cfg.ServerName == "" && !cfg.InsecureSkipVerify {
			host, _, splitErr := net.SplitHostPort(addr)
			if splitErr == nil {
				cfg.ServerName = host
			}
		}
		d := tls.Dialer{NetDialer: &dialer, Config: cfg}
		conn, err = d.DialContext(ctx, "tcp", addr)
		if err != nil {
			return nil, &transientSendError{err: fmt.Errorf("dial tls peer %s (%s): %w", target, addr, err)}
		}
	} else {
		conn, err = dialer.DialContext(ctx, "tcp", addr)
		if err != nil {
			return nil, &transientSendError{err: fmt.Errorf("dial peer %s (%s): %w", target, addr, err)}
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
