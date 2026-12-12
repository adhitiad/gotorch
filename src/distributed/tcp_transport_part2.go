package distributed

import (
	"context"
	"crypto/tls"
	"encoding/binary"
	"fmt"
	"io"
	"net"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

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
			// Backoff interruptible: error Accept persisten (mis.
			// EMFILE) sebelumnya berputar ketat membakar satu core.
			// Jeda kecil yang dapat diinterupsi done mempertahankan
			// responsivitas shutdown dan pemulihan cepat.
			select {
			case <-t.done:
				return
			case <-time.After(10 * time.Millisecond):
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
	authenticatedID, err := t.authenticateInbound(conn)
	if err != nil {
		return
	}
	t.readLoop(conn, authenticatedID)
}

// authenticateInbound menyelesaikan handshake TLS (termasuk verifikasi
// sertifikat klien) dan menjalankan Authenticator sebelum pesan apa pun dibaca.
// WorkerID hasil autentikasi dikembalikan untuk binding per-pesan di
// readLoop (bug-hunt D4).
func (t *TCPTransport) authenticateInbound(conn net.Conn) (WorkerID, error) {
	ctx, cancel := context.WithTimeout(context.Background(), t.limits.DialTimeout)
	defer cancel()
	if tlsConn, ok := conn.(*tls.Conn); ok {
		if err := tlsConn.HandshakeContext(ctx); err != nil {
			return "", fmt.Errorf("tls handshake from %s: %w", conn.RemoteAddr(), err)
		}
	}
	authenticatedID, err := t.auth.AuthenticatePeer(ctx, conn.RemoteAddr().String())
	if err != nil {
		return "", fmt.Errorf("authenticate inbound peer %s: %w", conn.RemoteAddr(), err)
	}
	return authenticatedID, nil
}

func (t *TCPTransport) readLoop(conn net.Conn, authenticatedID WorkerID) {
	for {
		select {
		case <-t.done:
			return
		default:
		}

		_ = conn.SetReadDeadline(time.Now().Add(5 * time.Second))
		var hdr [4]byte
		nRead, err := io.ReadFull(conn, hdr[:])
		if err != nil {
			// Timeout hanya aman diulang bila belum ada byte header yang
			// terkonsumsi; byte parsial yang dibuang akan merusak
			// sinkronisasi stream length-prefix secara permanen, jadi
			// koneksi ditutup (return) pada timeout parsial mana pun.
			if nRead == 0 {
				if ne, ok := err.(net.Error); ok && ne.Timeout() {
					select {
					case <-t.done:
						return
					default:
						continue
					}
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
		authCtx, cancelAuth := context.WithTimeout(context.Background(), t.limits.RPCTimeout)
		authErr := t.auth.AuthenticateMessage(authCtx, &msg)
		cancelAuth()
		if authErr != nil {
			continue
		}
		// Binding identitas koneksi (bug-hunt D4): pesan yang
		// mengklaim WorkerID selain identitas hasil autentikasi
		// koneksi ini di-drop. Dilewati bila authenticator tidak
		// mengidentifikasi peer (ID kosong) atau noop (lokal saja,
		// ditolak jalur aman tcp_transport.go).
		if authenticatedID != "" && !isNoopAuthenticator(t.auth) && msg.WorkerID != authenticatedID {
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
