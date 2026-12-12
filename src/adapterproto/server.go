package adapterproto

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/polyglot"
)

// Handler mengeksekusi satu operasi yang terdaftar. Handler adalah kode
// aplikasi yang diregistrasikan server; tidak ada handler yang dimuat
// dari jaringan. Handler wajib menghormati ctx (deadline dan cancel
// dari client) dan mengembalikan payload yang valid menurut Validate.
type Handler func(ctx context.Context, call *Call) ([]TensorPayload, error)

// Call adalah satu panggilan operasi yang terurai penuh di server.
type Call struct {
	RequestID string
	Operation string
	Inputs    []TensorPayload
	// WorkerIdentity adalah identitas terautentikasi connection ini
	// dari handshake. Identity tidak pernah berasal dari header panggilan.
	WorkerIdentity string
	// TenantID dan CorrelationID adalah propagasi konteks pemanggil
	// (observability). Keduanya klaim untuk atribusi/audit, bukan bukti
	// izin: keputusan otorisasi tetap milik aplikasi pemanggil handler.
	TenantID      string
	CorrelationID string
}

// ServerOptions mengonfigurasi Server. Advertisement wajib berisi
// persis operasi yang memiliki Handler: server tidak boleh mengiklankan
// operasi yang tidak dapat dieksekusinya, dan handler tanpa iklan tidak
// dapat dipanggil.
type ServerOptions struct {
	Advertisement polyglot.Advertisement
	Authenticator Authenticator
	Handlers      map[string]Handler
	Limits        Limits
	// ShutdownGrace membatasi waktu menunggu handler berhenti setelah
	// shutdown diminta. Nol berarti 5 detik.
	ShutdownGrace time.Duration
}

// Server adalah sisi worker protokol. Satu Server dapat melayani banyak
// connection secara bersamaan; cache idempotensi dibagi antar-connection
// selama umur server.
type Server struct {
	adv           polyglot.Advertisement
	authenticator Authenticator
	handlers      map[string]Handler
	limits        Limits
	shutdownGrace time.Duration
	sem           chan struct{}

	mu         sync.Mutex
	cache      map[string][]byte
	cacheOrder []string
	cacheBytes int64
	executing  map[string]struct{}
	connSem    chan struct{}
}

// NewServer memvalidasi opsi server. Advertisement yang tidak valid,
// handler yang hilang untuk operasi yang diiklankan, atau handler tanpa
// iklan ditolak di konstruksi.
func NewServer(opts ServerOptions) (*Server, error) {
	if err := opts.Advertisement.Validate(); err != nil {
		return nil, fmt.Errorf("advertisement: %w", err)
	}
	limits := opts.Limits.withDefaults()
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	grace := opts.ShutdownGrace
	if grace == 0 {
		grace = 5 * time.Second
	}
	if grace < 0 || grace > 30*time.Second {
		return nil, fmt.Errorf("%w: ShutdownGrace must be in [0,30s]", errs.ErrInvalidArgument)
	}
	if len(opts.Handlers) == 0 {
		return nil, fmt.Errorf("%w: server requires at least one operation handler", errs.ErrInvalidArgument)
	}
	for _, op := range opts.Advertisement.Operations {
		if opts.Handlers[op.Name] == nil {
			return nil, fmt.Errorf("%w: advertised operation %q has no handler", errs.ErrInvalidArgument, op.Name)
		}
	}
	if len(opts.Handlers) != len(opts.Advertisement.Operations) {
		return nil, fmt.Errorf("%w: handlers must match advertised operations exactly", errs.ErrInvalidArgument)
	}
	handlers := make(map[string]Handler, len(opts.Handlers))
	for name, handler := range opts.Handlers {
		if handler == nil {
			return nil, fmt.Errorf("%w: handler for %q is nil", errs.ErrInvalidArgument, name)
		}
		handlers[name] = handler
	}
	return &Server{
		adv:           opts.Advertisement.Clone(),
		authenticator: opts.Authenticator,
		handlers:      handlers,
		limits:        limits,
		shutdownGrace: grace,
		sem:           make(chan struct{}, limits.MaxConcurrentCalls),
		connSem:       make(chan struct{}, limits.MaxConnections),
		cache:         make(map[string][]byte),
		executing:     make(map[string]struct{}),
	}, nil
}

// Serve menerima connection sampai ctx batal atau listener ditutup.
// Setiap connection ditangani di goroutine sendiri; ServeConn
// mengembalikan error connection itu ke log pemanggil bila perlu lewat
// ServeConn langsung, sedangkan Serve menelan error per-connection
// setelah handler-nya dibatalkan.
func (s *Server) Serve(ctx context.Context, ln net.Listener) error {
	if ctx == nil || ln == nil {
		return fmt.Errorf("%w: nil context or listener", errs.ErrInvalidArgument)
	}
	done := make(chan struct{})
	defer close(done)
	go func() {
		select {
		case <-ctx.Done():
			_ = ln.Close()
		case <-done:
		}
	}()
	for {
		conn, err := ln.Accept()
		if err != nil {
			if ctx.Err() != nil || errors.Is(err, net.ErrClosed) {
				return nil
			}
			return fmt.Errorf("accept: %w", err)
		}
		select {
		case s.connSem <- struct{}{}:
		default:
			_ = conn.Close()
			continue
		}
		go func(c net.Conn) {
			defer func() { <-s.connSem }()
			_ = s.ServeConn(ctx, c)
		}(conn)
	}
}

type connState struct {
	writer   *frameWriter
	identity string
	mu       sync.Mutex
	inFlight map[string]context.CancelFunc
	wg       sync.WaitGroup
}

// ServeConn melayani satu connection sampai shutdown, EOF, pelanggaran
// protokol, atau ctx induk batal. Handler yang sedang berjalan selalu
// dibatalkan (dengan konteks grace) pada semua jalur keluar.
func (s *Server) ServeConn(ctx context.Context, conn net.Conn) error {
	if ctx == nil || conn == nil {
		return fmt.Errorf("%w: nil context or connection", errs.ErrInvalidArgument)
	}
	defer conn.Close()
	stopWatch := make(chan struct{})
	defer close(stopWatch)
	go func() {
		select {
		case <-ctx.Done():
			_ = conn.Close()
		case <-stopWatch:
		}
	}()
	state := &connState{writer: &frameWriter{w: conn, limits: s.limits}, inFlight: make(map[string]context.CancelFunc)}
	identity, err := s.handshake(ctx, conn, state.writer)
	if err != nil {
		return err
	}
	state.identity = identity
	assemblies := make(map[string]*messageAssembler)
	for {
		header, payload, err := readFrame(conn, s.limits)
		if err != nil {
			state.cancelAll()
			s.waitGrace(&state.wg)
			if errors.Is(err, io.EOF) {
				return nil
			}
			return err
		}
		switch header.Kind {
		case KindCall:
			if err := s.beginCall(ctx, state, assemblies, header, payload); err != nil {
				return err
			}
		case KindChunk:
			assembler, ok := assemblies[header.RequestID]
			if !ok {
				_ = state.sendError(header.RequestID, CodeInvalidRequest, "chunk for unknown request")
				return newError(CodeInvalidRequest, "chunk for unknown request")
			}
			done, err := assembler.add(header, payload, s.limits)
			if err != nil {
				return s.failConn(state, header.RequestID, err)
			}
			if done {
				delete(assemblies, header.RequestID)
				s.dispatch(ctx, state, assembler.header, assembler.payload())
			}
		case KindCancel:
			state.cancelOne(header.RequestID)
		case KindShutdown:
			state.cancelAll()
			s.waitGrace(&state.wg)
			_ = state.writer.writeFrame(Header{Kind: KindBye, ProtocolVersion: ProtocolVersion}, nil)
			return nil
		default:
			return s.failConn(state, header.RequestID, newError(CodeInvalidRequest, fmt.Sprintf("unexpected %s frame from client", header.Kind)))
		}
	}
}

func (s *Server) handshake(ctx context.Context, conn net.Conn, writer *frameWriter) (string, error) {
	if err := conn.SetReadDeadline(time.Now().Add(s.limits.HandshakeTimeout)); err != nil {
		return "", err
	}
	header, _, err := readFrame(conn, s.limits)
	if err != nil {
		return "", err
	}
	_ = conn.SetReadDeadline(time.Time{})
	if header.Kind != KindHello {
		_ = writer.writeFrame(errorHeader(CodeInvalidRequest, "first frame must be hello"), nil)
		return "", newError(CodeInvalidRequest, "first frame must be hello")
	}
	if header.ProtocolVersion != ProtocolVersion {
		_ = writer.writeFrame(errorHeader(CodeProtocolMismatch, "unsupported protocol version"), nil)
		return "", newError(CodeProtocolMismatch, "unsupported protocol version")
	}
	if s.authenticator == nil {
		_ = writer.writeFrame(errorHeader(CodeUnauthorized, "worker authentication unavailable"), nil)
		return "", newError(CodeUnauthorized, "worker authentication unavailable")
	}
	identity, err := authenticateSafely(ctx, s.authenticator, header.Credential)
	if err != nil || !validRequestID(identity) {
		_ = writer.writeFrame(errorHeader(CodeUnauthorized, "invalid credential"), nil)
		return "", newError(CodeUnauthorized, "invalid credential")
	}
	ack := Header{
		Kind:            KindHelloAck,
		ProtocolVersion: ProtocolVersion,
		Identity:        identity,
		Advertisement:   advertisementToWire(s.adv),
	}
	if err := writer.writeFrame(ack, nil); err != nil {
		return "", err
	}
	return identity, nil
}

// authenticateSafely memanggil authenticator aplikasi dengan recover:
// panic pada callback autentikasi diperlakukan sebagai penolakan
// kredensial, bukan kegagalan proses.
func authenticateSafely(ctx context.Context, auth Authenticator, credential string) (identity string, err error) {
	defer func() {
		if recovered := recover(); recovered != nil {
			identity = ""
			err = newError(CodeUnauthorized, "invalid credential")
		}
	}()
	return auth(ctx, credential)
}

func errorHeader(code, message string) Header {
	return Header{Kind: KindError, ProtocolVersion: ProtocolVersion, ErrorCode: code, ErrorMessage: truncateMessage(message)}
}

func truncateMessage(message string) string {
	if len(message) > 256 {
		return message[:256]
	}
	return message
}

func (st *connState) sendError(requestID, code, message string) error {
	header := errorHeader(code, message)
	header.RequestID = requestID
	return st.writer.writeFrame(header, nil)
}

func (s *Server) failConn(state *connState, requestID string, err error) error {
	protoErr, ok := err.(*Error)
	if !ok {
		protoErr = newError(CodeInvalidRequest, "protocol violation")
	}
	_ = state.sendError(requestID, protoErr.Code, protoErr.Message)
	state.cancelAll()
	s.waitGrace(&state.wg)
	return protoErr
}

func (s *Server) beginCall(ctx context.Context, state *connState, assemblies map[string]*messageAssembler, header Header, payload []byte) error {
	if !validRequestID(header.RequestID) {
		return s.failConn(state, "", newError(CodeInvalidRequest, "invalid request id"))
	}
	if _, exists := assemblies[header.RequestID]; exists {
		return s.failConn(state, header.RequestID, newError(CodeDuplicateRequest, "request already assembling"))
	}
	if header.ChunkCount <= 1 {
		if err := verifyPayloadDigest(header, payload); err != nil {
			return s.failConn(state, header.RequestID, err)
		}
		s.dispatch(ctx, state, header, payload)
		return nil
	}
	// Batasi assembly chunked yang tertunda per koneksi: semaphore
	// dispatch hanya ditekan setelah assembly selesai, jadi tanpa
	// batas ini peer terautentikasi dapat menumpuk assembly yang tidak
	// pernah selesai (masing-masing menahan chunk pertama) tanpa batas.
	if len(assemblies) >= s.limits.MaxConcurrentCalls {
		return s.failConn(state, header.RequestID, newError(CodeResourceExhausted, "too many in-flight chunked assemblies"))
	}
	assemblies[header.RequestID] = &messageAssembler{header: header, buf: append([]byte(nil), payload...), nextSeq: 1}
	return nil
}

func verifyPayloadDigest(header Header, payload []byte) error {
	if int64(len(payload)) != header.PayloadLen {
		return newError(CodeInvalidRequest, "payload length mismatch")
	}
	sum := sha256.Sum256(payload)
	if header.PayloadSHA256 != "" && hex.EncodeToString(sum[:]) != header.PayloadSHA256 {
		return newError(CodeInvalidRequest, "payload digest mismatch")
	}
	return nil
}

func (st *connState) cancelOne(requestID string) {
	st.mu.Lock()
	cancel, ok := st.inFlight[requestID]
	st.mu.Unlock()
	if ok {
		cancel()
	}
}

func (st *connState) cancelAll() {
	st.mu.Lock()
	cancels := make([]context.CancelFunc, 0, len(st.inFlight))
	for _, cancel := range st.inFlight {
		cancels = append(cancels, cancel)
	}
	st.inFlight = make(map[string]context.CancelFunc)
	st.mu.Unlock()
	for _, cancel := range cancels {
		cancel()
	}
}

func (s *Server) waitGrace(wg *sync.WaitGroup) {
	done := make(chan struct{})
	go func() {
		wg.Wait()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(s.shutdownGrace):
	}
}
