package adapterproto

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// Call menjalankan satu operasi pada worker yang terhubung.
//
// requestID adalah kunci idempotensi: kosong berarti client membuat
// "req-<n>" monoton per proses. Memanggil lagi dengan requestID yang
// sama setelah panggilan pertama selesai mengembalikan hasil cache
// server tanpa mengeksekusi handler lagi. RequestID yang sama untuk
// operasi berbeda adalah kesalahan pemanggil; server mengunci cache
// per (operasi, requestID).
//
// TimeoutMillis untuk server dihitung dari deadline ctx bila ada, lalu
// dari ClientOptions.RequestTimeout; tanpa keduanya panggilan tidak
// memiliki deadline client-imposed selain MaxCallDuration server.
func (c *Client) Call(ctx context.Context, requestID, operation string, inputs []TensorPayload) ([]TensorPayload, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if !validRequestID(operation) {
		return nil, newError(CodeInvalidRequest, "invalid operation name")
	}
	if requestID == "" {
		requestID = fmt.Sprintf("req-%d", c.counter.Add(1))
	} else if !validRequestID(requestID) {
		return nil, newError(CodeInvalidRequest, "invalid request id")
	}
	tenantID, correlationID := tenantAndCorrelation(ctx)
	if (tenantID != "" && !validPropagationID(tenantID)) || (correlationID != "" && !validPropagationID(correlationID)) {
		return nil, newError(CodeInvalidRequest, "invalid tenant or correlation id in context")
	}
	encoded, err := encodeTensors(inputs)
	if err != nil {
		return nil, err
	}
	if int64(len(encoded)) > c.limits.MaxPayloadBytes {
		return nil, newError(CodePayloadTooLarge, "call payload exceeds limit")
	}

	var lastErr error
	for attempt := 1; attempt <= c.opts.Retry.attempts(); attempt++ {
		if attempt > 1 && c.opts.Retry.Backoff > 0 {
			backoff := c.opts.Retry.Backoff << min(attempt-2, 3)
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-time.After(backoff):
			}
		}
		outputs, err := c.callOnce(ctx, requestID, operation, encoded, tenantID, correlationID)
		if err == nil {
			return outputs, nil
		}
		lastErr = err
		if ctx.Err() != nil || !isRetryable(err) {
			return nil, err
		}
	}
	return nil, lastErr
}

func isRetryable(err error) bool {
	if errors.Is(err, ErrTransport) {
		return true
	}
	var protoErr *Error
	return errors.As(err, &protoErr) && protoErr.Code == CodeInternal && errors.Is(err, ErrTransport)
}

func (c *Client) callOnce(ctx context.Context, requestID, operation string, encoded []byte, tenantID, correlationID string) ([]TensorPayload, error) {
	if err := c.Connect(ctx); err != nil {
		return nil, err
	}
	c.mu.Lock()
	if c.closed {
		c.mu.Unlock()
		return nil, fmt.Errorf("%w: client closed", ErrTransport)
	}
	adv := c.adv
	writer := c.writer
	c.mu.Unlock()
	known := false
	for _, op := range adv.Operations {
		if op.Name == operation {
			known = true
			break
		}
	}
	if !known {
		return nil, newError(CodeUnsupportedOperation, "operation not in negotiated advertisement")
	}

	timeout := c.callTimeout(ctx)
	outcomeCh := make(chan callOutcome, 1)
	c.mu.Lock()
	if _, exists := c.pending[requestID]; exists {
		c.mu.Unlock()
		return nil, newError(CodeDuplicateRequest, "request id already pending on this client")
	}
	if len(c.pending) >= c.limits.MaxPendingCalls {
		c.mu.Unlock()
		return nil, newError(CodeResourceExhausted, "client pending call limit reached")
	}
	c.pending[requestID] = outcomeCh
	c.mu.Unlock()

	header := Header{
		Kind:            KindCall,
		ProtocolVersion: ProtocolVersion,
		RequestID:       requestID,
		Operation:       operation,
		TenantID:        tenantID,
		CorrelationID:   correlationID,
		TimeoutMillis:   timeout.Milliseconds(),
	}
	if err := writer.sendMessage(header, encoded); err != nil {
		c.removePending(requestID)
		return nil, fmt.Errorf("%w: %w", ErrTransport, err)
	}

	select {
	case <-ctx.Done():
		c.removePending(requestID)
		_ = writer.writeFrame(Header{Kind: KindCancel, ProtocolVersion: ProtocolVersion, RequestID: requestID}, nil)
		if errors.Is(ctx.Err(), context.DeadlineExceeded) {
			return nil, &Error{Code: CodeTimeout, Message: "call deadline exceeded", sentinel: context.DeadlineExceeded}
		}
		return nil, &Error{Code: CodeCancelled, Message: "call cancelled", sentinel: context.Canceled}
	case outcome := <-outcomeCh:
		if outcome.err != nil {
			return nil, outcome.err
		}
		return decodeTensors(outcome.payload, c.limits)
	}
}

func (c *Client) callTimeout(ctx context.Context) time.Duration {
	if deadline, ok := ctx.Deadline(); ok {
		if until := time.Until(deadline); until > 0 {
			return until
		}
		return 0
	}
	return c.opts.RequestTimeout
}

func (c *Client) removePending(requestID string) {
	c.mu.Lock()
	delete(c.pending, requestID)
	delete(c.assembler, requestID)
	c.mu.Unlock()
}

// Close mengirim shutdown, menunggu bye sebentar, lalu menutup
// connection. Close idempoten dan membatalkan panggilan yang tertunda
// dengan error transport.
func (c *Client) Close(ctx context.Context) error {
	c.connectMu.Lock()
	defer c.connectMu.Unlock()
	if ctx == nil {
		ctx = context.Background()
	}
	c.mu.Lock()
	if c.closed {
		c.mu.Unlock()
		return nil
	}
	c.closed = true
	conn := c.conn
	writer := c.writer
	readerDone := c.readerDone
	c.mu.Unlock()
	if conn == nil {
		return nil
	}
	if writer != nil {
		_ = writer.writeFrame(Header{Kind: KindShutdown, ProtocolVersion: ProtocolVersion}, nil)
	}
	if readerDone != nil {
		select {
		case <-readerDone:
		case <-ctx.Done():
		case <-time.After(2 * time.Second):
		}
	}
	_ = conn.Close()
	if readerDone != nil {
		<-readerDone
	}
	return nil
}
