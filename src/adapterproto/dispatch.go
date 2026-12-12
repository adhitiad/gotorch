package adapterproto

import (
	"context"
	"errors"
	"time"
)

// dispatch menjalankan satu panggilan utuh: decode input, cek cache
// idempotensi, batas konkurensi, lalu handler di goroutine sendiri
// dengan konteks berdeadline. Kegagalan tahap awal dijawab sebagai
// frame error untuk RequestID itu tanpa membunuh connection.
func (s *Server) dispatch(ctx context.Context, state *connState, header Header, payload []byte) {
	requestID := header.RequestID
	fail := func(code, message string) {
		_ = state.sendError(requestID, code, message)
	}
	if !validRequestID(header.Operation) {
		fail(CodeInvalidRequest, "invalid operation name")
		return
	}
	if (header.TenantID != "" && !validPropagationID(header.TenantID)) ||
		(header.CorrelationID != "" && !validPropagationID(header.CorrelationID)) {
		fail(CodeInvalidRequest, "invalid tenant or correlation id")
		return
	}
	if header.TimeoutMillis < 0 || time.Duration(header.TimeoutMillis)*time.Millisecond > s.limits.MaxCallDuration {
		fail(CodeInvalidRequest, "call timeout exceeds server limit")
		return
	}
	handler, ok := s.handlers[header.Operation]
	if !ok {
		fail(CodeUnsupportedOperation, "operation not advertised by this worker")
		return
	}
	inputs, err := decodeTensors(payload, s.limits)
	if err != nil {
		if protoErr, isProto := err.(*Error); isProto {
			fail(protoErr.Code, protoErr.Message)
		} else {
			fail(CodeInvalidRequest, "invalid tensor payload")
		}
		return
	}
	// Kunci cache terikat identitas terautentikasi dan tenant
	// propagasi: hasil satu principal tidak pernah dapat disajikan
	// sebagai cache hit untuk principal/tenant lain yang memakai
	// requestID yang sama.
	cacheKey := state.identity + "\x00" + header.TenantID + "\x00" + header.Operation + "\x00" + requestID
	if cached, hit := s.cacheLookup(cacheKey); hit {
		_ = state.writer.sendMessage(resultHeader(header), cached)
		return
	}
	// Klaim eksekusi global per cacheKey: peta inFlight per-connection
	// tidak cukup — panggilan yang sama pada koneksi lain (atau retry
	// setelah putus) harus menunggu/menolak, bukan mengeksekusi handler
	// dua kali. Klaim dilepas goroutine handler setelah cacheStore.
	s.mu.Lock()
	if s.executing == nil {
		s.executing = make(map[string]struct{})
	}
	if _, dup := s.executing[cacheKey]; dup {
		s.mu.Unlock()
		fail(CodeDuplicateRequest, "request already in flight")
		return
	}
	s.executing[cacheKey] = struct{}{}
	s.mu.Unlock()
	releaseClaim := func() {
		s.mu.Lock()
		delete(s.executing, cacheKey)
		s.mu.Unlock()
	}
	state.mu.Lock()
	if _, inFlight := state.inFlight[requestID]; inFlight {
		state.mu.Unlock()
		releaseClaim()
		fail(CodeDuplicateRequest, "request already in flight")
		return
	}
	state.mu.Unlock()

	select {
	case s.sem <- struct{}{}:
	default:
		releaseClaim()
		fail(CodeResourceExhausted, "worker concurrency limit reached")
		return
	}

	callCtx := ctx
	var cancel context.CancelFunc
	if header.TimeoutMillis > 0 {
		callCtx, cancel = context.WithTimeout(ctx, time.Duration(header.TimeoutMillis)*time.Millisecond)
	} else {
		callCtx, cancel = context.WithCancel(ctx)
	}
	state.mu.Lock()
	state.inFlight[requestID] = cancel
	state.mu.Unlock()
	state.wg.Add(1)
	go func() {
		defer state.wg.Done()
		defer func() {
			<-s.sem
			state.mu.Lock()
			delete(state.inFlight, requestID)
			state.mu.Unlock()
			releaseClaim()
			cancel()
		}()
		// Handler adalah kode aplikasi: panic di dalamnya tidak boleh
		// mematikan proses server. Panic diubah menjadi error frame
		// handler-error generik, sama seperti error handler biasa.
		defer func() {
			if recovered := recover(); recovered != nil {
				_ = state.sendError(requestID, CodeHandlerError, "operation failed")
			}
		}()
		outputs, herr := handler(callCtx, &Call{
			RequestID: requestID, Operation: header.Operation, Inputs: inputs,
			WorkerIdentity: state.identity, TenantID: header.TenantID, CorrelationID: header.CorrelationID,
		})
		if herr != nil {
			code, message := mapHandlerError(callCtx, herr)
			_ = state.sendError(requestID, code, message)
			return
		}
		encoded, encErr := encodeTensors(outputs)
		if encErr != nil {
			_ = state.sendError(requestID, CodeHandlerError, "handler returned invalid tensor payload")
			return
		}
		if int64(len(encoded)) > s.limits.MaxPayloadBytes {
			_ = state.sendError(requestID, CodePayloadTooLarge, "handler result exceeds limit")
			return
		}
		s.cacheStore(cacheKey, encoded)
		_ = state.writer.sendMessage(resultHeader(header), encoded)
	}()
}

func resultHeader(call Header) Header {
	return Header{
		Kind:            KindResult,
		ProtocolVersion: ProtocolVersion,
		RequestID:       call.RequestID,
		Operation:       call.Operation,
		TenantID:        call.TenantID,
		CorrelationID:   call.CorrelationID,
	}
}

func mapHandlerError(ctx context.Context, err error) (code, message string) {
	if errors.Is(err, context.DeadlineExceeded) {
		return CodeTimeout, "operation deadline exceeded"
	}
	if errors.Is(err, context.Canceled) {
		return CodeCancelled, "operation cancelled"
	}
	if protoErr, ok := err.(*Error); ok {
		return protoErr.Code, truncateMessage(protoErr.Message)
	}
	if ctx.Err() == context.DeadlineExceeded {
		return CodeTimeout, "operation deadline exceeded"
	}
	if ctx.Err() == context.Canceled {
		return CodeCancelled, "operation cancelled"
	}
	// Pesan error handler tidak diteruskan: teks handler dapat
	// membocorkan payload atau detail internal.
	return CodeHandlerError, "operation failed"
}

func (s *Server) cacheLookup(key string) ([]byte, bool) {
	if s.limits.MaxCachedResults == 0 || s.limits.MaxCachedBytes == 0 {
		return nil, false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	data, ok := s.cache[key]
	if !ok {
		return nil, false
	}
	return append([]byte(nil), data...), true
}

func (s *Server) cacheStore(key string, data []byte) {
	if s.limits.MaxCachedResults == 0 || s.limits.MaxCachedBytes == 0 {
		return
	}
	if int64(len(data)) > s.limits.MaxCachedBytes {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if old, exists := s.cache[key]; exists {
		s.cacheBytes += int64(len(data)) - int64(len(old))
	} else {
		s.cacheOrder = append(s.cacheOrder, key)
		s.cacheBytes += int64(len(data))
	}
	s.cache[key] = append([]byte(nil), data...)
	for len(s.cacheOrder) > s.limits.MaxCachedResults || s.cacheBytes > s.limits.MaxCachedBytes {
		oldest := s.cacheOrder[0]
		s.cacheOrder = s.cacheOrder[1:]
		s.cacheBytes -= int64(len(s.cache[oldest]))
		delete(s.cache, oldest)
	}
}
