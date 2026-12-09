package observability

import (
	"fmt"
	"net/http"

	"github.com/adhitiad/gotorch/src/errs"
)

// Header propagasi lintas proses untuk T21.0. Hanya tiga header yang
// diteruskan: correlation ID ujung-ke-ujung, request ID (kontrak gateway
// yang sudah ada), dan traceparent W3C. Identitas tenant/worker/model/
// workflow tidak pernah diterima dari header klien: field correlation
// tersebut diisi oleh komponen pemilik dari konteks terautentikasi atau
// hasil routing terpercaya, lalu dibawa di dalam proses lewat context.
// Header tracestate tidak diteruskan oleh T21.0.
const (
	HeaderCorrelationID = "X-Correlation-Id"
	HeaderRequestID     = "X-Request-Id"
	HeaderTraceparent   = "Traceparent"
)

// InjectPropagationHeaders menulis header propagasi yang terisi dari
// korelasi dan trace context tervalidasi ke h. Field kosong tidak ditulis.
// Validasi dilakukan sebelum penulisan apa pun, sehingga header tujuan
// tidak berubah bila input ditolak.
func InjectPropagationHeaders(h http.Header, c Correlation, tc TraceContext) error {
	if h == nil {
		return fmt.Errorf("%w: nil propagation header", errs.ErrInvalidArgument)
	}
	if err := c.Validate(); err != nil {
		return err
	}
	if err := tc.Validate(); err != nil {
		return err
	}
	// Hapus header lama untuk field kosong agar header yang dipakai
	// ulang tidak membawa propagasi basi dari request sebelumnya.
	if c.CorrelationID != "" {
		h.Set(HeaderCorrelationID, c.CorrelationID)
	} else {
		h.Del(HeaderCorrelationID)
	}
	if c.RequestID != "" {
		h.Set(HeaderRequestID, c.RequestID)
	} else {
		h.Del(HeaderRequestID)
	}
	if s := tc.String(); s != "" {
		h.Set(HeaderTraceparent, s)
	} else {
		h.Del(HeaderTraceparent)
	}
	return nil
}

// ExtractPropagationHeaders membaca header propagasi dari h. Header yang
// tidak ada menghasilkan field kosong yang valid; header yang ada tetapi
// tidak valid ditolak sebagai error (fail-closed) agar nilai rusak tidak
// diam-diam dipakai sebagai korelasi. Header lain pada h diabaikan.
func ExtractPropagationHeaders(h http.Header) (Correlation, TraceContext, error) {
	var c Correlation
	var tc TraceContext
	if h == nil {
		return c, tc, nil
	}
	c.CorrelationID = h.Get(HeaderCorrelationID)
	c.RequestID = h.Get(HeaderRequestID)
	if err := c.Validate(); err != nil {
		return Correlation{}, TraceContext{}, err
	}
	if raw := h.Get(HeaderTraceparent); raw != "" {
		parsed, err := ParseTraceparent(raw)
		if err != nil {
			return Correlation{}, TraceContext{}, err
		}
		tc = parsed
	}
	return c, tc, nil
}
