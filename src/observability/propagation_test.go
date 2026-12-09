package observability

import (
	"net/http"
	"testing"
)

func TestPropagationHeadersRoundTrip(t *testing.T) {
	c := Correlation{CorrelationID: "0123456789abcdef0123456789abcdef", RequestID: "req-1"}
	tc := fixedTrace()
	h := http.Header{}
	if err := InjectPropagationHeaders(h, c, tc); err != nil {
		t.Fatalf("Inject: %v", err)
	}
	gotC, gotTC, err := ExtractPropagationHeaders(h)
	if err != nil {
		t.Fatalf("Extract: %v", err)
	}
	if gotC != c {
		t.Fatalf("correlation=%+v want %+v", gotC, c)
	}
	// Traceparent tidak membawa parent span; span hasil parse adalah leaf.
	wantTC := TraceContext{TraceID: tc.TraceID, SpanID: tc.SpanID, Sampled: true}
	if gotTC != wantTC {
		t.Fatalf("trace=%+v want %+v", gotTC, wantTC)
	}
	// Tenant/worker tidak pernah ditulis sebagai header propagasi.
	if h.Get("X-Tenant-Id") != "" || h.Get("X-Worker-Id") != "" {
		t.Fatalf("header identitas ikut terpropagasi: %v", h)
	}
}

func TestPropagationHeadersAbsentAndInvalid(t *testing.T) {
	c, tc, err := ExtractPropagationHeaders(http.Header{})
	if err != nil || !c.IsZero() || !tc.IsZero() {
		t.Fatalf("header kosong: c=%+v tc=%+v err=%v", c, tc, err)
	}
	c, tc, err = ExtractPropagationHeaders(nil)
	if err != nil || !c.IsZero() || !tc.IsZero() {
		t.Fatalf("header nil: c=%+v tc=%+v err=%v", c, tc, err)
	}
	h := http.Header{}
	h.Set(HeaderCorrelationID, "jahat\nbaris")
	if _, _, err := ExtractPropagationHeaders(h); err == nil {
		t.Fatal("correlation header berisi kontrol harus ditolak")
	}
	h2 := http.Header{}
	h2.Set(HeaderTraceparent, "00-0123456789ABCDEF0123456789abcdef-0123456789abcdef-01")
	if _, _, err := ExtractPropagationHeaders(h2); err == nil {
		t.Fatal("traceparent huruf besar harus ditolak")
	}
	// Inject yang ditolak tidak mengubah header tujuan.
	h3 := http.Header{}
	if err := InjectPropagationHeaders(h3, Correlation{RequestID: "a\nb"}, TraceContext{}); err == nil {
		t.Fatal("inject korelasi rusak harus ditolak")
	}
	if len(h3) != 0 {
		t.Fatalf("header tujuan berubah setelah inject gagal: %v", h3)
	}
	if err := InjectPropagationHeaders(nil, Correlation{}, TraceContext{}); err == nil {
		t.Fatal("header nil harus ditolak saat inject")
	}
}
