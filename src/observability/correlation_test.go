package observability

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestCorrelationValidate(t *testing.T) {
	full := Correlation{
		CorrelationID:    "0123456789abcdef0123456789abcdef",
		RequestID:        "req-42",
		SessionID:        "sess-1",
		TenantID:         "tenant-a",
		ModelID:          "model-1",
		ModelRevision:    "rev-2@sha256:abc",
		WorkflowRunID:    "run-7",
		DistributedRunID: "drun-3",
		WorkerID:         "worker-1",
	}
	if err := full.Validate(); err != nil {
		t.Fatalf("full valid correlation ditolak: %v", err)
	}
	if err := (Correlation{}).Validate(); err != nil {
		t.Fatalf("korelasi kosong harus valid: %v", err)
	}
	cases := map[string]Correlation{
		"request terlalu panjang": {RequestID: strings.Repeat("r", MaxIDLength+1)},
		"worker terlalu panjang":  {WorkerID: strings.Repeat("w", MaxExtendedIDLength+1)},
		"tenant kontrol":          {TenantID: "tenant\na"},
		"session spasi pinggir":   {SessionID: " sess"},
		"model bukan utf8":        {ModelID: "\xff"},
		"revision karakter del":   {ModelRevision: "rev\x7f"},
	}
	for name, c := range cases {
		if err := c.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("%s: err=%v want ErrInvalidArgument", name, err)
		}
	}
	// Worker pada batas extended (256 byte, kontrak distributed) diterima.
	if err := (Correlation{WorkerID: strings.Repeat("w", MaxExtendedIDLength)}).Validate(); err != nil {
		t.Fatalf("worker 256 byte harus diterima: %v", err)
	}
	// Pesan error tidak boleh mengutip nilai yang ditolak.
	secretish := "rahasia\nbaris"
	err := Correlation{TenantID: secretish}.Validate()
	if err == nil || strings.Contains(err.Error(), "rahasia") {
		t.Fatalf("pesan error membocorkan nilai ditolak: %v", err)
	}
}

func TestCorrelationPrimaryID(t *testing.T) {
	cases := []struct {
		c    Correlation
		want string
	}{
		{Correlation{}, ""},
		{Correlation{SessionID: "s1"}, "s1"},
		{Correlation{RequestID: "r1", SessionID: "s1"}, "r1"},
		{Correlation{CorrelationID: "c1", RequestID: "r1"}, "c1"},
	}
	for _, tc := range cases {
		if got := tc.c.PrimaryID(); got != tc.want {
			t.Fatalf("PrimaryID(%+v)=%q want %q", tc.c, got, tc.want)
		}
	}
}

func fixedTrace() TraceContext {
	return TraceContext{
		TraceID:      "0123456789abcdef0123456789abcdef",
		SpanID:       "0123456789abcdef",
		ParentSpanID: "fedcba9876543210",
		Sampled:      true,
	}
}

func TestTraceContextValidateAndParse(t *testing.T) {
	tc := fixedTrace()
	if err := tc.Validate(); err != nil {
		t.Fatalf("trace valid ditolak: %v", err)
	}
	want := "00-0123456789abcdef0123456789abcdef-0123456789abcdef-01"
	if got := tc.String(); got != want {
		t.Fatalf("String=%q want %q", got, want)
	}
	parsed, err := ParseTraceparent(want)
	if err != nil {
		t.Fatalf("ParseTraceparent: %v", err)
	}
	// Parent span tidak ikut di header; hasil parse adalah span saat ini
	// sebagai span leaf tanpa parent.
	wantParsed := TraceContext{TraceID: tc.TraceID, SpanID: tc.SpanID, Sampled: true}
	if parsed != wantParsed {
		t.Fatalf("parsed=%+v want %+v", parsed, wantParsed)
	}
	noop := TraceContext{TraceID: tc.TraceID, SpanID: tc.SpanID}
	got, err := ParseTraceparent(noop.String())
	if err != nil || got.Sampled {
		t.Fatalf("flags 00 sampled=%v err=%v", got.Sampled, err)
	}
	bad := map[string]string{
		"kosong":       "",
		"versi lain":   "01-0123456789abcdef0123456789abcdef-0123456789abcdef-01",
		"huruf besar":  "00-0123456789ABCDEF0123456789abcdef-0123456789abcdef-01",
		"trace nol":    "00-00000000000000000000000000000000-0123456789abcdef-01",
		"span pendek":  "00-0123456789abcdef0123456789abcdef-0123-01",
		"flag non hex": "00-0123456789abcdef0123456789abcdef-0123456789abcdef-zz",
		"field ekstra": "00-0123456789abcdef0123456789abcdef-0123456789abcdef-01-extra",
	}
	for name, raw := range bad {
		if _, err := ParseTraceparent(raw); err == nil {
			t.Fatalf("%s: %q harus ditolak", name, raw)
		}
	}
	partial := TraceContext{TraceID: tc.TraceID}
	if err := partial.Validate(); err == nil {
		t.Fatal("trace context sebagian harus ditolak")
	}
	if (TraceContext{}).Validate() != nil {
		t.Fatal("trace context kosong harus valid")
	}
	zeroSpan := tc
	zeroSpan.SpanID = "0000000000000000"
	if err := zeroSpan.Validate(); err == nil {
		t.Fatal("span semua-nol harus ditolak")
	}
}

func TestTraceContextNewAndChild(t *testing.T) {
	root, err := NewTraceContext(true)
	if err != nil {
		t.Fatalf("NewTraceContext: %v", err)
	}
	if err := root.Validate(); err != nil {
		t.Fatalf("root tidak valid: %v", err)
	}
	child, err := root.Child()
	if err != nil {
		t.Fatalf("Child: %v", err)
	}
	if child.TraceID != root.TraceID || child.ParentSpanID != root.SpanID || child.SpanID == root.SpanID || !child.Sampled {
		t.Fatalf("child=%+v root=%+v", child, root)
	}
	if _, err := (TraceContext{}).Child(); err == nil {
		t.Fatal("child dari trace kosong harus ditolak")
	}
	unsampled, err := NewTraceContext(false)
	if err != nil || unsampled.Sampled || !strings.HasSuffix(unsampled.String(), "-00") {
		t.Fatalf("unsampled=%+v err=%v", unsampled, err)
	}
}

func TestContextPropagation(t *testing.T) {
	ctx := context.Background()
	if got := CorrelationFromContext(ctx); !got.IsZero() {
		t.Fatalf("absen=%+v want kosong", got)
	}
	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
	if got := CorrelationFromContext(nil); !got.IsZero() {
		t.Fatalf("ctx nil=%+v want kosong", got)
	}
	c := Correlation{RequestID: "req-1", TenantID: "tenant-a", WorkerID: "worker-1"}
	ctx2, err := WithCorrelation(ctx, c)
	if err != nil {
		t.Fatalf("WithCorrelation: %v", err)
	}
	if got := CorrelationFromContext(ctx2); got != c {
		t.Fatalf("got=%+v want %+v", got, c)
	}
	tc := fixedTrace()
	ctx3, err := WithTraceContext(ctx2, tc)
	if err != nil {
		t.Fatalf("WithTraceContext: %v", err)
	}
	if got := TraceContextFromContext(ctx3); got != tc {
		t.Fatalf("trace=%+v want %+v", got, tc)
	}
	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
	if _, err := WithCorrelation(nil, c); err == nil {
		t.Fatal("ctx nil harus ditolak")
	}
	if _, err := WithCorrelation(ctx, Correlation{TenantID: "a\nb"}); err == nil {
		t.Fatal("korelasi tidak valid harus ditolak")
	}
	if _, err := WithTraceContext(ctx, TraceContext{TraceID: "x"}); err == nil {
		t.Fatal("trace tidak valid harus ditolak")
	}
}
