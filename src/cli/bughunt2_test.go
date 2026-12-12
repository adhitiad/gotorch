package cli

import (
	"bytes"
	"strings"
	"testing"
)

// Regression sesi bug-hunt 2026-12-12 (domain kecil #18/#19).
func TestWriteUppercaseJSONFormatEmitsJSON(t *testing.T) {
	env, err := NewEnvelope("ping", map[string]any{"ok": true})
	if err != nil {
		t.Fatalf("NewEnvelope: %v", err)
	}
	var buf bytes.Buffer
	if err := Write(&buf, Format("JSON"), env); err != nil {
		t.Fatalf("Write: %v", err)
	}
	out := strings.TrimSpace(buf.String())
	if !strings.HasPrefix(out, "{") {
		t.Fatalf("Format JSON kapital harus menghasilkan JSON, dapat %q", out)
	}
}

func TestExitCodeInvalidEnvelopeNotOK(t *testing.T) {
	if got := ExitCode(Envelope{Status: StatusError}); got == ExitOK {
		t.Fatal("envelope gagal tanpa Error tidak boleh ExitOK")
	}
	if got := ExitCode(Envelope{}); got == ExitOK {
		t.Fatal("envelope kosong tidak valid tidak boleh ExitOK")
	}
}
