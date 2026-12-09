package observability

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"
	"time"
)

var waktuLog = time.Date(2026, 12, 8, 0, 0, 0, 0, time.UTC)

// TestRedactRecordAdversarialFixtures adalah acceptance T21.3: fixture
// bermusuhan yang membawa prompt, completion, dokumen, kredensial, dan
// teks error rahasia pada berbagai posisi tidak boleh muncul di output
// teredaksi mana pun.
func TestRedactRecordAdversarialFixtures(t *testing.T) {
	record := LogRecord{
		Time:        waktuLog,
		Level:       LevelInfo,
		Message:     "gateway.route",
		Component:   "gateway",
		Stage:       StageGatewayRoute,
		Correlation: Correlation{CorrelationID: "0123456789abcdef0123456789abcdef", RequestID: "req-1", TenantID: "tenant-a"},
		Error:       errors.New("upstream failed Bearer supersecretvalue prompt=SECRET-CONTENT"),
		Fields: map[string]any{
			"prompt":       "SECRET PROMPT CONTENT",
			"completion":   "SECRET COMPLETION CONTENT",
			"document":     "SECRET DOCUMENT CONTENT",
			"password":     "hunter2secret",
			"api_key":      "sk-live-secret-value",
			"note":         "plain diagnostic note",
			"token_count":  int64(42),
			"nested":       map[string]any{"prompt": "SECRET NESTED VALUE"},
			"raw_bytes":    []byte("SECRET BYTES"),
			"big":          strings.Repeat("A", 200),
			"auth_note":    "Authorization: Bearer abcdefghijsecret",
			"req_id":       "field-must-be-dropped",
			"link":         "https://user:pass123@example.com/path?q=secret-token#frag",
			"home_path":    "/home/alice/secret-dir/file.txt",
			"endpoint_url": "https://example.com/v1/chat?api_key=supersecretvalue#section",
			"status":       200,
			"ratio":        0.25,
			"ok":           true,
		},
	}
	redacted, err := RedactRecord(record)
	if err != nil {
		t.Fatalf("RedactRecord: %v", err)
	}
	if redacted.Error != nil {
		t.Fatal("Error asal harus dikosongkan")
	}
	if redacted.ErrorCategory != ErrorCategoryInternal {
		t.Fatalf("kategori=%q want internal untuk error tak dikenal", redacted.ErrorCategory)
	}
	data, err := json.Marshal(redacted)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	forbidden := []string{
		"SECRET PROMPT", "SECRET COMPLETION", "SECRET DOCUMENT", "SECRET NESTED",
		"SECRET BYTES", "hunter2secret", "sk-live-secret", "supersecretvalue",
		"abcdefghijsecret", "pass123", "alice", "secret-dir", "Bearer",
		"field-must-be-dropped",
	}
	for _, needle := range forbidden {
		if strings.Contains(string(data), needle) {
			t.Fatalf("output teredaksi membocorkan %q: %s", needle, data)
		}
	}
	var decoded map[string]any
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatal(err)
	}
	if decoded["prompt"] != RedactedValue || decoded["completion"] != RedactedValue || decoded["document"] != RedactedValue {
		t.Fatalf("kunci sensitif harus menjadi penanda: %v", decoded)
	}
	if decoded["token_count"] != float64(42) || decoded["status"] != float64(200) || decoded["ok"] != true {
		t.Fatalf("field skalar aman hilang: %v", decoded)
	}
	if decoded["home_path"] != "file.txt" {
		t.Fatalf("home_path=%v want basename file.txt", decoded["home_path"])
	}
	if _, present := decoded["req_id"]; present {
		t.Fatalf("field nama terlarang ikut lolos: %v", decoded)
	}
	if decoded["error_category"] != "internal" || decoded["has_error"] != true {
		t.Fatalf("konteks error hilang: %v", decoded)
	}
	if decoded["correlation_id"] != "0123456789abcdef0123456789abcdef" || decoded["request_id"] != "req-1" {
		t.Fatalf("korelasi datar hilang: %v", decoded)
	}
	// Idempoten.
	again, err := RedactRecord(redacted)
	if err != nil {
		t.Fatalf("redaksi kedua: %v", err)
	}
	data2, _ := json.Marshal(again)
	if string(data2) != string(data) {
		t.Fatalf("redaksi tidak idempoten:\n%s\n%s", data, data2)
	}
}

func TestRedactRecordRejectsStructuralGarbage(t *testing.T) {
	base := LogRecord{Time: waktuLog, Level: LevelInfo, Message: "model.load"}
	bads := map[string]LogRecord{
		"pesan kalimat bebas": func() LogRecord { r := base; r.Message = "hello world this is SECRET free text"; return r }(),
		"pesan huruf besar":   func() LogRecord { r := base; r.Message = "ModelLoad"; return r }(),
		"level asing":         func() LogRecord { r := base; r.Level = Level("verbose"); return r }(),
		"komponen spasi":      func() LogRecord { r := base; r.Component = "bad component"; return r }(),
		"korelasi kontrol":    func() LogRecord { r := base; r.Correlation = Correlation{TenantID: "a\nb"}; return r }(),
		"durasi negatif":      func() LogRecord { r := base; r.DurationMS = -1; return r }(),
		"error tanpa kategori": func() LogRecord {
			r := base
			r.Phase = PhaseError
			return r
		}(),
	}
	for name, record := range bads {
		if _, err := RedactRecord(record); err == nil {
			t.Fatalf("%s harus ditolak", name)
		}
	}
	// Waktu kosong terisi oleh jam redaksi.
	r := base
	r.Time = time.Time{}
	out, err := RedactRecord(r)
	if err != nil || out.Time.IsZero() {
		t.Fatalf("waktu kosong harus terisi: %+v err=%v", out.Time, err)
	}
}

func TestLooksSensitive(t *testing.T) {
	sensitive := []string{
		"Bearer abcdefghijklmnopqrstuvwxyz",
		"password=hunter2",
		"sk-live-1234567890abcdef",
		"AKIAIOSFODNN7EXAMPLE",
		"eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.signaturepart",
		"https://user:pass@example.com/x",
		"Ab3dEf6hIjKlMnOpQrStUvWxYz0123456789",
	}
	for _, s := range sensitive {
		if !LooksSensitive(s) {
			t.Fatalf("LooksSensitive(%q)=false want true", s)
		}
	}
	safe := []string{
		"plain diagnostic note",
		"0123456789abcdef0123456789abcdef",
		"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
		"https://example.com/v1/chat",
		"gateway.route",
	}
	for _, s := range safe {
		if LooksSensitive(s) {
			t.Fatalf("LooksSensitive(%q)=true want false", s)
		}
	}
}
