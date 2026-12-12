package registry

import (
	"strings"
	"testing"
)

// Regression sesi bug-hunt 2026-12-12: sanitizeModelKey tidak boleh
// menyisakan karakter ilegal Windows (?*) dan URL berbeda yang hanya
// berbeda pada query string tidak boleh bertabrakan.
func TestSanitizeModelKeyBughunt(t *testing.T) {
	for _, in := range []string{
		"https://host/model.bin?Signature=abc&Expires=1",
		"https://host/model.bin?Signature=xyz&Expires=2",
		"https://host/a*b:c?d",
	} {
		out := sanitizeModelKey(in)
		if strings.ContainsAny(out, "?*:\"<>|") {
			t.Fatalf("sanitizeModelKey(%q)=%q masih berisi karakter ilegal", in, out)
		}
		if len(out) > 64 {
			t.Fatalf("sanitizeModelKey(%q) terlalu panjang: %d", in, len(out))
		}
	}
	a := sanitizeModelKey("https://host/model.bin?Signature=abc&Expires=1")
	b := sanitizeModelKey("https://host/model.bin?Signature=xyz&Expires=2")
	if a == b {
		t.Fatalf("dua URL bertanda tangan berbeda bertabrakan ke kunci yang sama: %q", a)
	}
	long1 := "https://host/" + strings.Repeat("a", 100) + "1"
	long2 := "https://host/" + strings.Repeat("a", 100) + "2"
	if sanitizeModelKey(long1) == sanitizeModelKey(long2) {
		t.Fatal("URL panjang berprefiks sama bertabrakan setelah pemotongan")
	}
}
