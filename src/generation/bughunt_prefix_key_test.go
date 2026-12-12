package generation

import "testing"

// Regresi D3-2: encoding String() PrefixCacheKey harus injektif —
// nilai field yang mengandung separator "|" dan "=" tidak boleh
// bertabrakan dengan kunci semantik lain yang berbeda.
func TestPrefixCacheKeyStringIsUnambiguous(t *testing.T) {
	base := PrefixCacheKey{
		ModelRevision: "m1", DType: "f32", PositionConfig: "rope",
		AttentionConfig: "gqa", Tenant: "t1", PolicyDomain: "p",
	}
	a := base
	a.Tokenizer = "tok|adapter=evil"
	a.Adapter = "real"
	b := base
	b.Tokenizer = "tok"
	b.Adapter = "evil|adapter=real"
	if !a.Proven() || !b.Proven() {
		t.Fatalf("keys must be proven: a=%v b=%v", a.Proven(), b.Proven())
	}
	if a.String() == b.String() {
		t.Fatalf("ambiguous semantic key encoding collides:\nA=%s\nB=%s", a.String(), b.String())
	}
	// Batas field yang mengandung "=" dan "|" juga tidak boleh
	// bertabrakan lewat pemindahan separator antar field.
	c := base
	c.Tokenizer = "tok"
	c.Adapter = "real"
	d := base
	d.Tokenizer = "tok|adapter=real"
	d.Adapter = ""
	if c.String() == d.String() {
		t.Fatalf("ambiguous semantic key encoding collides (adapter empty):\nC=%s\nD=%s", c.String(), d.String())
	}
}
