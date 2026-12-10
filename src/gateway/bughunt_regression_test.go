package gateway

import (
	"testing"
	"time"
)

// Fingerprint payload idempotency tidak boleh ambigu: daftar input
// yang berbeda yang bergabung menjadi string sama dengan separator
// NUL harus menghasilkan fingerprint berbeda.
func TestBughuntIdemPayloadNoAmbiguity(t *testing.T) {
	a := idemPayload(RouteRequest{Task: TaskEmbeddings, Inputs: []string{"a\x00b"}})
	b := idemPayload(RouteRequest{Task: TaskEmbeddings, Inputs: []string{"a", "b"}})
	if a == b {
		t.Fatal("idemPayload bertabrakan untuk [a\\x00b] vs [a b]")
	}
	c := idemPayload(RouteRequest{Task: TaskEmbeddings, Inputs: []string{"ab"}, Prompt: "c"})
	d := idemPayload(RouteRequest{Task: TaskEmbeddings, Inputs: []string{"a"}, Prompt: "bc"})
	if c == d {
		t.Fatal("idemPayload bertabrakan pada batas inputs/prompt")
	}
}

// Afinita kedaluwarsa tidak boleh meninggalkan entri duplikat di
// affinityOrder yang tumbuh tanpa batas antarsiklus TTL.
func TestBughuntAffinityOrderDoesNotGrowAcrossExpiry(t *testing.T) {
	cur := time.Unix(1700000000, 0)
	r := &Router{
		cfg:      RouterConfig{AffinityTTL: time.Minute, AffinityMaxEntries: 10},
		now:      func() time.Time { return cur },
		affinity: map[string]affinityRecord{},
	}
	record := func(worker string) {
		r.mu.Lock()
		defer r.mu.Unlock()
		r.recordAffinityLocked("", "s1", "m", worker)
	}
	lookup := func() string {
		r.mu.Lock()
		defer r.mu.Unlock()
		return r.affinityWorkerLocked("", "s1", "m")
	}

	record("w1")
	cur = cur.Add(2 * time.Minute)
	if got := lookup(); got != "" {
		t.Fatalf("afinita kedaluwarsa masih dikembalikan: %q", got)
	}
	record("w2")
	if got := lookup(); got != "w2" {
		t.Fatalf("afinita sesudah record ulang = %q, want w2", got)
	}
	if len(r.affinityOrder) != 1 {
		t.Fatalf("affinityOrder len=%d, want 1 (satu entri per sesi hidup)", len(r.affinityOrder))
	}
}
