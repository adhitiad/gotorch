package compiler

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

// TestSlotTemplatePoolRetentionIsBounded membuktikan D5 (T49.13): retensi
// template dibatasi budget, penolakan saat penuh tidak error, dan close
// melepas seluruh retensi. Mode tak terbatas hanya bila diminta eksplisit.
func TestSlotTemplatePoolRetentionIsBounded(t *testing.T) {
	const (
		budget    = int64(1024)
		templateB = int64(512)
	)
	pool := newSlotTemplatePool(budget)
	admitted := int64(0)
	for i := int64(0); ; i++ {
		key := slotTemplateKey{dtype: dtype.Float32, capacityBytes: templateB, slot: i}
		token := slotLeaseToken{slot: i, value: ValueID(i), valid: true}
		if _, ok := pool.acquire(key, token); !ok {
			break
		}
		admitted++
		if admitted > 64 {
			t.Fatal("budget tidak ditegakkan: acquire terus berhasil")
		}
	}
	templates, total, closed := pool.stats()
	if closed {
		t.Fatal("pool baru sudah closed")
	}
	if admitted == 0 {
		t.Fatal("tidak ada template yang diadmit; tes tidak bermakna")
	}
	if total > budget {
		t.Fatalf("retained bytes %d melebihi budget %d", total, budget)
	}
	if int64(templates) != admitted || total != admitted*templateB {
		t.Fatalf("stats templates=%d total=%d, want %d/%d", templates, total, admitted, admitted*templateB)
	}
	pool.close()
	templates, total, closed = pool.stats()
	if !closed || templates != 0 || total != 0 {
		t.Fatalf("setelah close: templates=%d total=%d closed=%v, want 0/0/true", templates, total, closed)
	}

	// Budget nol = tak terbatas secara eksplisit (pool milik executor);
	// tetap dilepas seluruhnya saat close.
	unbounded := newSlotTemplatePool(0)
	for i := int64(0); i < 8; i++ {
		key := slotTemplateKey{dtype: dtype.Float32, capacityBytes: templateB, slot: i}
		if _, ok := unbounded.acquire(key, slotLeaseToken{slot: i, value: ValueID(i), valid: true}); !ok {
			t.Fatalf("unbounded pool menolak key %d", i)
		}
	}
	if _, total, _ := unbounded.stats(); total != 8*templateB {
		t.Fatalf("unbounded retained = %d, want %d", total, 8*templateB)
	}
	unbounded.close()
	if _, total, closed := unbounded.stats(); !closed || total != 0 {
		t.Fatalf("unbounded close: total=%d closed=%v, want 0/true", total, closed)
	}
}
