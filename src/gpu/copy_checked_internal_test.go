package gpu

import (
	"context"
	"testing"
)

// TestCopyCheckedPanjangSalah memastikan copyChecked menolak panjang yang
// tidak cocok (jalur error numerik).
func TestCopyCheckedPanjangSalah(t *testing.T) {
	ctx := context.Background()
	dst := make([]byte, 4)
	src := make([]byte, 8)
	if err := copyChecked(ctx, dst, src); err == nil {
		t.Fatal("length mismatch: expected error")
	}
}

// TestCopyCheckedKonteksDibatalkan memastikan copyChecked menghormasi
// pembatalan konteks.
func TestCopyCheckedKonteksDibatalkan(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	dst := make([]byte, 4)
	src := make([]byte, 4)
	if err := copyChecked(ctx, dst, src); err == nil {
		t.Fatal("canceled context: expected error")
	}
}

// TestCopyCheckedKosong memastikan copyChecked pada slice kosong tidak error.
func TestCopyCheckedKosong(t *testing.T) {
	ctx := context.Background()
	var dst, src []byte
	if err := copyChecked(ctx, dst, src); err != nil {
		t.Fatalf("empty copy: %v", err)
	}
}
