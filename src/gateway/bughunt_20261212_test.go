package gateway

import (
	"context"
	"testing"
)

// Bug hunt 2026-12-12: dua ClientKey berbeda dengan hash sama tidak
// boleh last-wins; autentikasi harus fail-closed.
func TestStaticClientAuthenticatorRejectsAmbiguousHash(t *testing.T) {
	hash := HashClientKey("shared-secret")
	auth := StaticClientAuthenticator{Keys: []ClientKey{
		{ID: "key-a", CurrentHash: hash, TenantID: "tenant-a"},
		{ID: "key-b", CurrentHash: hash, TenantID: "tenant-b"},
	}}
	if _, err := auth.Authenticate(context.Background(), "shared-secret"); err == nil {
		t.Fatal("ambiguous client hash authenticated, want rejection")
	}
	// Key tunggal tetap bekerja.
	single := StaticClientAuthenticator{Keys: []ClientKey{
		{ID: "key-a", CurrentHash: hash, TenantID: "tenant-a"},
	}}
	id, err := single.Authenticate(context.Background(), "shared-secret")
	if err != nil || id.TenantID != "tenant-a" || id.KeyID != "key-a" {
		t.Fatalf("single key authenticate = %+v, %v", id, err)
	}
}
