package registry

import (
	"context"
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func writeManifestArtifact(t *testing.T, dir, name, content string) ManifestTensorFile {
	t.Helper()
	if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256([]byte(content))
	return ManifestTensorFile{Name: "weights", Path: name, Digest: "sha256:" + hex.EncodeToString(sum[:]), Size: int64(len(content)), Format: "bin", Role: "weights"}
}

func manifestForArtifact(a ManifestTensorFile) *ModelManifest {
	return &ModelManifest{SchemaVersion: ModelManifestSchemaVersion, Model: ModelIdentity{Name: "demo-model"}, Revision: "rev1", Artifacts: []ManifestTensorFile{a}, Architecture: ManifestArchitecture{Name: "demo"}, Status: ManifestStatusSupported}
}

func TestVerifyManifestArtifactDigestsAndActivation(t *testing.T) {
	dir := t.TempDir()
	art := writeManifestArtifact(t, dir, "w.bin", "hello")
	m := manifestForArtifact(art)
	resolver := func(p string) (string, error) { return filepath.Join(dir, p), nil }
	res, err := AuthorizeActivation(context.Background(), m, []byte("payload"), nil, SignaturePolicy{}, nil, 1024, resolver)
	if err != nil || res.Decision != DecisionAllowed || !res.DigestOK {
		t.Fatalf("expected allowed, got res=%+v err=%v", res, err)
	}
	// modify file
	if err := os.WriteFile(filepath.Join(dir, "w.bin"), []byte("tampered"), 0o644); err != nil {
		t.Fatal(err)
	}
	res, err = AuthorizeActivation(context.Background(), m, []byte("payload"), nil, SignaturePolicy{}, nil, 1024, resolver)
	if err == nil || res.Decision != DecisionRejected || res.DigestOK {
		t.Fatalf("expected rejected digest, got res=%+v err=%v", res, err)
	}
}

func TestAuthorizeActivationSignaturePolicy(t *testing.T) {
	dir := t.TempDir()
	art := writeManifestArtifact(t, dir, "w.bin", "hello")
	m := manifestForArtifact(art)
	resolver := func(p string) (string, error) { return filepath.Join(dir, p), nil }
	pub, priv, err := ed25519.GenerateKey(nil)
	if err != nil {
		t.Fatal(err)
	}
	payload, err := MarshalModelManifest(m)
	if err != nil {
		t.Fatal(err)
	}
	sig := ed25519.Sign(priv, payload)
	root := TrustRoot{KeyID: "k1", Algorithm: "ed25519", PublicKey: hex.EncodeToString(pub)}
	policy := SignaturePolicy{Required: true, TrustRoots: []TrustRoot{root}, Now: func() time.Time { return time.Unix(10, 0).UTC() }}

	res, err := AuthorizeActivation(context.Background(), m, payload, sig, policy, Ed25519Verifier{}, 1024, resolver)
	if err != nil || !res.SignatureOK || res.KeyID != "k1" || res.Decision != DecisionAllowed {
		t.Fatalf("expected allowed signed, got res=%+v err=%v", res, err)
	}
	// Signature valid atas payload lain tidak terikat ke manifest ini:
	// payload yang berbeda dari byte kanonik manifest harus ditolak
	// meskipun signature-nya valid untuk payload tersebut.
	otherPayload := []byte("some-other-payload")
	otherSig := ed25519.Sign(priv, otherPayload)
	res, err = AuthorizeActivation(context.Background(), m, otherPayload, otherSig, policy, Ed25519Verifier{}, 1024, resolver)
	if err == nil || res.Decision != DecisionRejected {
		t.Fatalf("expected payload-binding rejection, got res=%+v err=%v", res, err)
	}
	// missing signature
	res, err = AuthorizeActivation(context.Background(), m, payload, nil, policy, Ed25519Verifier{}, 1024, resolver)
	if err == nil || res.Decision != DecisionRejected {
		t.Fatalf("expected missing signature rejection, got res=%+v err=%v", res, err)
	}
	// revoked key
	revoked := policy
	revoked.TrustRoots = []TrustRoot{{KeyID: "k1", Algorithm: "ed25519", PublicKey: hex.EncodeToString(pub), Revoked: true}}
	res, err = AuthorizeActivation(context.Background(), m, payload, sig, revoked, Ed25519Verifier{}, 1024, resolver)
	if err == nil || res.Decision != DecisionRejected {
		t.Fatalf("expected revoked rejection, got res=%+v err=%v", res, err)
	}
}

func TestNewProvenanceRecordAndSecretGuard(t *testing.T) {
	m := manifestForArtifact(ManifestTensorFile{Name: "weights", Path: "w.bin", Digest: "sha256:" + strings.Repeat("a", 64), Size: 1, Format: "bin"})
	m.Source.Publisher = "pub"
	m.Source.URL = "https://example.com/m"
	m.License = "apache-2.0"
	rec := NewProvenanceRecord(m, "2026-12-08T00:00:00Z", VerificationResult{Decision: DecisionAllowed, DigestOK: true})
	if rec.Publisher != "pub" || rec.Source != "https://example.com/m" || rec.License != "apache-2.0" || rec.Verification.Decision != DecisionAllowed {
		t.Fatalf("unexpected record: %+v", rec)
	}
	m.Provenance.Signature = "-----BEGIN PRIVATE KEY-----abc"
	if err := m.Validate(); err == nil {
		t.Fatal("expected private key material rejection")
	}
}
