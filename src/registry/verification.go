package registry

import (
	"context"
	"crypto/ed25519"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// ErrIntegrityMismatch menandakan digest artefak tidak cocok.
var ErrIntegrityMismatch = errors.New("registry: integrity mismatch")

// VerificationDecision adalah hasil keputusan verifikasi yang dapat diaudit.
type VerificationDecision string

const (
	DecisionAllowed  VerificationDecision = "allowed"
	DecisionRejected VerificationDecision = "rejected"
)

// VerificationResult mencatat keputusan verifikasi secara reproducible.
type VerificationResult struct {
	Decision     VerificationDecision `json:"decision"`
	Reason       string               `json:"reason,omitempty"`
	DigestOK     bool                 `json:"digest_ok"`
	SignatureOK  bool                 `json:"signature_ok"`
	SignatureReq bool                 `json:"signature_required"`
	CheckedAt    string               `json:"checked_at,omitempty"`
	KeyID        string               `json:"key_id,omitempty"`
}

// ProvenanceRecord mencatat asal dan keputusan verifikasi artefak.
type ProvenanceRecord struct {
	Publisher    string             `json:"publisher,omitempty"`
	Source       string             `json:"source,omitempty"`
	RetrievedAt  string             `json:"retrieved_at,omitempty"`
	License      string             `json:"license,omitempty"`
	Digest       string             `json:"digest,omitempty"`
	Verification VerificationResult `json:"verification"`
}

// TrustRoot adalah kunci publik tepercaya untuk verifikasi signature.
type TrustRoot struct {
	KeyID     string `json:"key_id"`
	Algorithm string `json:"algorithm"`  // "ed25519"
	PublicKey string `json:"public_key"` // hex, 32-byte ed25519 public key
	Revoked   bool   `json:"revoked,omitempty"`
}

// SignaturePolicy mengatur signature wajib dan trust root.
type SignaturePolicy struct {
	Required   bool
	TrustRoots []TrustRoot
	Now        func() time.Time
}

// SignatureVerifier memverifikasi signature payload.
type SignatureVerifier interface {
	Verify(payload, signature []byte, roots []TrustRoot) (keyID string, err error)
}

// Ed25519Verifier memverifikasi signature Ed25519.
type Ed25519Verifier struct{}

func (Ed25519Verifier) Verify(payload, signature []byte, roots []TrustRoot) (string, error) {
	if len(signature) != ed25519.SignatureSize {
		return "", fmt.Errorf("%w: invalid ed25519 signature length", errs.ErrInvalidArgument)
	}
	var sawActive bool
	for _, root := range roots {
		if root.Revoked {
			continue
		}
		if root.Algorithm != "ed25519" {
			continue
		}
		pub, err := decodeHexBytes(root.PublicKey)
		if err != nil || len(pub) != ed25519.PublicKeySize {
			return "", fmt.Errorf("%w: invalid ed25519 trust root %q", errs.ErrInvalidArgument, root.KeyID)
		}
		sawActive = true
		if ed25519.Verify(ed25519.PublicKey(pub), payload, signature) {
			if root.KeyID == "" {
				return "ed25519", nil
			}
			return root.KeyID, nil
		}
	}
	if !sawActive {
		return "", fmt.Errorf("%w: no active ed25519 trust root", errs.ErrInvalidArgument)
	}
	return "", fmt.Errorf("%w: signature verification failed", errs.ErrInvalidArgument)
}

// VerifyManifestArtifactDigests memverifikasi digest SHA-256 setiap komponen
// artefak manifest sebelum aktivasi. Resolver path harus membatasi path ke root aman.
func VerifyManifestArtifactDigests(ctx context.Context, m *ModelManifest, maxBytes int64, pathResolver func(string) (string, error)) error {
	if err := checkContext(ctx); err != nil {
		return err
	}
	if m == nil {
		return fmt.Errorf("%w: nil model manifest", errs.ErrInvalidArgument)
	}
	if err := m.Validate(); err != nil {
		return err
	}
	if maxBytes <= 0 {
		maxBytes = MaxCASBlobBytes
	}
	if pathResolver == nil {
		return fmt.Errorf("%w: nil path resolver", errs.ErrInvalidArgument)
	}
	for _, art := range m.Artifacts {
		if err := checkContext(ctx); err != nil {
			return err
		}
		path, err := pathResolver(art.Path)
		if err != nil {
			return err
		}
		sum, n, err := sha256File(path, maxBytes)
		if err != nil {
			return fmt.Errorf("verify artifact %q: %w", art.Name, err)
		}
		if art.Size > 0 && n != art.Size {
			return fmt.Errorf("%w: artifact %q size mismatch: got %d want %d", errs.ErrInvalidArgument, art.Name, n, art.Size)
		}
		want := strings.TrimPrefix(art.Digest, "sha256:")
		if subtle.ConstantTimeCompare([]byte(sum), []byte(want)) != 1 {
			return fmt.Errorf("%w: artifact %q digest mismatch", ErrIntegrityMismatch, art.Name)
		}
	}
	return nil
}

// AuthorizeActivation memverifikasi digest dan signature opsional sebelum aktivasi.
// Keputusan fail-closed saat policy mewajibkan signature.
func AuthorizeActivation(ctx context.Context, m *ModelManifest, payload, sig []byte, policy SignaturePolicy, verifier SignatureVerifier, maxBytes int64, pathResolver func(string) (string, error)) (VerificationResult, error) {
	now := time.Now().UTC()
	if policy.Now != nil {
		now = policy.Now().UTC()
	}
	res := VerificationResult{CheckedAt: now.Format(time.RFC3339), SignatureReq: policy.Required}
	if err := VerifyManifestArtifactDigests(ctx, m, maxBytes, pathResolver); err != nil {
		res.Decision = DecisionRejected
		res.Reason = err.Error()
		return res, err
	}
	res.DigestOK = true
	if policy.Required {
		if verifier == nil {
			res.Decision = DecisionRejected
			res.Reason = "signature required but verifier is not configured"
			return res, fmt.Errorf("%w: %s", errs.ErrInvalidArgument, res.Reason)
		}
		if len(sig) == 0 {
			res.Decision = DecisionRejected
			res.Reason = "signature required but missing"
			return res, fmt.Errorf("%w: %s", errs.ErrInvalidArgument, res.Reason)
		}
		// Signature harus terikat ke manifest ini: payload yang
		// diverifikasi wajib sama dengan byte kanonik manifest yang
		// digest-nya baru saja diperiksa. Payload arbitrer dengan
		// signature valid atas payload lain tidak boleh lolos.
		canonical, err := MarshalModelManifest(m)
		if err != nil {
			res.Decision = DecisionRejected
			res.Reason = err.Error()
			return res, err
		}
		if subtle.ConstantTimeCompare(payload, canonical) != 1 {
			res.Decision = DecisionRejected
			res.Reason = "signature payload does not match manifest"
			return res, fmt.Errorf("%w: %s", errs.ErrInvalidArgument, res.Reason)
		}
		keyID, err := verifier.Verify(payload, sig, policy.TrustRoots)
		if err != nil {
			res.Decision = DecisionRejected
			res.Reason = err.Error()
			return res, err
		}
		res.SignatureOK = true
		res.KeyID = keyID
	}
	res.Decision = DecisionAllowed
	return res, nil
}

// NewProvenanceRecord membentuk catatan provenance dari manifest dan hasil verifikasi.
func NewProvenanceRecord(m *ModelManifest, retrievedAt string, result VerificationResult) ProvenanceRecord {
	rec := ProvenanceRecord{RetrievedAt: retrievedAt, Verification: result}
	if m == nil {
		return rec
	}
	rec.Publisher = m.Source.Publisher
	rec.Source = m.Source.URL
	rec.License = m.License
	if len(m.Artifacts) == 1 {
		rec.Digest = m.Artifacts[0].Digest
	}
	return rec
}

func decodeHexBytes(s string) ([]byte, error) {
	s = strings.TrimSpace(s)
	if s == "" || len(s)%2 != 0 {
		return nil, fmt.Errorf("invalid hex")
	}
	b, err := hex.DecodeString(s)
	if err != nil {
		return nil, err
	}
	return b, nil
}

func sha256File(path string, maxBytes int64) (string, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", 0, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return "", 0, err
	}
	if !st.Mode().IsRegular() {
		return "", 0, fmt.Errorf("%w: artifact path is not a regular file", errs.ErrInvalidArgument)
	}
	h := sha256.New()
	n, err := io.Copy(h, io.LimitReader(f, maxBytes+1))
	if err != nil {
		return "", 0, err
	}
	if n > maxBytes {
		return "", 0, fmt.Errorf("%w: artifact exceeds max bytes %d", errs.ErrInvalidArgument, maxBytes)
	}
	return hex.EncodeToString(h.Sum(nil)), n, nil
}
