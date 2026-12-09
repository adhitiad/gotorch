package fleet

import (
	"context"
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/registry"
)

// DeploymentSchemaVersion adalah versi skema deployment manifest.
const DeploymentSchemaVersion = 1

// SupportedDeploymentAPIVersion adalah versi API fleet yang dapat
// diterapkan DeploymentService saat ini. Manifest dengan APIVersion
// lain lolos validasi struktural tetapi gagal preflight apply.
const SupportedDeploymentAPIVersion = 1

// ErrInvalidDeploymentSignature berarti signature deployment tidak
// valid, tidak dikenal trust root-nya, atau absent padahal wajib.
var ErrInvalidDeploymentSignature = errors.New("gotorch: fleet deployment signature invalid")

// ErrPreflightFailed berarti pra-cek rollout gagal; desired state dan
// deployment record tidak berubah.
var ErrPreflightFailed = errors.New("gotorch: fleet deployment preflight failed")

// ErrNoKnownGoodDeployment berarti rollback diminta tetapi tidak ada
// revisi known-good sebelumnya untuk grup tersebut.
var ErrNoKnownGoodDeployment = errors.New("gotorch: fleet no known-good deployment")

// ErrDeploymentNotFound berarti belum ada deployment untuk grup itu.
var ErrDeploymentNotFound = errors.New("gotorch: fleet deployment not found")

// DeploymentResources adalah kebutuhan sumber daya minimum per worker
// untuk deployment ini. Nol pada field berarti tanpa minimum untuk
// dimensi itu (manifest yang serius sebaiknya mengisinya eksplisit).
type DeploymentResources struct {
	MinMemoryBytes  int64 `json:"min_memory_bytes,omitempty"`
	MinContextLimit int   `json:"min_context_limit,omitempty"`
}

// Validate memeriksa resources tidak negatif.
func (r DeploymentResources) Validate() error {
	if r.MinMemoryBytes < 0 {
		return fmt.Errorf("%w: min memory bytes must be non-negative", errs.ErrInvalidArgument)
	}
	if r.MinContextLimit < 0 {
		return fmt.Errorf("%w: min context limit must be non-negative", errs.ErrInvalidArgument)
	}
	return nil
}

// DeploymentSignature adalah signature atas Digest() manifest.
// Algorithm saat ini hanya "ed25519"; KeyID menunjuk TrustRoot pada
// verifier; Value adalah signature 64-byte terencode hex.
type DeploymentSignature struct {
	Algorithm string `json:"algorithm"`
	KeyID     string `json:"key_id"`
	Value     string `json:"value"`
}

// Validate memeriksa bentuk signature.
func (s DeploymentSignature) Validate() error {
	if s.Algorithm != "ed25519" {
		return fmt.Errorf("%w: unsupported deployment signature algorithm %q", errs.ErrInvalidArgument, s.Algorithm)
	}
	if !validID(s.KeyID) {
		return fmt.Errorf("%w: invalid deployment signature key id %q", errs.ErrInvalidArgument, s.KeyID)
	}
	raw, err := hex.DecodeString(s.Value)
	if err != nil || len(raw) != ed25519.SignatureSize {
		return fmt.Errorf("%w: deployment signature must be %d-byte hex", errs.ErrInvalidArgument, ed25519.SignatureSize)
	}
	return nil
}

// DeploymentManifest adalah manifest deployment berversi untuk satu
// worker group: revisi biner/konfigurasi/model yang harus dijalankan
// (fleet.Revision), platform target, versi API, versi runtime minimum,
// dan kebutuhan sumber daya minimum.
//
// Manifest TIDAK pernah memuat secret atau isi konfigurasi: field
// konfigurasi adalah Revision.ConfigRevision, yaitu nama/revisi
// artefak konfigurasi eksternal yang diambil worker lewat scoped
// credential provider milik aplikasi. Charset token revisi membuat
// JSON konfigurasi inline atau secret tidak dapat diselundupkan lewat
// field mana pun.
//
// Signature bersifat opsional pada level struktur (manifest draf dapat
// dibuat sebelum ditandatangani), tetapi DeploymentService menolak
// menerapkannya kecuali signature valid atau mode AllowUnsigned
// eksplisit diaktifkan untuk pemakaian lokal.
type DeploymentManifest struct {
	SchemaVersion     int                  `json:"schema_version"`
	ManifestID        string               `json:"manifest_id"`
	ClusterID         string               `json:"cluster_id"`
	GroupID           string               `json:"group_id"`
	Revision          Revision             `json:"revision"`
	Platform          string               `json:"platform"`
	APIVersion        int                  `json:"api_version"`
	MinRuntimeVersion string               `json:"min_runtime_version,omitempty"`
	Resources         DeploymentResources  `json:"resources,omitempty"`
	Signature         *DeploymentSignature `json:"signature,omitempty"`
}

// Validate memeriksa invarian struktural manifest. Dukungan versi API
// adalah keputusan apply/preflight, bukan validasi struktur.
func (m DeploymentManifest) Validate() error {
	if m.SchemaVersion != DeploymentSchemaVersion {
		return fmt.Errorf("%w: unsupported deployment schema version %d", errs.ErrUnsupportedSerializationVersion, m.SchemaVersion)
	}
	if !validID(m.ManifestID) {
		return fmt.Errorf("%w: invalid deployment manifest id %q", errs.ErrInvalidArgument, m.ManifestID)
	}
	if !validID(m.ClusterID) {
		return fmt.Errorf("%w: invalid cluster id %q", errs.ErrInvalidArgument, m.ClusterID)
	}
	if !validID(m.GroupID) {
		return fmt.Errorf("%w: invalid group id %q", errs.ErrInvalidArgument, m.GroupID)
	}
	if err := m.Revision.Validate(); err != nil {
		return fmt.Errorf("deployment %q: %w", m.ManifestID, err)
	}
	if !validPlatformString(m.Platform) {
		return fmt.Errorf("%w: platform %q must have form os/arch", errs.ErrInvalidArgument, m.Platform)
	}
	if m.APIVersion < 1 {
		return fmt.Errorf("%w: deployment api version must be positive", errs.ErrInvalidArgument)
	}
	if m.MinRuntimeVersion != "" && !validDottedVersion(m.MinRuntimeVersion) {
		return fmt.Errorf("%w: invalid min runtime version %q", errs.ErrInvalidArgument, m.MinRuntimeVersion)
	}
	if err := m.Resources.Validate(); err != nil {
		return err
	}
	if m.Signature != nil {
		if err := m.Signature.Validate(); err != nil {
			return err
		}
	}
	return nil
}

type deploymentPayload struct {
	SchemaVersion     int                 `json:"schema_version"`
	ManifestID        string              `json:"manifest_id"`
	ClusterID         string              `json:"cluster_id"`
	GroupID           string              `json:"group_id"`
	Revision          Revision            `json:"revision"`
	Platform          string              `json:"platform"`
	APIVersion        int                 `json:"api_version"`
	MinRuntimeVersion string              `json:"min_runtime_version,omitempty"`
	Resources         DeploymentResources `json:"resources,omitempty"`
}

// Digest mengembalikan SHA-256 hex atas JSON kanonis payload manifest
// tanpa signature. Dua manifest dengan isi sama dan urutan model
// berbeda memiliki digest yang sama.
func (m DeploymentManifest) Digest() string {
	payload := deploymentPayload{
		SchemaVersion: m.SchemaVersion, ManifestID: m.ManifestID,
		ClusterID: m.ClusterID, GroupID: m.GroupID,
		Revision: m.Revision.normalized(), Platform: m.Platform,
		APIVersion: m.APIVersion, MinRuntimeVersion: m.MinRuntimeVersion,
		Resources: m.Resources,
	}
	raw, err := json.Marshal(payload)
	if err != nil {
		return ""
	}
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

func (m DeploymentManifest) digestBytes() ([]byte, error) {
	return hex.DecodeString(m.Digest())
}

// SignDeploymentManifest menandatangani manifest dengan kunci privat
// ed25519 dan mengisi field Signature. Ini adalah helper operator:
// kunci privat tidak pernah disimpan fleet; pemanggil bertanggung
// jawab atas proteksi kunci privat di luar paket ini.
func SignDeploymentManifest(manifest *DeploymentManifest, keyID string, privateKey ed25519.PrivateKey) error {
	if manifest == nil {
		return fmt.Errorf("%w: nil deployment manifest", errs.ErrInvalidArgument)
	}
	if len(privateKey) != ed25519.PrivateKeySize {
		return fmt.Errorf("%w: ed25519 private key must be %d bytes", errs.ErrInvalidArgument, ed25519.PrivateKeySize)
	}
	if !validID(keyID) {
		return fmt.Errorf("%w: invalid deployment signature key id %q", errs.ErrInvalidArgument, keyID)
	}
	digest, err := manifest.digestBytes()
	if err != nil {
		return fmt.Errorf("%w: %w", errs.ErrInvalidSerialization, err)
	}
	signature := ed25519.Sign(privateKey, digest)
	manifest.Signature = &DeploymentSignature{
		Algorithm: "ed25519",
		KeyID:     keyID,
		Value:     hex.EncodeToString(signature),
	}
	return manifest.Validate()
}

// DeploymentSignatureVerifier memverifikasi signature manifest atas
// digest kanonisnya. Implementasi aplikasi dapat berupa registry
// TrustRoot (lihat RegistryTrustDeploymentVerifier) atau menyambung
// ke HSM/KMS melalui interface ini.
type DeploymentSignatureVerifier interface {
	VerifyDeployment(ctx context.Context, manifest DeploymentManifest) error
}

// RegistryTrustDeploymentVerifier memverifikasi signature deployment
// dengan registry.Ed25519Verifier atas registry.TrustRoot yang
// diberikan. Rotasi kunci = menambah/mengganti entri (KeyID baru);
// pencabutan kunci = menandai root Revoked atau menghapusnya, yang
// membuat signature berantai kunci itu gagal pada apply berikutnya.
type RegistryTrustDeploymentVerifier struct {
	Roots []registry.TrustRoot
}

// VerifyDeployment memeriksa signature manifest terhadap trust roots.
func (v RegistryTrustDeploymentVerifier) VerifyDeployment(ctx context.Context, manifest DeploymentManifest) error {
	if err := checkContext(ctx); err != nil {
		return err
	}
	if manifest.Signature == nil {
		return fmt.Errorf("%w: deployment signature is required", ErrInvalidDeploymentSignature)
	}
	if err := manifest.Signature.Validate(); err != nil {
		return fmt.Errorf("%w: %w", ErrInvalidDeploymentSignature, err)
	}
	digest, err := manifest.digestBytes()
	if err != nil {
		return fmt.Errorf("%w: %w", ErrInvalidDeploymentSignature, err)
	}
	signatureBytes, err := hex.DecodeString(manifest.Signature.Value)
	if err != nil {
		return fmt.Errorf("%w: %w", ErrInvalidDeploymentSignature, err)
	}
	keyID, err := registry.Ed25519Verifier{}.Verify(digest, signatureBytes, v.Roots)
	if err != nil {
		return fmt.Errorf("%w: %w", ErrInvalidDeploymentSignature, err)
	}
	if keyID != manifest.Signature.KeyID {
		return fmt.Errorf("%w: signature verified by key %q, manifest claims %q", ErrInvalidDeploymentSignature, keyID, manifest.Signature.KeyID)
	}
	return nil
}

// validDottedVersion memeriksa versi titik numerik 1..3 komponen
// (mis. "1", "1.2", "1.2.0"). Prefix "v" dan komponen non-numerik
// ditolak: pembanding versi titik (di sini dan registry) memperlakukan
// komponen non-numerik sebagai nol, yang akan diam-diam salah vonis.
func validDottedVersion(s string) bool {
	parts := strings.Split(s, ".")
	if len(parts) < 1 || len(parts) > 3 {
		return false
	}
	for _, part := range parts {
		if part == "" || len(part) > 5 {
			return false
		}
		for i := 0; i < len(part); i++ {
			if part[i] < '0' || part[i] > '9' {
				return false
			}
		}
	}
	return true
}

// compareVersion membandingkan versi titik (mayor.minor.patch) dengan
// semantik yang sama seperti registry.ResolveManifest: komponen
// non-numerik diperlakukan nol lewat parsing Sscanf, komponen hilang
// dianggap nol. Fleet membutuhkan pembanding ini untuk preflight
// MinRuntimeVersion terhadap report worker.
func compareVersion(a, b string) int {
	pa := strings.SplitN(a, ".", 3)
	pb := strings.SplitN(b, ".", 3)
	for i := 0; i < 3; i++ {
		var ai, bi int
		if i < len(pa) {
			fmt.Sscanf(pa[i], "%d", &ai)
		}
		if i < len(pb) {
			fmt.Sscanf(pb[i], "%d", &bi)
		}
		if ai < bi {
			return -1
		}
		if ai > bi {
			return 1
		}
	}
	return 0
}
