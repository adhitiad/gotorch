package fleet_test

import (
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/fleet"
	"github.com/adhitiad/gotorch/src/registry"
)

func deploymentKeys(t *testing.T) (ed25519.PublicKey, ed25519.PrivateKey) {
	t.Helper()
	pub, priv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	return pub, priv
}

func validDeploymentManifest() fleet.DeploymentManifest {
	return fleet.DeploymentManifest{
		SchemaVersion: fleet.DeploymentSchemaVersion,
		ManifestID:    "deploy-1",
		ClusterID:     "cluster-a",
		GroupID:       "inference",
		Revision: fleet.Revision{
			BinaryVersion:  "v1.3.0",
			ConfigRevision: "cfg-8",
			Models:         []fleet.ModelRef{{ModelID: "chat-model", Revision: "rev-a"}},
		},
		Platform:          "linux/amd64",
		APIVersion:        fleet.SupportedDeploymentAPIVersion,
		MinRuntimeVersion: "1.0.0",
		Resources:         fleet.DeploymentResources{MinMemoryBytes: 1 << 29, MinContextLimit: 4096},
	}
}

func trustVerifier(pub ed25519.PublicKey) fleet.RegistryTrustDeploymentVerifier {
	return fleet.RegistryTrustDeploymentVerifier{Roots: []registry.TrustRoot{{
		KeyID: "ops-key-1", Algorithm: "ed25519", PublicKey: hex.EncodeToString(pub),
	}}}
}

func TestDeploymentManifestValidateAndDigest(t *testing.T) {
	manifest := validDeploymentManifest()
	if err := manifest.Validate(); err != nil {
		t.Fatal(err)
	}
	digest := manifest.Digest()
	if digest == "" {
		t.Fatal("digest kosong")
	}
	// Urutan model tidak memengaruhi digest.
	reordered := validDeploymentManifest()
	reordered.Revision.Models = []fleet.ModelRef{
		{ModelID: "embed-model", Revision: "rev-b"},
		{ModelID: "chat-model", Revision: "rev-a"},
	}
	original := validDeploymentManifest()
	original.Revision.Models = []fleet.ModelRef{
		{ModelID: "chat-model", Revision: "rev-a"},
		{ModelID: "embed-model", Revision: "rev-b"},
	}
	if reordered.Digest() != original.Digest() {
		t.Fatal("digest harus kanonis terhadap urutan model")
	}
	// Perubahan isi mengubah digest (dan dengan itu mematahkan signature).
	tampered := validDeploymentManifest()
	tampered.Revision.ConfigRevision = "cfg-9"
	if tampered.Digest() == digest {
		t.Fatal("digest tidak berubah setelah tamper")
	}
	invalid := map[string]func(*fleet.DeploymentManifest){
		"schema":   func(m *fleet.DeploymentManifest) { m.SchemaVersion = 99 },
		"platform": func(m *fleet.DeploymentManifest) { m.Platform = "linux" },
		"api":      func(m *fleet.DeploymentManifest) { m.APIVersion = 0 },
		"binary":   func(m *fleet.DeploymentManifest) { m.Revision.BinaryVersion = "" },
		"manifest": func(m *fleet.DeploymentManifest) { m.ManifestID = "Bad ID" },
	}
	for name, mutate := range invalid {
		t.Run(name, func(t *testing.T) {
			m := validDeploymentManifest()
			mutate(&m)
			if err := m.Validate(); err == nil {
				t.Fatalf("manifest mutasi %s lolos validasi", name)
			}
		})
	}
}

func TestDeploymentManifestRejectsInlineSecretConfig(t *testing.T) {
	// ConfigRevision adalah nama revisi artefak eksternal, bukan isi
	// konfigurasi: JSON inline (tempat secret akan diselundupkan)
	// harus gagal tokenisasi revisi.
	manifest := validDeploymentManifest()
	manifest.Revision.ConfigRevision = `{"api_token":"s3cr3t"}`
	if err := manifest.Validate(); err == nil {
		t.Fatal("isi konfigurasi inline harus ditolak manifest")
	}
	manifest = validDeploymentManifest()
	manifest.Revision.BinaryVersion = "v1.3.0 token=abc"
	if err := manifest.Validate(); err == nil {
		t.Fatal("binary version dengan spasi harus ditolak")
	}
}

func TestSignAndVerifyDeploymentSignature(t *testing.T) {
	ctx := context.Background()
	pub, priv := deploymentKeys(t)
	verifier := trustVerifier(pub)

	manifest := validDeploymentManifest()
	if err := fleet.SignDeploymentManifest(&manifest, "ops-key-1", priv); err != nil {
		t.Fatal(err)
	}
	if err := verifier.VerifyDeployment(ctx, manifest); err != nil {
		t.Fatalf("signature valid ditolak: %v", err)
	}

	// Tamper sesudah tanda tangan mematahkan verifikasi.
	tampered := manifest
	tampered.Revision = validDeploymentManifest().Revision
	tampered.Revision.ConfigRevision = "cfg-evil"
	if err := verifier.VerifyDeployment(ctx, tampered); !errors.Is(err, fleet.ErrInvalidDeploymentSignature) {
		t.Fatalf("tamper: err = %v", err)
	}

	// Kunci privat lain dengan KeyID sama tidak memverifikasi.
	_, otherPriv := deploymentKeys(t)
	wrongKey := validDeploymentManifest()
	if err := fleet.SignDeploymentManifest(&wrongKey, "ops-key-1", otherPriv); err != nil {
		t.Fatal(err)
	}
	if err := verifier.VerifyDeployment(ctx, wrongKey); !errors.Is(err, fleet.ErrInvalidDeploymentSignature) {
		t.Fatalf("kunci salah: err = %v", err)
	}

	// Root dicabut (Revoked) tidak memverifikasi.
	revoked := fleet.RegistryTrustDeploymentVerifier{Roots: []registry.TrustRoot{{
		KeyID: "ops-key-1", Algorithm: "ed25519", PublicKey: hex.EncodeToString(pub), Revoked: true,
	}}}
	if err := revoked.VerifyDeployment(ctx, manifest); !errors.Is(err, fleet.ErrInvalidDeploymentSignature) {
		t.Fatalf("root revoked: err = %v", err)
	}

	// Tanpa signature.
	unsigned := validDeploymentManifest()
	if err := verifier.VerifyDeployment(ctx, unsigned); !errors.Is(err, fleet.ErrInvalidDeploymentSignature) {
		t.Fatalf("tanpa signature: err = %v", err)
	}
}
