package distributed

import (
	"os"
	"strings"
	"testing"
)

func TestExtractCertificateInfoAndVerifyChain(t *testing.T) {
	pki := writeMutualTLSCerts(t)

	info, err := ExtractCertificateInfo(pki.certFile)
	if err != nil {
		t.Fatalf("ExtractCertificateInfo: %v", err)
	}
	if !strings.Contains(info.Subject, "gotorch-worker") {
		t.Fatalf("Subject = %q, want mengandung gotorch-worker", info.Subject)
	}
	if info.Issuer == "" || info.Serial == "" {
		t.Fatalf("info tidak lengkap: %+v", info)
	}

	certPEM, err := os.ReadFile(pki.certFile)
	if err != nil {
		t.Fatalf("read cert: %v", err)
	}
	caPEM, err := os.ReadFile(pki.caFile)
	if err != nil {
		t.Fatalf("read ca: %v", err)
	}
	if err := VerifyCertificateChain(certPEM, caPEM); err != nil {
		t.Fatalf("VerifyCertificateChain dengan CA benar: %v", err)
	}

	other := writeMutualTLSCerts(t)
	otherCA, err := os.ReadFile(other.caFile)
	if err != nil {
		t.Fatalf("read other ca: %v", err)
	}
	if err := VerifyCertificateChain(certPEM, otherCA); err == nil {
		t.Fatal("VerifyCertificateChain dengan CA asing harus gagal")
	}
}

func TestLoadTLSConfigFromFilesRoundTrip(t *testing.T) {
	pki := writeMutualTLSCerts(t)
	cfg, err := LoadTLSConfigFromFiles(pki.certFile, pki.keyFile, pki.caFile)
	if err != nil {
		t.Fatalf("LoadTLSConfigFromFiles: %v", err)
	}
	if cfg.Policy != TLSPolicyRequired || !cfg.IsTLSRequired() {
		t.Fatalf("Policy = %v, want Required", cfg.Policy)
	}
	built, err := cfg.BuildTLSConfig()
	if err != nil {
		t.Fatalf("BuildTLSConfig: %v", err)
	}
	if built.ClientCAs == nil {
		t.Fatal("built config harus menetapkan ClientCAs untuk mTLS")
	}
}
