package distributed

import (
	"bytes"
	"crypto/tls"
	"crypto/x509"
	"fmt"
	"os"
	"time"
)

// TLSPolicy menentukan kebijakan keamanan transport untuk distributed worker.
type TLSPolicy uint8

const (
	// TLSPolicyDisabled berarti TLS tidak digunakan (hanya untuk testing lokal).
	TLSPolicyDisabled TLSPolicy = iota
	// TLSPolicyOptional berarti TLS digunakan jika tersedia, tetapi tidak wajib.
	TLSPolicyOptional
	// TLSPolicyRequired berarti TLS wajib untuk semua koneksi remote.
	TLSPolicyRequired
)

// TLSConfig adalah konfigurasi keamanan transport untuk distributed worker.
type TLSConfig struct {
	// Policy adalah kebijakan TLS yang digunakan.
	Policy TLSPolicy
	// CertFile adalah path ke file sertifikat publik (PEM).
	CertFile string
	// KeyFile adalah path ke file kunci privat (PEM).
	KeyFile string
	// CAFile adalah path ke file CA bundle (PEM) untuk verifikasi peer.
	CAFile string
	// MinVersion adalah versi TLS minimum yang diterima.
	MinVersion uint16
	// MaxVersion adalah versi TLS maksimum yang diterima.
	MaxVersion uint16
	// InsecureSkipVerify menonaktifkan verifikasi sertifikat (hanya untuk testing).
	InsecureSkipVerify bool
	// ClientAuth menentukan apakah server meminta dan memverifikasi sertifikat klien.
	ClientAuth tls.ClientAuthType
}

// DefaultTLSConfig mengembalikan konfigurasi TLS default (non-aktif).
func DefaultTLSConfig() TLSConfig {
	return TLSConfig{
		Policy:     TLSPolicyDisabled,
		MinVersion: tls.VersionTLS12,
		MaxVersion: tls.VersionTLS13,
		ClientAuth: tls.NoClientCert,
	}
}

// LoadTLSConfigFromFiles memuat konfigurasi TLS dari file-file yang diberikan.
func LoadTLSConfigFromFiles(certFile, keyFile, caFile string) (TLSConfig, error) {
	config := TLSConfig{
		Policy:     TLSPolicyRequired,
		CertFile:   certFile,
		KeyFile:    keyFile,
		CAFile:     caFile,
		MinVersion: tls.VersionTLS12,
		MaxVersion: tls.VersionTLS13,
		ClientAuth: tls.RequireAndVerifyClientCert,
	}

	// Validasi bahwa file-file dapat dibaca.
	if certFile != "" {
		if _, err := os.ReadFile(certFile); err != nil {
			return TLSConfig{}, fmt.Errorf("read cert file: %w", err)
		}
	}
	if keyFile != "" {
		if _, err := os.ReadFile(keyFile); err != nil {
			return TLSConfig{}, fmt.Errorf("read key file: %w", err)
		}
	}
	if caFile != "" {
		if _, err := os.ReadFile(caFile); err != nil {
			return TLSConfig{}, fmt.Errorf("read CA file: %w", err)
		}
	}

	return config, nil
}

// BuildTLSConfig membangun *tls.Config dari TLSConfig.
func (tc TLSConfig) BuildTLSConfig() (*tls.Config, error) {
	if tc.Policy == TLSPolicyDisabled {
		return nil, nil
	}
	if (tc.CertFile == "") != (tc.KeyFile == "") {
		return nil, fmt.Errorf("tls certificate and key must be provided together")
	}

	minVersion := tc.MinVersion
	if minVersion == 0 {
		minVersion = tls.VersionTLS12
	}
	if tc.MaxVersion != 0 && tc.MaxVersion < minVersion {
		return nil, fmt.Errorf("tls max version %x is lower than min version %x", tc.MaxVersion, minVersion)
	}

	tlsConfig := &tls.Config{
		MinVersion:         minVersion,
		MaxVersion:         tc.MaxVersion,
		InsecureSkipVerify: tc.InsecureSkipVerify,
		ClientAuth:         tc.ClientAuth,
	}

	if tc.CertFile != "" && tc.KeyFile != "" {
		cert, err := tls.LoadX509KeyPair(tc.CertFile, tc.KeyFile)
		if err != nil {
			return nil, fmt.Errorf("load X509 key pair: %w", err)
		}
		tlsConfig.Certificates = []tls.Certificate{cert}
	}

	if tc.CAFile != "" {
		caCert, err := os.ReadFile(tc.CAFile)
		if err != nil {
			return nil, fmt.Errorf("read CA file: %w", err)
		}
		caPool := x509.NewCertPool()
		if !caPool.AppendCertsFromPEM(caCert) {
			return nil, fmt.Errorf("failed to append CA certificates from %q", tc.CAFile)
		}
		tlsConfig.RootCAs = caPool
		if tc.ClientAuth != tls.NoClientCert {
			tlsConfig.ClientCAs = caPool
		}
	}

	return tlsConfig, nil
}

// TLSCertificateInfo adalah informasi sertifikat TLS yang diekstrak.
type TLSCertificateInfo struct {
	Subject   string
	Issuer    string
	NotBefore time.Time
	NotAfter  time.Time
	Serial    string
}

// ExtractCertificateInfo mengekstrak informasi sertifikat dari file PEM.
func ExtractCertificateInfo(certFile string) (*TLSCertificateInfo, error) {
	certPEM, err := os.ReadFile(certFile)
	if err != nil {
		return nil, fmt.Errorf("read certificate file: %w", err)
	}

	block, _ := pemDecode(certPEM)
	if block == nil {
		return nil, fmt.Errorf("failed to parse certificate PEM")
	}

	cert, err := x509.ParseCertificate(block.Bytes)
	if err != nil {
		return nil, fmt.Errorf("parse certificate: %w", err)
	}

	return &TLSCertificateInfo{
		Subject:   cert.Subject.String(),
		Issuer:    cert.Issuer.String(),
		NotBefore: cert.NotBefore,
		NotAfter:  cert.NotAfter,
		Serial:    cert.SerialNumber.String(),
	}, nil
}

// pemDecode adalah pemandu sederhana untuk PEM block pertama dari data.
func pemDecode(data []byte) (*pemBlock, []byte) {
	// Implementasi sederhana tanpa mengimpor encoding/pem untuk menghindari dependencies tambahan.
	start := 0
	for start < len(data) {
		if data[start] == '-' && start+11 < len(data) && string(data[start:start+11]) == "-----BEGIN " {
			end := start + 11
			for end < len(data) && data[end] != '-' {
				end++
			}
			if end+7 <= len(data) && string(data[end:end+7]) == "-----END " {
				endTypeEnd := end + 7
				for endTypeEnd < len(data) && data[endTypeEnd] != '-' {
					endTypeEnd++
				}
				if endTypeEnd+5 <= len(data) && bytes.Equal(data[endTypeEnd:endTypeEnd+5], []byte("-----")) {
					blockData := data[start : endTypeEnd+5]
					remainder := data[endTypeEnd+5:]
					return &pemBlock{
						Type:  string(data[start+11 : end]),
						Bytes: blockData[start+12 : end-1],
					}, remainder
				}
			}
		}
		start++
	}
	return nil, data
}

type pemBlock struct {
	Type  string
	Bytes []byte
}

// VerifyCertificateChain memverifikasi rantai sertifikat terhadap CA yang diberikan.
func VerifyCertificateChain(certPEM []byte, caPEM []byte) error {
	certBlock, _ := pemDecode(certPEM)
	if certBlock == nil {
		return fmt.Errorf("failed to parse certificate PEM")
	}

	caBlock, _ := pemDecode(caPEM)
	if caBlock == nil {
		return fmt.Errorf("failed to parse CA PEM")
	}

	cert, err := x509.ParseCertificate(certBlock.Bytes)
	if err != nil {
		return fmt.Errorf("parse certificate: %w", err)
	}

	caPool := x509.NewCertPool()
	if !caPool.AppendCertsFromPEM(caBlock.Bytes) {
		return fmt.Errorf("failed to append CA certificate to pool")
	}

	opts := x509.VerifyOptions{
		Roots:     caPool,
		KeyUsages: []x509.ExtKeyUsage{x509.ExtKeyUsageClientAuth, x509.ExtKeyUsageServerAuth},
	}

	if _, err := cert.Verify(opts); err != nil {
		return fmt.Errorf("certificate verification: %w", err)
	}

	return nil
}

// SecureTransportConfig adalah konfigurasi lengkap untuk transport aman.
type SecureTransportConfig struct {
	TLS  TLSConfig
	Auth Authenticator
	// MaxConns adalah jumlah koneksi simultan maksimum.
	MaxConns int
	// IdleTimeout adalah waktu sebelum koneksi idle ditutup.
	IdleTimeout time.Duration
}

// DefaultSecureTransportConfig mengembalikan konfigurasi transport aman default.
func DefaultSecureTransportConfig() SecureTransportConfig {
	return SecureTransportConfig{
		TLS:         DefaultTLSConfig(),
		Auth:        NoopAuthenticator{},
		MaxConns:    100,
		IdleTimeout: 5 * time.Minute,
	}
}

// IsTLSEnabled melaporkan apakah TLS diaktifkan dalam konfigurasi.
func (tc TLSConfig) IsTLSEnabled() bool {
	return tc.Policy != TLSPolicyDisabled
}

// IsTLSRequired melaporkan apakah TLS wajib (bukan opsional).
func (tc TLSConfig) IsTLSRequired() bool {
	return tc.Policy == TLSPolicyRequired
}
