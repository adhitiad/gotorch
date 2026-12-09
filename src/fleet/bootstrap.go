package fleet

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/url"

	"github.com/adhitiad/gotorch/src/errs"
)

// BootstrapSchemaVersion adalah versi skema konfigurasi bootstrap worker.
const BootstrapSchemaVersion = 1

// maxBootstrapConfigBytes membatasi ukuran konfigurasi bootstrap yang
// di-parse. Konfigurasi bootstrap adalah dokumen kecil yang dimuat dari
// file/lingkungan milik aplikasi; batas ini menolak payload tak wajar
// sebelum alokasi parse lanjutan.
const maxBootstrapConfigBytes = 8 << 10

// BootstrapConfig adalah konfigurasi minimum yang dibawa proses worker
// saat pertama kali bergabung ke fleet. Konfigurasi ini sengaja TIDAK
// memuat secret: secret bootstrap disajikan terpisah lewat jalur
// terautentikasi milik aplikasi (lihat EnrollmentService.Enroll) dan
// tidak pernah ditulis fleet ke disk, log, atau record.
//
// Fleet hanya mendefinisikan bentuk dan validasinya. Membaca file,
// variabel lingkungan, atau menyerahkan config ke proses adalah urusan
// aplikasi/lapisan transport di atas paket ini.
type BootstrapConfig struct {
	SchemaVersion      int    `json:"schema_version"`
	ClusterID          string `json:"cluster_id"`
	GroupID            string `json:"group_id"`
	InstanceID         string `json:"instance_id"`
	TrustDomain        string `json:"trust_domain"`
	EnrollmentEndpoint string `json:"enrollment_endpoint,omitempty"`
	ExpectedGeneration uint64 `json:"expected_generation,omitempty"`
}

// validTrustDomain memeriksa token trust domain. Bentuknya sama dengan
// ID fleet (label DNS-like): huruf kecil, digit, titik, garis bawah,
// strip, 1..128 byte. Pemetaan trust domain ke tenant adalah milik
// EnrollmentServiceOptions, bukan milik config, agar config tidak dapat
// mengklaim tenant secara sepihak.
func validTrustDomain(s string) bool {
	return validID(s)
}

// Validate memeriksa invarian konfigurasi bootstrap.
func (c BootstrapConfig) Validate() error {
	if c.SchemaVersion != BootstrapSchemaVersion {
		return fmt.Errorf("%w: unsupported bootstrap schema version %d", errs.ErrUnsupportedSerializationVersion, c.SchemaVersion)
	}
	if !validID(c.ClusterID) {
		return fmt.Errorf("%w: invalid cluster id %q", errs.ErrInvalidArgument, c.ClusterID)
	}
	if !validID(c.GroupID) {
		return fmt.Errorf("%w: invalid group id %q", errs.ErrInvalidArgument, c.GroupID)
	}
	if !validID(c.InstanceID) {
		return fmt.Errorf("%w: invalid instance id %q", errs.ErrInvalidArgument, c.InstanceID)
	}
	if !validTrustDomain(c.TrustDomain) {
		return fmt.Errorf("%w: invalid trust domain %q", errs.ErrInvalidArgument, c.TrustDomain)
	}
	if c.EnrollmentEndpoint != "" {
		parsed, err := url.Parse(c.EnrollmentEndpoint)
		if err != nil || parsed.Host == "" || (parsed.Scheme != "http" && parsed.Scheme != "https") {
			return fmt.Errorf("%w: invalid enrollment endpoint %q", errs.ErrInvalidArgument, c.EnrollmentEndpoint)
		}
		if parsed.User != nil {
			return fmt.Errorf("%w: enrollment endpoint must not embed credentials", errs.ErrInvalidArgument)
		}
		if parsed.Fragment != "" {
			return fmt.Errorf("%w: enrollment endpoint must not contain a fragment", errs.ErrInvalidArgument)
		}
	}
	return nil
}

// ParseBootstrapConfig menguraikan JSON konfigurasi bootstrap dengan
// batas ukuran, penolakan field tak dikenal, dan penolakan data sisa
// sesudah dokumen JSON pertama. Fungsi ini tidak menyentuh filesystem.
func ParseBootstrapConfig(data []byte) (BootstrapConfig, error) {
	if len(data) == 0 {
		return BootstrapConfig{}, fmt.Errorf("%w: empty bootstrap config", errs.ErrInvalidArgument)
	}
	if len(data) > maxBootstrapConfigBytes {
		return BootstrapConfig{}, fmt.Errorf("%w: bootstrap config %d bytes exceeds limit %d", errs.ErrResourceExhausted, len(data), maxBootstrapConfigBytes)
	}
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	var config BootstrapConfig
	if err := decoder.Decode(&config); err != nil {
		return BootstrapConfig{}, fmt.Errorf("%w: %w", errs.ErrInvalidSerialization, err)
	}
	var extra any
	if err := decoder.Decode(&extra); err != io.EOF {
		if err == nil {
			return BootstrapConfig{}, fmt.Errorf("%w: trailing data after bootstrap config", errs.ErrInvalidSerialization)
		}
		return BootstrapConfig{}, fmt.Errorf("%w: %w", errs.ErrInvalidSerialization, err)
	}
	if err := config.Validate(); err != nil {
		return BootstrapConfig{}, err
	}
	return config, nil
}
