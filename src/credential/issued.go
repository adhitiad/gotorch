package credential

import (
	"encoding/json"
	"fmt"
)

// IssuedCredential adalah satu-satunya nilai yang pernah memuat
// secret. Secret ditampilkan tepat satu kali kepada pemanggil dan
// direduksi di semua format teks/JSON agar tidak pernah masuk log,
// telemetri, manifest, atau checkpoint secara tidak sengaja.
type IssuedCredential struct {
	Credential Credential
	secret     string
}

// Secret mengembalikan materi secret untuk provisioning sekali
// pakai oleh pemanggil. Nilai ini tidak pernah boleh dicatat.
func (c IssuedCredential) Secret() string { return c.secret }

// String mereduksi secret.
func (c IssuedCredential) String() string {
	return fmt.Sprintf("IssuedCredential{id:%s secret:[redacted]}", c.Credential.ID)
}

// GoString mereduksi secret untuk format %#v.
func (c IssuedCredential) GoString() string { return c.String() }

// MarshalJSON menulis metadata dengan secret direduksi. Secret
// dengan sengaja hilang pada serialisasi.
func (c IssuedCredential) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Credential Credential `json:"credential"`
		Secret     string     `json:"secret"`
	}{Credential: c.Credential, Secret: "[redacted]"})
}
