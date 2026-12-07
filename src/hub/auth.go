package hub

import (
	"context"
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// AuthAdapter menyediakan kredensial untuk satu permintaan artifact.
// Autentikasi hanya masuk melalui adapter eksplisit seperti ini; core tidak
// membaca variabel lingkungan, file kredensial, atau konfigurasi vendor.
// Implementasi harus menjaga materi rahasia tetap privat dan tidak boleh
// menyalinnya ke error atau log.
type AuthAdapter interface {
	// Authorize mengembalikan materi kredensial untuk ref. Zero value
	// (AuthMaterial{}) berarti tanpa kredensial.
	Authorize(ctx context.Context, ref ArtifactRef) (AuthMaterial, error)
}

// AuthMaterial membawa kredensial header secara privat. Field-nya tidak
// diekspor; String/GoString selalu meredaksi sehingga fmt tidak pernah
// mencetak token.
type AuthMaterial struct {
	scheme string
	token  string
}

// NewAuthMaterial memvalidasi dan menyimpan kredensial header. Scheme harus
// identifier sederhana dan token tidak boleh kosong, terlalu panjang, atau
// memuat karakter kontrol (mencegah header injection).
func NewAuthMaterial(scheme, token string) (AuthMaterial, error) {
	scheme = strings.TrimSpace(scheme)
	if scheme == "" {
		scheme = "Bearer"
	}
	if !validAuthScheme(scheme) {
		return AuthMaterial{}, fmt.Errorf("%w: auth scheme %q is invalid", errs.ErrInvalidArgument, scheme)
	}
	if err := validateToken(token); err != nil {
		return AuthMaterial{}, err
	}
	return AuthMaterial{scheme: scheme, token: token}, nil
}

// Empty melaporkan apakah materi tidak membawa kredensial.
func (m AuthMaterial) Empty() bool { return m.token == "" }

// Header mengembalikan pasangan nama-nilai header untuk transport adapter.
// Nilai mengandung rahasia dan hanya boleh diteruskan ke transport, tidak
// dicetak.
func (m AuthMaterial) Header() (name string, value string) {
	if m.Empty() {
		return "", ""
	}
	return "Authorization", m.scheme + " " + m.token
}

// String meredaksi seluruh materi.
func (m AuthMaterial) String() string {
	if m.Empty() {
		return "AuthMaterial{none}"
	}
	return "AuthMaterial{scheme:" + m.scheme + " token:[redacted]}"
}

// GoString meredaksi seluruh materi untuk format %#v.
func (m AuthMaterial) GoString() string { return m.String() }

// TokenAdapter membungkus TokenProvider menjadi AuthAdapter eksplisit.
type TokenAdapter struct {
	Provider TokenProvider
	Scheme   string
}

// Authorize mengambil token dari provider lalu memvalidasinya.
func (a TokenAdapter) Authorize(ctx context.Context, ref ArtifactRef) (AuthMaterial, error) {
	if a.Provider == nil {
		return AuthMaterial{}, fmt.Errorf("%w: token provider is required", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return AuthMaterial{}, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ref.Validate(); err != nil {
		return AuthMaterial{}, err
	}
	token, err := a.Provider.Token(ctx)
	if err != nil {
		// Token mungkin muncul dalam error provider; core tidak menerima
		// kebocoran itu ke pemanggil.
		return AuthMaterial{}, fmt.Errorf("token provider: %w", redactToken(err, token))
	}
	return NewAuthMaterial(a.Scheme, token)
}

func validAuthScheme(scheme string) bool {
	if scheme == "" || len(scheme) > 32 {
		return false
	}
	for i := 0; i < len(scheme); i++ {
		c := scheme[i]
		if !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.') {
			return false
		}
	}
	return true
}

// maxTokenBytes membatasi materi kredensial yang diterima.
const maxTokenBytes = 4096

func validateToken(token string) error {
	if token == "" {
		return fmt.Errorf("%w: auth token is empty", errs.ErrInvalidArgument)
	}
	if len(token) > maxTokenBytes {
		return fmt.Errorf("%w: auth token exceeds %d bytes", errs.ErrInvalidArgument, maxTokenBytes)
	}
	for _, r := range token {
		if r < 0x21 || r == 0x7f {
			return fmt.Errorf("%w: auth token contains control or whitespace characters", errs.ErrInvalidArgument)
		}
	}
	return nil
}

// redactToken mengganti kemunculan token di pesan error dengan "[redacted]".
func redactToken(err error, token string) error {
	if err == nil || token == "" {
		return err
	}
	message := strings.ReplaceAll(err.Error(), token, "[redacted]")
	return fmt.Errorf("%s", message)
}
