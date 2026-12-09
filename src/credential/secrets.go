package credential

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

func hashSecret(secret string) []byte {
	sum := sha256.Sum256([]byte(secret))
	return sum[:]
}

func unauthenticated(sentinel error, message string) error {
	return fmt.Errorf("%w: %w: %s", sentinel, errs.ErrUnauthenticated, message)
}

func checkContext(ctx context.Context) error {
	if ctx == nil {
		return fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	return ctx.Err()
}

func randomID() (string, error) {
	var buf [credentialIDRandomBytes]byte
	if _, err := rand.Read(buf[:]); err != nil {
		return "", fmt.Errorf("generate credential ID: %w", err)
	}
	return "cred-" + hex.EncodeToString(buf[:]), nil
}

func randomSecret() (string, error) {
	var buf [secretBytes]byte
	if _, err := rand.Read(buf[:]); err != nil {
		return "", fmt.Errorf("generate credential secret: %w", err)
	}
	return base64.RawURLEncoding.EncodeToString(buf[:]), nil
}
