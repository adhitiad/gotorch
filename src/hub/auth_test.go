package hub

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestAuthMaterialValidation(t *testing.T) {
	if _, err := NewAuthMaterial("Bearer", ""); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("empty token error = %v", err)
	}
	if _, err := NewAuthMaterial("Bearer", "abc\ndef"); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("newline token error = %v", err)
	}
	if _, err := NewAuthMaterial("Bearer", "abc def"); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("whitespace token error = %v", err)
	}
	if _, err := NewAuthMaterial("Bearer", strings.Repeat("a", maxTokenBytes+1)); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("oversized token error = %v", err)
	}
	if _, err := NewAuthMaterial("Bea rer", "token"); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("invalid scheme error = %v", err)
	}
	material, err := NewAuthMaterial("", "token")
	if err != nil {
		t.Fatalf("default scheme: %v", err)
	}
	if name, value := material.Header(); name != "Authorization" || value != "Bearer token" {
		t.Fatalf("header = %q %q", name, value)
	}
}

func TestAuthMaterialRedactsFormatting(t *testing.T) {
	material, err := NewAuthMaterial("Bearer", "super-secret")
	if err != nil {
		t.Fatalf("NewAuthMaterial: %v", err)
	}
	for _, rendered := range []string{
		fmt.Sprint(material),
		fmt.Sprintf("%v", material),
		fmt.Sprintf("%#v", material),
		material.String(),
	} {
		if strings.Contains(rendered, "super-secret") {
			t.Fatalf("formatted auth material leaked the token: %q", rendered)
		}
	}
	if empty := (AuthMaterial{}); empty.String() != "AuthMaterial{none}" {
		t.Fatalf("empty material string = %q", empty.String())
	}
}

type tokenFunc func(context.Context) (string, error)

func (f tokenFunc) Token(ctx context.Context) (string, error) { return f(ctx) }

func TestTokenAdapterRedactsProviderError(t *testing.T) {
	adapter := TokenAdapter{Provider: tokenFunc(func(context.Context) (string, error) {
		return "leaked-token", errors.New("refresh failed for leaked-token")
	})}
	_, err := adapter.Authorize(context.Background(), newHubTestRef("r1"))
	if err == nil {
		t.Fatal("provider error was hidden")
	}
	if strings.Contains(err.Error(), "leaked-token") {
		t.Fatalf("adapter error leaked the token: %v", err)
	}
	if !strings.Contains(err.Error(), "[redacted]") {
		t.Fatalf("adapter error was not redacted: %v", err)
	}

	good := TokenAdapter{Provider: tokenFunc(func(context.Context) (string, error) { return "ok-token", nil })}
	material, err := good.Authorize(context.Background(), newHubTestRef("r1"))
	if err != nil {
		t.Fatalf("good token: %v", err)
	}
	if _, value := material.Header(); value != "Bearer ok-token" {
		t.Fatalf("good header = %q", value)
	}
}

func TestTokenAdapterRequiresProviderAndPinnedRef(t *testing.T) {
	if _, err := (TokenAdapter{}).Authorize(context.Background(), newHubTestRef("r1")); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil provider error = %v", err)
	}
	adapter := TokenAdapter{Provider: tokenFunc(func(context.Context) (string, error) { return "t", nil })}
	if _, err := adapter.Authorize(context.Background(), ArtifactRef{Provider: "p", Model: "m", Revision: "latest"}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("mutable revision error = %v", err)
	}
	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
	if _, err := adapter.Authorize(nil, newHubTestRef("r1")); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil context error = %v", err)
	}
}
