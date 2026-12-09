package polyglot_test

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/polyglot"
)

func hasReason(result polyglot.NegotiationResult, code string) bool {
	for _, reason := range result.Reasons {
		if reason == code {
			return true
		}
	}
	return false
}

func TestNegotiateCompatible(t *testing.T) {
	result, err := polyglot.Negotiate(validAdvertisement(), validHost())
	if err != nil {
		t.Fatalf("Negotiate: %v", err)
	}
	if result.Status != polyglot.NegotiationCompatible {
		t.Fatalf("status = %q, want compatible (reasons %v)", result.Status, result.Reasons)
	}
	if result.ProtocolVersion != polyglot.ProtocolVersion {
		t.Errorf("negotiated protocol = %d, want %d", result.ProtocolVersion, polyglot.ProtocolVersion)
	}
	if result.AdapterID != "rust-kernels-1" {
		t.Errorf("adapter id = %q", result.AdapterID)
	}
	if len(result.Reasons) != 0 {
		t.Errorf("compatible result must carry no reasons, got %v", result.Reasons)
	}
	if result.Fallback != polyglot.FallbackPureGo {
		t.Errorf("fallback = %q, want the host-declared pure_go", result.Fallback)
	}
}

func TestNegotiateProtocolMismatchFallsBackExplicitly(t *testing.T) {
	adv := validAdvertisement()
	adv.ProtocolVersion = polyglot.ProtocolVersion + 1
	result, err := polyglot.Negotiate(adv, validHost())
	if err != nil {
		t.Fatalf("Negotiate: %v", err)
	}
	if result.Status != polyglot.NegotiationIncompatible {
		t.Fatalf("status = %q, want incompatible", result.Status)
	}
	if !hasReason(result, polyglot.ReasonProtocolVersionMismatch) {
		t.Errorf("reasons = %v, want protocol-version-mismatch", result.Reasons)
	}
	if result.ProtocolVersion != 0 {
		t.Errorf("incompatible result must not claim a protocol version, got %d", result.ProtocolVersion)
	}
	if result.Fallback != polyglot.FallbackPureGo {
		t.Errorf("fallback = %q, want explicit pure_go", result.Fallback)
	}
}

func TestNegotiateMissingOperation(t *testing.T) {
	host := validHost()
	host.RequiredOperations = []string{"conv.f32", "matmul.f32"}
	host.Fallback = polyglot.FallbackFailClosed
	result, err := polyglot.Negotiate(validAdvertisement(), host)
	if err != nil {
		t.Fatalf("Negotiate: %v", err)
	}
	if result.Status != polyglot.NegotiationIncompatible || !hasReason(result, polyglot.ReasonMissingOperation) {
		t.Fatalf("result = %+v, want incompatible missing-operation", result)
	}
	found := false
	for _, detail := range result.Details {
		if detail == "conv.f32" {
			found = true
		}
	}
	if !found {
		t.Errorf("details %v must name the missing operation", result.Details)
	}
	if result.Fallback != polyglot.FallbackFailClosed {
		t.Errorf("fallback = %q, want fail_closed", result.Fallback)
	}
}

func TestNegotiateExperimentalOperationGating(t *testing.T) {
	host := validHost()
	host.RequiredOperations = []string{"softmax.f32"}
	result, err := polyglot.Negotiate(validAdvertisement(), host)
	if err != nil {
		t.Fatalf("Negotiate: %v", err)
	}
	if result.Status != polyglot.NegotiationIncompatible || !hasReason(result, polyglot.ReasonExperimentalNotAllowed) {
		t.Fatalf("experimental op without host opt-in must be incompatible, got %+v", result)
	}

	host.AllowExperimental = true
	result, err = polyglot.Negotiate(validAdvertisement(), host)
	if err != nil {
		t.Fatalf("Negotiate: %v", err)
	}
	if result.Status != polyglot.NegotiationCompatible {
		t.Fatalf("experimental op with host opt-in must be compatible, got %+v", result)
	}
}

func TestNegotiateRejectsGoAndInvalidAdvertisements(t *testing.T) {
	adv := validAdvertisement()
	adv.Language = polyglot.LanguageGo
	result, err := polyglot.Negotiate(adv, validHost())
	if err != nil {
		t.Fatalf("untrusted advertisement must not error the whole negotiation: %v", err)
	}
	if result.Status != polyglot.NegotiationIncompatible || !hasReason(result, polyglot.ReasonUnsupportedLanguage) {
		t.Fatalf("go advertisement must be unsupported-language, got %+v", result)
	}

	adv = validAdvertisement()
	adv.Language = "klingon"
	result, err = polyglot.Negotiate(adv, validHost())
	if err != nil {
		t.Fatalf("unknown language must not error: %v", err)
	}
	if !hasReason(result, polyglot.ReasonUnsupportedLanguage) {
		t.Fatalf("unknown language reasons = %v", result.Reasons)
	}

	adv = validAdvertisement()
	adv.Operations = []polyglot.OperationCapability{
		{Name: "softmax.f32", Level: polyglot.IntegrationExperimental},
		{Name: "matmul.f32", Level: polyglot.IntegrationOptional},
	}
	result, err = polyglot.Negotiate(adv, validHost())
	if err != nil {
		t.Fatalf("unsorted operations must not error: %v", err)
	}
	if !hasReason(result, polyglot.ReasonInvalidAdvertisement) {
		t.Fatalf("unsorted operations reasons = %v, want invalid-advertisement", result.Reasons)
	}

	adv = validAdvertisement()
	adv.Operations[0].Level = polyglot.IntegrationRequired
	result, err = polyglot.Negotiate(adv, validHost())
	if err != nil {
		t.Fatalf("required-level operation must not error: %v", err)
	}
	if !hasReason(result, polyglot.ReasonInvalidAdvertisement) {
		t.Fatalf("external operation advertised as required must be invalid, got %v", result.Reasons)
	}
}

func TestNegotiateInvalidHostIsError(t *testing.T) {
	cases := []polyglot.HostRequirements{
		{ProtocolVersions: nil, Fallback: polyglot.FallbackPureGo},
		{ProtocolVersions: []int{2, 1}, Fallback: polyglot.FallbackPureGo},
		{ProtocolVersions: []int{1}, RequiredOperations: []string{"b", "a"}, Fallback: polyglot.FallbackPureGo},
		{ProtocolVersions: []int{1}, Fallback: "retry"},
	}
	for i, host := range cases {
		if _, err := polyglot.Negotiate(validAdvertisement(), host); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Errorf("case %d: error = %v, want ErrInvalidArgument", i, err)
		}
	}
}

func TestAdvertisementCloneAndValidate(t *testing.T) {
	adv := validAdvertisement()
	if err := adv.Validate(); err != nil {
		t.Fatalf("valid advertisement rejected: %v", err)
	}
	clone := adv.Clone()
	clone.Operations[0].Name = "changed"
	if adv.Operations[0].Name == "changed" {
		t.Error("Clone must not alias Operations")
	}

	adv = validAdvertisement()
	adv.ImplementationVersion = "v1.2"
	if err := adv.Validate(); err == nil {
		t.Error("non-numeric implementation version must be rejected")
	}
	adv = validAdvertisement()
	adv.Operations = nil
	if err := adv.Validate(); err == nil {
		t.Error("advertisement without operations must be rejected")
	}
	adv = validAdvertisement()
	adv.AdapterID = "Bad ID!"
	if err := adv.Validate(); err == nil {
		t.Error("invalid adapter id must be rejected")
	}
}

type fakeSource struct {
	ads []polyglot.Advertisement
	err error
}

func (s fakeSource) Advertisements(context.Context) ([]polyglot.Advertisement, error) {
	return s.ads, s.err
}

func TestDiscoverSortsAndFlagsDuplicates(t *testing.T) {
	second := validAdvertisement()
	second.AdapterID = "rust-kernels-1"
	other := validAdvertisement()
	other.AdapterID = "aaa-rust"
	results, err := polyglot.Discover(context.Background(), fakeSource{ads: []polyglot.Advertisement{validAdvertisement(), second, other}}, validHost())
	if err != nil {
		t.Fatalf("Discover: %v", err)
	}
	if len(results) != 3 {
		t.Fatalf("results = %d, want 3", len(results))
	}
	if results[0].AdapterID != "aaa-rust" || results[1].AdapterID != "rust-kernels-1" || results[2].AdapterID != "rust-kernels-1" {
		t.Fatalf("results must be sorted by adapter id: %+v", results)
	}
	if results[1].Status != polyglot.NegotiationCompatible {
		t.Errorf("first occurrence must be compatible, got %+v", results[1])
	}
	if results[2].Status != polyglot.NegotiationIncompatible || !hasReason(results[2], polyglot.ReasonDuplicateAdapterID) {
		t.Errorf("duplicate occurrence must be incompatible/duplicate-adapter-id, got %+v", results[2])
	}
}

func TestDiscoverFailures(t *testing.T) {
	ctx := context.Background()
	if _, err := polyglot.Discover(ctx, nil, validHost()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Errorf("nil source error = %v, want ErrInvalidArgument", err)
	}
	sourceErr := errors.New("source down")
	if _, err := polyglot.Discover(ctx, fakeSource{err: sourceErr}, validHost()); !errors.Is(err, sourceErr) {
		t.Errorf("source error = %v, want wrapped source error", err)
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := polyglot.Discover(cancelled, fakeSource{}, validHost()); !errors.Is(err, context.Canceled) {
		t.Errorf("cancelled context error = %v, want context.Canceled", err)
	}
	many := make([]polyglot.Advertisement, polyglot.MaxAdvertisements+1)
	for i := range many {
		many[i] = validAdvertisement()
	}
	if _, err := polyglot.Discover(ctx, fakeSource{ads: many}, validHost()); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Errorf("oversized discovery error = %v, want ErrResourceExhausted", err)
	}
	results, err := polyglot.Discover(ctx, fakeSource{}, validHost())
	if err != nil || len(results) != 0 {
		t.Errorf("empty source = (%v, %v), want no results and no error", results, err)
	}
}

func ExampleNegotiate() {
	result, err := polyglot.Negotiate(polyglot.Advertisement{
		AdapterID:             "rust-kernels-1",
		Language:              polyglot.LanguageRust,
		ProtocolVersion:       polyglot.ProtocolVersion,
		ImplementationVersion: "1.0.0",
		Operations: []polyglot.OperationCapability{
			{Name: "matmul.f32", Level: polyglot.IntegrationOptional},
		},
	}, polyglot.HostRequirements{
		ProtocolVersions:   []int{polyglot.ProtocolVersion},
		RequiredOperations: []string{"matmul.f32"},
		Fallback:           polyglot.FallbackPureGo,
	})
	if err != nil {
		panic(err)
	}
	fmt.Println(result.Status.String(), result.Fallback.String())
	// Output:
	// compatible pure_go
}
