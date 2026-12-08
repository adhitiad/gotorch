package rag

import (
	"errors"
	"strings"
	"testing"
)

func TestChainEventSafeDescriptionRedactsErrorText(t *testing.T) {
	const secret = "PROMPT-SECRET-FROM-MODEL-ERROR"
	event := ChainEvent{Phase: ChainEventError, Hits: 3, Err: errors.New(secret)}
	desc := event.SafeDescription()
	if strings.Contains(desc, secret) {
		t.Fatalf("SafeDescription membocorkan teks error: %q", desc)
	}
	if !strings.Contains(desc, "phase=error") || !strings.Contains(desc, "hits=3") || !strings.Contains(desc, "has_error=true") {
		t.Fatalf("desc=%q", desc)
	}
	ok := ChainEvent{Phase: ChainEventDone, Hits: 1}
	if got := ok.SafeDescription(); !strings.Contains(got, "has_error=false") {
		t.Fatalf("desc=%q", got)
	}
}
