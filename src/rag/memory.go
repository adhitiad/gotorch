package rag

import (
	"fmt"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// Message adalah satu giliran percakapan dalam ConversationMemory.
type Message struct {
	Role string
	Text string
}

// ConversationMemory adalah memori percakapan terbatas untuk chain:
// hanya menyimpan giliran terakhir hingga batas jumlah pesan dan byte.
// Ia sengaja terpisah dari run-state workflow (yang tidak menyimpan
// prompt history) dan dari long-term memory aplikasi.
type ConversationMemory struct {
	mu          sync.Mutex
	maxMessages int
	maxBytes    int
	messages    []Message
	bytes       int
}

// NewConversationMemory membuat memori dengan batas eksplisit; nilai
// non-positif memakai default 20 pesan / 64 KiB.
func NewConversationMemory(maxMessages, maxBytes int) (*ConversationMemory, error) {
	if maxMessages < 0 || maxBytes < 0 {
		return nil, fmt.Errorf("%w: conversation memory limits must be non-negative", errs.ErrInvalidArgument)
	}
	if maxMessages == 0 {
		maxMessages = 20
	}
	if maxBytes == 0 {
		maxBytes = 64 << 10
	}
	return &ConversationMemory{maxMessages: maxMessages, maxBytes: maxBytes}, nil
}

// Add menambahkan satu giliran dan memangkas giliran tertua sampai batas
// jumlah pesan dan byte terpenuhi.
func (m *ConversationMemory) Add(role, text string) error {
	if m == nil {
		return errs.ErrInvalidArgument
	}
	switch role {
	case "user", "assistant", "system":
	default:
		return fmt.Errorf("%w: invalid conversation role %q", errs.ErrInvalidArgument, role)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.messages = append(m.messages, Message{Role: role, Text: text})
	m.bytes += len(text)
	for len(m.messages) > m.maxMessages || m.bytes > m.maxBytes {
		m.bytes -= len(m.messages[0].Text)
		m.messages = m.messages[1:]
	}
	return nil
}

// History mengembalikan salinan giliran yang tersimpan.
func (m *ConversationMemory) History() []Message {
	if m == nil {
		return nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	return append([]Message(nil), m.messages...)
}

// String memformat history sebagai baris "role: text" untuk variabel
// prompt history.
func (m *ConversationMemory) String() string {
	if m == nil {
		return ""
	}
	history := m.History()
	lines := make([]string, len(history))
	for i, msg := range history {
		lines[i] = msg.Role + ": " + msg.Text
	}
	return strings.Join(lines, "\n")
}

// Reset menghapus seluruh percakapan yang tersimpan.
func (m *ConversationMemory) Reset() {
	if m == nil {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.messages = nil
	m.bytes = 0
}
