package data

import (
	"fmt"
	"strings"
	"testing"
)

func TestChatTemplates(t *testing.T) {
	tmpl, ok := LookupChatTemplate("chatml/1")
	if !ok {
		t.Fatal("chatml/1 builtin missing")
	}
	messages := []ChatMessage{
		{Role: "system", Content: "You are helpful."},
		{Role: "user", Content: "Hi"},
		{Role: "assistant", Content: "Hello!"},
		{Role: "user", Content: "Bye"},
	}
	rendered, err := tmpl.Render(messages)
	if err != nil {
		t.Fatalf("Render: %v", err)
	}
	want := "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello!<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n"
	if rendered != want {
		t.Fatalf("chatml render:\ngot  %q\nwant %q", rendered, want)
	}
	// Streaming: penulis menerima banyak Write dan hasilnya identik.
	cw := &countingWriter{}
	if err := tmpl.WriteTo(cw, messages); err != nil {
		t.Fatalf("WriteTo: %v", err)
	}
	if cw.buf.String() != rendered {
		t.Fatal("streamed render differs from Render")
	}
	if cw.writes < 2*len(messages) {
		t.Fatalf("streaming writes = %d, want incremental writes per piece", cw.writes)
	}
	// Role tak dikenal dan versi kosong ditolak.
	if _, err := tmpl.Render([]ChatMessage{{Role: "tool", Content: "x"}}); err == nil {
		t.Fatal("unknown role must be rejected")
	}
	var empty ChatTemplate
	if _, err := empty.Render(messages); err == nil {
		t.Fatal("template without version must be rejected")
	}
	// Registrasi duplikat ditolak; kustom sekali berhasil.
	custom := ChatTemplate{Version: fmt.Sprintf("test-t63/%d", chatTemplateSeq.Add(1)), UserPrefix: "U:", AssistantPrefix: "A:", Suffix: "\n"}
	if err := RegisterChatTemplate(custom); err != nil {
		t.Fatalf("RegisterChatTemplate: %v", err)
	}
	if err := RegisterChatTemplate(custom); err == nil {
		t.Fatal("duplicate chat template version must be rejected")
	}
	// Llama3 builtin memiliki header begin_of_text.
	llama, ok := LookupChatTemplate("llama3/1")
	if !ok {
		t.Fatal("llama3/1 builtin missing")
	}
	llamaRendered, err := llama.Render([]ChatMessage{{Role: "user", Content: "Hi"}})
	if err != nil || !strings.HasPrefix(llamaRendered, "<|begin_of_text|>") {
		t.Fatalf("llama3 render = %q err=%v", llamaRendered, err)
	}
}
