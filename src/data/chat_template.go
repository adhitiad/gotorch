package data

import (
	"fmt"
	"io"
	"sort"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// ChatMessage adalah satu pesan percakapan untuk dirender template.
// Role yang diterima: "system", "user", "assistant".
type ChatMessage struct {
	Role    string
	Content string
}

// ChatTemplate adalah template percakapan berversi: header opsional,
// prefix per peran, suffix per pesan, dan prefix prompt generasi
// opsional yang ditambahkan di akhir render. Versi wajib eksplisit agar
// prompt yang sama tidak berubah makna antarversi template.
type ChatTemplate struct {
	Version                   string
	Header                    string
	SystemPrefix              string
	UserPrefix                string
	AssistantPrefix           string
	Suffix                    string
	AssistantGenerationPrefix string
}

// Validate memeriksa template: versi wajib, dan sekurang-kurangnya satu
// prefix peran harus ada agar render tidak kosong secara ambigu.
func (t ChatTemplate) Validate() error {
	if strings.TrimSpace(t.Version) == "" {
		return fmt.Errorf("%w: chat template version is required", errs.ErrInvalidArgument)
	}
	if t.SystemPrefix == "" && t.UserPrefix == "" && t.AssistantPrefix == "" && t.Header == "" {
		return fmt.Errorf("%w: chat template %q has no prefixes or header", errs.ErrInvalidArgument, t.Version)
	}
	return nil
}

func (t ChatTemplate) prefixFor(role string) (string, error) {
	switch role {
	case "system":
		return t.SystemPrefix, nil
	case "user":
		return t.UserPrefix, nil
	case "assistant":
		return t.AssistantPrefix, nil
	default:
		return "", fmt.Errorf("%w: unknown chat role %q", errs.ErrInvalidArgument, role)
	}
}

// Render merender seluruh percakapan menjadi satu string prompt.
func (t ChatTemplate) Render(messages []ChatMessage) (string, error) {
	var sb strings.Builder
	if err := t.WriteTo(&sb, messages); err != nil {
		return "", err
	}
	return sb.String(), nil
}

// WriteTo menulis render secara inkremental ke w (header, lalu per pesan
// prefix+konten+suffix, lalu prefix generasi). Ini adalah jalur
// streaming prompt: penulis menerima lebih dari satu Write untuk
// percakapan multi-pesan.
func (t ChatTemplate) WriteTo(w io.Writer, messages []ChatMessage) error {
	if w == nil {
		return fmt.Errorf("%w: nil writer", errs.ErrInvalidArgument)
	}
	if err := t.Validate(); err != nil {
		return err
	}
	write := func(s string) error {
		if s == "" {
			return nil
		}
		_, err := io.WriteString(w, s)
		return err
	}
	if err := write(t.Header); err != nil {
		return err
	}
	for _, msg := range messages {
		prefix, err := t.prefixFor(msg.Role)
		if err != nil {
			return err
		}
		if err := write(prefix); err != nil {
			return err
		}
		if err := write(msg.Content); err != nil {
			return err
		}
		if err := write(t.Suffix); err != nil {
			return err
		}
	}
	return write(t.AssistantGenerationPrefix)
}

var (
	chatTemplateMu       sync.RWMutex
	chatTemplateRegistry = map[string]ChatTemplate{}

	builtinChatTemplates = []ChatTemplate{
		{
			Version:                   "chatml/1",
			SystemPrefix:              "<|im_start|>system\n",
			UserPrefix:                "<|im_start|>user\n",
			AssistantPrefix:           "<|im_start|>assistant\n",
			Suffix:                    "<|im_end|>\n",
			AssistantGenerationPrefix: "<|im_start|>assistant\n",
		},
		{
			Version:                   "llama3/1",
			Header:                    "<|begin_of_text|>",
			SystemPrefix:              "<|start_header_id|>system<|end_header_id|>\n",
			UserPrefix:                "<|start_header_id|>user<|end_header_id|>\n",
			AssistantPrefix:           "<|start_header_id|>assistant<|end_header_id|>\n",
			Suffix:                    "<|eot_id|>",
			AssistantGenerationPrefix: "<|start_header_id|>assistant<|end_header_id|>\n",
		},
	}
)

func init() {
	for _, tmpl := range builtinChatTemplates {
		chatTemplateRegistry[tmpl.Version] = tmpl
	}
}

// BuiltinChatTemplates mengembalikan salinan template bawaan terurut versi.
func BuiltinChatTemplates() []ChatTemplate {
	chatTemplateMu.RLock()
	defer chatTemplateMu.RUnlock()
	out := make([]ChatTemplate, 0, len(chatTemplateRegistry))
	for _, tmpl := range chatTemplateRegistry {
		out = append(out, tmpl)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Version < out[j].Version })
	return out
}

// LookupChatTemplate mencari template berdasarkan versi eksplisit.
func LookupChatTemplate(version string) (ChatTemplate, bool) {
	chatTemplateMu.RLock()
	defer chatTemplateMu.RUnlock()
	tmpl, ok := chatTemplateRegistry[version]
	return tmpl, ok
}

// RegisterChatTemplate mendaftarkan template kustom; versi duplikat
// ditolak agar makna prompt tidak berubah diam-diam.
func RegisterChatTemplate(tmpl ChatTemplate) error {
	if err := tmpl.Validate(); err != nil {
		return err
	}
	chatTemplateMu.Lock()
	defer chatTemplateMu.Unlock()
	if _, exists := chatTemplateRegistry[tmpl.Version]; exists {
		return fmt.Errorf("%w: chat template version %q already registered", errs.ErrInvalidArgument, tmpl.Version)
	}
	chatTemplateRegistry[tmpl.Version] = tmpl
	return nil
}
