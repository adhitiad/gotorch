package data

import (
	"fmt"
	"strings"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/errs"
)

// Batas ukuran teks untuk satu record SFT. Nilai ini sama dengan batas
// satu baris JSONLSource sehingga record yang dimuat dari JSONL tidak
// pernah ditolak hanya karena perbedaan batas antarjalur.
const maxInstructionTextBytes = 1 << 20

// instructionRecord adalah satu record SFT terurai dan tervalidasi dari
// field Sample. Skema instruction/1: instruction dan output wajib string
// non-kosong; input opsional string; system opsional string dan hanya
// bermakna pada mode template.
type instructionRecord struct {
	system      string
	instruction string
	input       string
	output      string
}

func parseInstructionRecord(sample Sample, position int, templateMode bool) (instructionRecord, error) {
	wrap := func(err error) (instructionRecord, error) {
		return instructionRecord{}, fmt.Errorf("sample %d: %w", position, err)
	}
	stringField := func(name string, required bool) (string, bool, error) {
		value, ok := sample.Value(name)
		if !ok || value == nil {
			if required {
				return "", false, fmt.Errorf("%w: missing %s field", errs.ErrInvalidArgument, name)
			}
			return "", false, nil
		}
		text, ok := value.(string)
		if !ok {
			return "", false, fmt.Errorf("%w: %s field is not string", errs.ErrInvalidArgument, name)
		}
		if !utf8.ValidString(text) {
			return "", false, fmt.Errorf("%w: %s field is not valid UTF-8", errs.ErrInvalidArgument, name)
		}
		if len(text) > maxInstructionTextBytes {
			return "", false, fmt.Errorf("%w: %s field exceeds %d bytes", errs.ErrInvalidArgument, name, maxInstructionTextBytes)
		}
		return text, true, nil
	}

	instruction, _, err := stringField("instruction", true)
	if err != nil {
		return wrap(err)
	}
	output, _, err := stringField("output", true)
	if err != nil {
		return wrap(err)
	}
	input, _, err := stringField("input", false)
	if err != nil {
		return wrap(err)
	}
	system, _, err := stringField("system", false)
	if err != nil {
		return wrap(err)
	}
	record := instructionRecord{instruction: instruction, input: input, output: output, system: system}
	if _, err := NewInstructionSample(record.instruction, record.input, record.output); err != nil {
		return wrap(err)
	}
	if strings.TrimSpace(record.system) == "" {
		record.system = ""
	} else if !templateMode {
		return wrap(fmt.Errorf("%w: system field requires template mode", errs.ErrInvalidArgument))
	}
	return record, nil
}

// renderTexts merender sepasang teks prompt dan teks lengkap. Teks prompt
// selalu merupakan prefix tekstual dari teks lengkap, termasuk prefix
// generasi asisten pada mode template, sehingga batas prompt/completion
// dapat diverifikasi pada level token (promptBoundaryIDs).
func (c *InstructionCollate) renderTexts(record instructionRecord) (string, string, error) {
	var promptText string
	if !c.templateMode {
		var sb strings.Builder
		sb.WriteString("Instruksi: ")
		sb.WriteString(record.instruction)
		if strings.TrimSpace(record.input) != "" {
			sb.WriteString("\nMasukan: ")
			sb.WriteString(record.input)
		}
		sb.WriteString("\nBalasan: ")
		promptText = sb.String()
	} else {
		messages := make([]ChatMessage, 0, 2)
		if record.system != "" {
			if c.template.SystemPrefix == "" {
				return "", "", fmt.Errorf("%w: template %q has no system prefix", errs.ErrInvalidArgument, c.template.Version)
			}
			messages = append(messages, ChatMessage{Role: "system", Content: record.system})
		}
		userContent := record.instruction
		if strings.TrimSpace(record.input) != "" {
			userContent += "\n" + record.input
		}
		messages = append(messages, ChatMessage{Role: "user", Content: userContent})
		rendered, err := c.template.Render(messages)
		if err != nil {
			return "", "", err
		}
		promptText = rendered
	}
	fullText := promptText + record.output
	if c.templateMode {
		// Sequence pelatihan berhenti tepat di token EOS template;
		// whitespace suffix template setelah EOS tidak ikut dilatih.
		fullText += c.eosToken
	}
	if len(fullText) > maxInstructionTextBytes {
		return "", "", fmt.Errorf("%w: rendered sequence exceeds %d bytes", errs.ErrInvalidArgument, maxInstructionTextBytes)
	}
	return promptText, fullText, nil
}

// promptBoundaryIDs menemukan batas prompt/completion pada encoding teks
// lengkap berdasarkan offset byte token. Kegagalan bersifat fail-closed:
// token yang melintasi batas byte prompt, token hasil encode prompt yang
// bukan prefix token dari encoding lengkap (setelah wrapper zero-width di
// akhir prompt dibuang), prompt kosong, completion kosong, atau offset
// yang tidak monoton/terbalik/keluar rentang teks semuanya menghasilkan
// error, bukan mask yang diam-diam salah.
func promptBoundaryIDs(fullEnc, promptEnc *Encoding, promptLenBytes, fullLenBytes int) (int, error) {
	if fullEnc == nil || promptEnc == nil {
		return 0, fmt.Errorf("%w: nil encoding", errs.ErrInvalidArgument)
	}
	fullIDs := fullEnc.IDs()
	fullOffsets := fullEnc.Offsets()
	promptIDs := promptEnc.IDs()
	promptOffsets := promptEnc.Offsets()
	if len(fullOffsets) != len(fullIDs) || len(promptOffsets) != len(promptIDs) {
		return 0, fmt.Errorf("%w: encoding offsets do not match ids", errs.ErrInvalidArgument)
	}
	if err := validateTokenOffsets("full", fullOffsets, int64(fullLenBytes)); err != nil {
		return 0, err
	}
	if err := validateTokenOffsets("prompt", promptOffsets, int64(promptLenBytes)); err != nil {
		return 0, err
	}
	boundary := 0
	for i, offset := range fullOffsets {
		start, end := offset[0], offset[1]
		if start < end && start < int64(promptLenBytes) && end > int64(promptLenBytes) {
			return 0, fmt.Errorf("%w: token %d straddles prompt/completion boundary", errs.ErrInvalidArgument, i)
		}
		if end <= int64(promptLenBytes) && start < int64(promptLenBytes) {
			boundary++
		}
	}
	// Tokenizer pembungkus (mis. mock [EOS] zero-width di akhir teks)
	// menambahkan token di akhir encoding prompt yang tidak ada pada
	// encoding lengkap; buang token zero-width tepat di akhir prompt.
	coreLen := len(promptIDs)
	for coreLen > 0 {
		last := promptOffsets[coreLen-1]
		if !(last[0] == last[1] && last[0] == int64(promptLenBytes)) {
			break
		}
		coreLen--
	}
	core := promptIDs[:coreLen]
	if len(core) != boundary {
		return 0, fmt.Errorf("%w: prompt encoding has %d tokens but %d end within prompt", errs.ErrInvalidArgument, len(core), boundary)
	}
	for i := 0; i < boundary; i++ {
		if core[i] != fullIDs[i] {
			return 0, fmt.Errorf("%w: prompt token %d does not match full encoding", errs.ErrInvalidArgument, i)
		}
	}
	if boundary == 0 {
		return 0, fmt.Errorf("%w: empty prompt encoding", errs.ErrInvalidArgument)
	}
	if boundary >= len(fullIDs) {
		return 0, fmt.Errorf("%w: empty completion encoding", errs.ErrInvalidArgument)
	}
	return boundary, nil
}

// validateTokenOffsets memeriksa offset token berada dalam [0, limit]
// dan monoton tidak menurun tanpa tumpang tindih (token berikutnya mulai
// paling cepat pada akhir token sebelumnya). Wrapper zero-width pada
// posisi yang sama tetap lolos.
func validateTokenOffsets(what string, offsets [][2]int64, limit int64) error {
	var prevEnd int64
	for i, offset := range offsets {
		start, end := offset[0], offset[1]
		if start < 0 || end < start || end > limit {
			return fmt.Errorf("%w: %s token %d offset [%d,%d] outside [0,%d] or reversed", errs.ErrInvalidArgument, what, i, start, end, limit)
		}
		if i > 0 && start < prevEnd {
			return fmt.Errorf("%w: %s token %d offset starts at %d before previous end %d (non-monotonic)", errs.ErrInvalidArgument, what, i, start, prevEnd)
		}
		prevEnd = end
	}
	return nil
}
