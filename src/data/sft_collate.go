package data

import (
	"context"
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// InstructionSchemaVersion adalah versi skema record instruksi SFT yang
// diterima InstructionCollate: field wajib "instruction" dan "output"
// (string non-kosong), field opsional "input" (string, default kosong)
// dan "system" (string, hanya mode template).
const InstructionSchemaVersion = "instruction/1"

// LabelIgnoreIndex adalah nilai label untuk posisi yang tidak dilatih:
// semua token prompt dan semua posisi padding. Label yang dihasilkan
// collate sejajar posisi dengan input_ids; pergeseran kausal (logit pada
// posisi t-1 melatih label t) adalah tanggung jawab loss di trainer.
const LabelIgnoreIndex int64 = -100

// maxInstructionSequenceLen membatasi maxLen konfigurasi agar konfigurasi
// yang keliru tidak meminta alokasi padding raksasa.
const maxInstructionSequenceLen = 1 << 20

// InstructionCollate adalah collator untuk data instruksi (SFT).
// Mengencode teks prompt dan teks lengkap, memverifikasi batas
// prompt/completion pada level token, lalu menghasilkan Batch per sampel
// dengan field "input_ids", "labels" (sejajar posisi, LabelIgnoreIndex
// untuk prompt dan padding), "loss_mask" (kompatibilitas: true tepat pada
// posisi berlabel), "attention_mask" (1 token nyata, 0 padding),
// "prompt_len", dan "indices".
//
// Dua mode rendering didukung. Mode legacy (Template nol) memakai format
// teks tetap InstructionSample.SampleText. Mode template memakai
// ChatTemplate berversi yang dirender sebagai pesan system/opsional dan
// user, diikuti output dan token EOS template; sequence berhenti tepat
// di EOS. Pada kedua mode, sequence yang melewati MaxLen ditolak, bukan
// dipotong: memotong dapat menghilangkan completion atau EOS secara
// diam-diam. Nilai Truncate tetap divalidasi, tetapi saat ini hanya
// berperan sebagai dokumentasi kebijakan yang dipilih pemanggil; tidak
// ada truncation yang dilakukan collate SFT.
type InstructionCollate struct {
	tokenizer         Tokenizer
	maxLen            int
	truncate          TruncationPolicy
	template          ChatTemplate
	templateMode      bool
	tokenizerRevision string
	startToken        string
	eosToken          string
	padToken          string
	startTokenID      int64
	eosTokenID        int64
	padTokenID        int64
}

// InstructionCollateConfig mengonfigurasi InstructionCollate. MaxLen dan
// Truncate mengikuti konstruktor legacy. Field template mengaktifkan mode
// template bila Version tidak kosong; dalam mode itu TokenizerRevision,
// StartToken, EOSToken, dan PadToken wajib eksplisit dan harus terdaftar
// sebagai special token pada tokenizer.
type InstructionCollateConfig struct {
	MaxLen            int
	Truncate          TruncationPolicy
	Template          ChatTemplate
	TokenizerRevision string
	StartToken        string
	EOSToken          string
	PadToken          string
}

// NewInstructionCollate membentuk collator SFT mode legacy. tokenizer
// harus non-nil, maxLen harus positif, dan truncate harus valid.
func NewInstructionCollate(tokenizer Tokenizer, maxLen int, truncate TruncationPolicy) (*InstructionCollate, error) {
	return NewInstructionCollateWithConfig(tokenizer, InstructionCollateConfig{MaxLen: maxLen, Truncate: truncate})
}

// NewInstructionCollateWithConfig membentuk collator dari konfigurasi
// eksplisit. Mode template menolak konfigurasi sebagian (revisi kosong,
// token special tidak terdaftar, suffix template tidak diawali EOS,
// prefix generasi/prefix user kosong) pada saat konstruksi.
func NewInstructionCollateWithConfig(tokenizer Tokenizer, cfg InstructionCollateConfig) (*InstructionCollate, error) {
	if isNil(tokenizer) {
		return nil, fmt.Errorf("%w: nil tokenizer", errs.ErrInvalidState)
	}
	if cfg.MaxLen <= 0 {
		return nil, fmt.Errorf("%w: max length must be positive, got %d", errs.ErrInvalidArgument, cfg.MaxLen)
	}
	if cfg.MaxLen > maxInstructionSequenceLen {
		return nil, fmt.Errorf("%w: max length %d exceeds limit %d", errs.ErrInvalidArgument, cfg.MaxLen, maxInstructionSequenceLen)
	}
	if !cfg.Truncate.IsValid() {
		return nil, fmt.Errorf("%w: unknown truncation policy %q", errs.ErrInvalidArgument, cfg.Truncate)
	}
	collate := &InstructionCollate{tokenizer: tokenizer, maxLen: cfg.MaxLen, truncate: cfg.Truncate}
	partialTemplate := cfg.TokenizerRevision != "" || cfg.StartToken != "" || cfg.EOSToken != "" || cfg.PadToken != ""
	if cfg.Template.Version == "" {
		if partialTemplate || cfg.Template.Header != "" || cfg.Template.SystemPrefix != "" ||
			cfg.Template.UserPrefix != "" || cfg.Template.AssistantPrefix != "" ||
			cfg.Template.Suffix != "" || cfg.Template.AssistantGenerationPrefix != "" {
			return nil, fmt.Errorf("%w: template fields set without template version", errs.ErrInvalidArgument)
		}
		return collate, nil
	}
	if err := cfg.Template.Validate(); err != nil {
		return nil, err
	}
	if strings.TrimSpace(cfg.TokenizerRevision) == "" {
		return nil, fmt.Errorf("%w: tokenizer revision is required in template mode", errs.ErrInvalidArgument)
	}
	if cfg.Template.UserPrefix == "" {
		return nil, fmt.Errorf("%w: template %q has no user prefix", errs.ErrInvalidArgument, cfg.Template.Version)
	}
	if cfg.Template.AssistantGenerationPrefix == "" {
		return nil, fmt.Errorf("%w: template %q has no assistant generation prefix", errs.ErrInvalidArgument, cfg.Template.Version)
	}
	if !strings.HasPrefix(cfg.Template.Suffix, cfg.EOSToken) || cfg.EOSToken == "" {
		return nil, fmt.Errorf("%w: template %q suffix must start with EOS token %q", errs.ErrInvalidArgument, cfg.Template.Version, cfg.EOSToken)
	}
	if cfg.StartToken == "" || cfg.StartToken == cfg.EOSToken {
		return nil, fmt.Errorf("%w: start token must be non-empty and differ from EOS token", errs.ErrInvalidArgument)
	}
	if cfg.PadToken == "" {
		return nil, fmt.Errorf("%w: pad token is required in template mode", errs.ErrInvalidArgument)
	}
	specials := tokenizer.SpecialTokens()
	resolve := func(role, token string) (int64, error) {
		id, ok := specials[token]
		if !ok {
			return 0, fmt.Errorf("%w: %s token %q is not a tokenizer special token", errs.ErrIncompatibleTokenizer, role, token)
		}
		if id < 0 || id >= tokenizer.VocabSize() {
			return 0, fmt.Errorf("%w: %s token %q id %d outside vocabulary", errs.ErrIncompatibleTokenizer, role, token, id)
		}
		return id, nil
	}
	var err error
	if collate.startTokenID, err = resolve("start", cfg.StartToken); err != nil {
		return nil, err
	}
	if collate.eosTokenID, err = resolve("eos", cfg.EOSToken); err != nil {
		return nil, err
	}
	if collate.padTokenID, err = resolve("pad", cfg.PadToken); err != nil {
		return nil, err
	}
	collate.template = cfg.Template
	collate.templateMode = true
	collate.tokenizerRevision = cfg.TokenizerRevision
	collate.startToken = cfg.StartToken
	collate.eosToken = cfg.EOSToken
	collate.padToken = cfg.PadToken
	return collate, nil
}

// SchemaVersion mengembalikan versi skema record yang diterima collate.
func (c *InstructionCollate) SchemaVersion() string { return InstructionSchemaVersion }

// TemplateVersion mengembalikan versi template chat, atau kosong pada
// mode legacy.
func (c *InstructionCollate) TemplateVersion() string {
	if c == nil {
		return ""
	}
	return c.template.Version
}

// TokenizerRevision mengembalikan revisi tokenizer yang dinyatakan
// pemanggil pada mode template, atau kosong pada mode legacy. Nilai ini
// adalah identitas deklaratif untuk metadata checkpoint (T34.4), bukan
// deteksi otomatis dari berkas tokenizer.
func (c *InstructionCollate) TokenizerRevision() string {
	if c == nil {
		return ""
	}
	return c.tokenizerRevision
}

// Collate mengubah sekumpulan Sample instruksi menjadi Batch. Setiap
// sample harus memenuhi skema InstructionSchemaVersion. Record yang
// malformed, sequence yang melewati maxLen, token yang melintasi batas
// prompt/completion, atau completion kosong ditolak dengan error sebelum
// batch dibuat.
func (c *InstructionCollate) Collate(ctx context.Context, samples []Sample, indices []int64) (*Batch, error) {
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	if c == nil || c.tokenizer == nil {
		return nil, fmt.Errorf("%w: nil instruction collate", errs.ErrInvalidState)
	}
	if len(samples) == 0 {
		return nil, fmt.Errorf("%w: empty samples", errs.ErrInvalidArgument)
	}
	if len(indices) != len(samples) {
		return nil, fmt.Errorf("%w: %d samples but %d indices", errs.ErrInvalidArgument, len(samples), len(indices))
	}

	type encoded struct {
		ids       []int64
		labels    []int64
		lossMask  []bool
		attention []int64
		promptLen int
	}

	encodedList := make([]encoded, 0, len(samples))
	maxEncoded := 0
	needsPadding := false
	for position, sample := range samples {
		record, err := parseInstructionRecord(sample, position, c.templateMode)
		if err != nil {
			return nil, err
		}
		promptText, fullText, err := c.renderTexts(record)
		if err != nil {
			return nil, fmt.Errorf("sample %d: %w", position, err)
		}
		fullEnc, err := c.tokenizer.Encode(ctx, fullText)
		if err != nil {
			return nil, fmt.Errorf("%w: encode sample %d", err, position)
		}
		ids := fullEnc.IDs()
		if len(ids) > c.maxLen {
			return nil, fmt.Errorf("%w: sample %d sequence length %d exceeds max %d (policy %s)", errs.ErrInvalidArgument, position, len(ids), c.maxLen, c.truncate)
		}
		promptEnc, err := c.tokenizer.Encode(ctx, promptText)
		if err != nil {
			return nil, fmt.Errorf("%w: encode prompt sample %d", err, position)
		}
		boundary, err := promptBoundaryIDs(fullEnc, promptEnc, len(promptText), len(fullText))
		if err != nil {
			return nil, fmt.Errorf("sample %d: %w", position, err)
		}
		vocabSize := c.tokenizer.VocabSize()
		for i, id := range ids {
			if id < 0 || id >= vocabSize {
				return nil, fmt.Errorf("%w: sample %d token %d id %d outside vocabulary %d", errs.ErrInvalidArgument, position, i, id, vocabSize)
			}
		}
		if c.templateMode {
			if ids[0] != c.startTokenID {
				return nil, fmt.Errorf("%w: sample %d first token %d is not start token %q (%d)", errs.ErrInvalidArgument, position, ids[0], c.startToken, c.startTokenID)
			}
			if ids[len(ids)-1] != c.eosTokenID {
				return nil, fmt.Errorf("%w: sample %d last token %d is not EOS token %q (%d)", errs.ErrInvalidArgument, position, ids[len(ids)-1], c.eosToken, c.eosTokenID)
			}
		}
		labels := make([]int64, len(ids))
		lossMask := make([]bool, len(ids))
		attention := make([]int64, len(ids))
		for i := range ids {
			attention[i] = 1
			if i < boundary {
				labels[i] = LabelIgnoreIndex
			} else {
				labels[i] = ids[i]
				lossMask[i] = true
			}
		}
		encodedList = append(encodedList, encoded{ids: ids, labels: labels, lossMask: lossMask, attention: attention, promptLen: boundary})
		if len(ids) > maxEncoded {
			maxEncoded = len(ids)
		}
	}
	for _, enc := range encodedList {
		if len(enc.ids) < maxEncoded {
			needsPadding = true
			break
		}
	}
	padID := c.padTokenID
	if !c.templateMode {
		if id, ok := c.tokenizer.SpecialTokens()[PADName]; ok {
			padID = id
		} else if needsPadding {
			return nil, fmt.Errorf("%w: tokenizer has no %q special token for padding", errs.ErrInvalidArgument, PADName)
		} else {
			padID = 0
		}
	}

	batchSamples := make([]Sample, 0, len(encodedList))
	batchIndices := make([]int64, 0, len(encodedList))
	for position, enc := range encodedList {
		padded := make([]int64, maxEncoded)
		copy(padded, enc.ids)
		for i := len(enc.ids); i < maxEncoded; i++ {
			padded[i] = padID
		}
		labels := make([]int64, maxEncoded)
		for i := range labels {
			labels[i] = LabelIgnoreIndex
		}
		copy(labels, enc.labels)
		lossMask := make([]bool, maxEncoded)
		copy(lossMask, enc.lossMask)
		attention := make([]int64, maxEncoded)
		copy(attention, enc.attention)
		fields := map[string]any{
			"input_ids":      padded,
			"labels":         labels,
			"loss_mask":      lossMask,
			"attention_mask": attention,
			"prompt_len":     int64(enc.promptLen),
			"indices":        indices[position],
		}
		sample, err := NewSample(fields)
		if err != nil {
			return nil, fmt.Errorf("%w: build sample %d", err, position)
		}
		batchSamples = append(batchSamples, sample)
		batchIndices = append(batchIndices, indices[position])
	}
	return NewBatch(batchSamples, batchIndices)
}
