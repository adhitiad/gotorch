package data

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func t34Value[T any](t *testing.T, sample Sample, name string) T {
	t.Helper()
	value, ok := sample.Value(name)
	if !ok {
		t.Fatalf("missing field %q", name)
	}
	typed, ok := value.(T)
	if !ok {
		t.Fatalf("field %q type %T, want %T", name, value, typed)
	}
	return typed
}

// t34ChatTokenizer membangun tokenizer ByteLevel sintetis dengan special
// token ChatML, meniru preseden fixture kecil TASK_32 di src/interop.
func t34ChatTokenizer(t *testing.T, omitEOSToken bool) *HuggingFaceByteLevelTokenizer {
	t.Helper()
	alphabet := hfTestAlphabet()
	vocab := make(map[string]int64, 260)
	for b := 0; b < 256; b++ {
		vocab[string(alphabet[b])] = int64(b)
	}
	vocab["<|im_start|>"] = 256
	vocab["<|im_end|>"] = 257
	vocab["<|endoftext|>"] = 258
	vocab["Ġa"] = 259
	added := []map[string]any{
		{"id": 256, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
		{"id": 258, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
	}
	if !omitEOSToken {
		added = append(added, map[string]any{"id": 257, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true})
	} else {
		delete(vocab, "<|im_end|>")
	}
	doc := map[string]any{
		"version":        "1.0",
		"added_tokens":   added,
		"normalizer":     nil,
		"post_processor": nil,
		"pre_tokenizer": map[string]any{
			"type": "Sequence",
			"pretokenizers": []any{
				map[string]any{"type": "Digits", "individual_digits": true},
				map[string]any{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
			},
		},
		"decoder": map[string]any{"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
		"model": map[string]any{
			"type": "BPE", "dropout": nil, "unk_token": nil, "continuing_subword_prefix": nil,
			"end_of_word_suffix": nil, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
			"vocab": vocab, "merges": []string{"Ġ a"},
		},
	}
	raw, err := json.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}
	tokenizer, err := LoadHuggingFaceByteLevelTokenizerJSON(raw)
	if err != nil {
		t.Fatalf("load synthetic chat tokenizer: %v", err)
	}
	return tokenizer
}

func t34ChatConfig(t *testing.T) InstructionCollateConfig {
	t.Helper()
	tmpl, ok := LookupChatTemplate("chatml/1")
	if !ok {
		t.Fatal("chatml/1 template not found")
	}
	return InstructionCollateConfig{
		MaxLen:            128,
		Truncate:          TruncateNone,
		Template:          tmpl,
		TokenizerRevision: "synthetic-t34/1",
		StartToken:        "<|im_start|>",
		EOSToken:          "<|im_end|>",
		PadToken:          "<|endoftext|>",
	}
}

func TestT34TemplateCollateLabelsAndSpecials(t *testing.T) {
	tokenizer := t34ChatTokenizer(t, false)
	collate, err := NewInstructionCollateWithConfig(tokenizer, t34ChatConfig(t))
	if err != nil {
		t.Fatalf("NewInstructionCollateWithConfig: %v", err)
	}
	if collate.SchemaVersion() != InstructionSchemaVersion || collate.TemplateVersion() != "chatml/1" || collate.TokenizerRevision() != "synthetic-t34/1" {
		t.Fatalf("identitas collate = schema %q template %q revision %q", collate.SchemaVersion(), collate.TemplateVersion(), collate.TokenizerRevision())
	}
	samples := []Sample{
		mustSample(t, map[string]any{"instruction": "Say the number one.", "input": "", "output": "One."}),
		mustSample(t, map[string]any{"instruction": "Translate to lowercase.", "input": "ABC", "system": "Be brief.", "output": "abc"}),
	}
	batch, err := collate.Collate(context.Background(), samples, []int64{10, 20})
	if err != nil {
		t.Fatalf("Collate: %v", err)
	}
	if batch.Len() != 2 {
		t.Fatalf("batch len = %d, want 2", batch.Len())
	}
	for i, wantText := range []string{"One.", "abc"} {
		sample, idx, err := batch.At(i)
		if err != nil {
			t.Fatal(err)
		}
		if idx != []int64{10, 20}[i] {
			t.Fatalf("indices sampel %d = %d", i, idx)
		}
		ids := t34Value[[]int64](t, sample, "input_ids")
		labels := t34Value[[]int64](t, sample, "labels")
		mask := t34Value[[]bool](t, sample, "loss_mask")
		attention := t34Value[[]int64](t, sample, "attention_mask")
		promptLen := t34Value[int64](t, sample, "prompt_len")
		realLen := 0
		for _, a := range attention {
			realLen += int(a)
		}
		if promptLen <= 0 || int(promptLen) >= realLen {
			t.Fatalf("sampel %d prompt_len=%d realLen=%d", i, promptLen, realLen)
		}
		if ids[0] != 256 {
			t.Fatalf("sampel %d first token = %d, want start 256", i, ids[0])
		}
		if ids[realLen-1] != 257 {
			t.Fatalf("sampel %d last real token = %d, want EOS 257", i, ids[realLen-1])
		}
		for pos := 0; pos < len(ids); pos++ {
			wantAttention := int64(0)
			wantLabel := LabelIgnoreIndex
			wantMask := false
			if pos < realLen {
				wantAttention = 1
			}
			if pos < int(promptLen) {
				wantLabel = LabelIgnoreIndex
			} else if pos < realLen {
				wantLabel = ids[pos]
				wantMask = true
			}
			if attention[pos] != wantAttention || labels[pos] != wantLabel || mask[pos] != wantMask {
				t.Fatalf("sampel %d pos %d: attention=%d labels=%d mask=%v, want %d/%d/%v", i, pos, attention[pos], labels[pos], mask[pos], wantAttention, wantLabel, wantMask)
			}
		}
		decoded, err := tokenizer.Decode(context.Background(), ids[:realLen])
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(decoded, wantText) {
			t.Fatalf("sampel %d decoded %q tidak mengandung output %q", i, decoded, wantText)
		}
		if i == 1 && !strings.Contains(decoded, "Be brief.") {
			t.Fatalf("sampel system decoded %q tidak mengandung system", decoded)
		}
	}
}

func TestT34TemplateCollateConstructorRejections(t *testing.T) {
	tokenizer := t34ChatTokenizer(t, false)
	base := t34ChatConfig(t)
	cases := []struct {
		name   string
		mutate func(*InstructionCollateConfig)
		tok    Tokenizer
	}{
		{"revision kosong", func(c *InstructionCollateConfig) { c.TokenizerRevision = "" }, tokenizer},
		{"eos bukan special", func(c *InstructionCollateConfig) {}, t34ChatTokenizer(t, true)},
		{"pad bukan special", func(c *InstructionCollateConfig) { c.PadToken = "<|pad|>" }, tokenizer},
		{"start sama eos", func(c *InstructionCollateConfig) { c.StartToken = c.EOSToken }, tokenizer},
		{"suffix tanpa eos", func(c *InstructionCollateConfig) { c.Template.Suffix = "\n" }, tokenizer},
		{"generation prefix kosong", func(c *InstructionCollateConfig) { c.Template.AssistantGenerationPrefix = "" }, tokenizer},
		{"config template parsial", func(c *InstructionCollateConfig) {
			c.Template = ChatTemplate{}
			c.TokenizerRevision = ""
			c.StartToken = ""
			c.EOSToken = ""
			c.PadToken = "<|endoftext|>"
		}, tokenizer},
	}
	for _, tc := range cases {
		cfg := base
		tc.mutate(&cfg)
		collate, err := NewInstructionCollateWithConfig(tc.tok, cfg)
		if err == nil {
			t.Fatalf("%s: diterima, want error (collate=%v)", tc.name, collate)
		}
	}
	noEOS := t34ChatTokenizer(t, true)
	_, err := NewInstructionCollateWithConfig(noEOS, base)
	if !errors.Is(err, errs.ErrIncompatibleTokenizer) {
		t.Fatalf("eos tidak dikenal: err=%v, want ErrIncompatibleTokenizer", err)
	}
}

func TestT34TemplateCollateRejectsMalformed(t *testing.T) {
	tokenizer := t34ChatTokenizer(t, false)
	collate, err := NewInstructionCollateWithConfig(tokenizer, t34ChatConfig(t))
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	cases := []struct {
		name   string
		fields map[string]any
	}{
		{"output kosong", map[string]any{"instruction": "hi", "output": ""}},
		{"instruction bukan string", map[string]any{"instruction": 42, "output": "x"}},
		{"input bukan string", map[string]any{"instruction": "hi", "input": 42, "output": "x"}},
		{"system bukan string", map[string]any{"instruction": "hi", "system": 42, "output": "x"}},
		{"output terlalu besar", map[string]any{"instruction": "hi", "output": strings.Repeat("a", maxInstructionTextBytes+1)}},
	}
	for _, tc := range cases {
		sample := mustSample(t, tc.fields)
		batch, err := collate.Collate(ctx, []Sample{sample}, []int64{0})
		if !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("%s: err=%v batch=%v, want ErrInvalidArgument tanpa batch", tc.name, err, batch)
		}
		if batch != nil {
			t.Fatalf("%s: batch diterbitkan pada error", tc.name)
		}
	}
	smallCfg := t34ChatConfig(t)
	smallCfg.MaxLen = 8
	small, err := NewInstructionCollateWithConfig(tokenizer, smallCfg)
	if err != nil {
		t.Fatal(err)
	}
	sample := mustSample(t, map[string]any{"instruction": "Say the number one.", "output": "One."})
	if batch, err := small.Collate(ctx, []Sample{sample}, []int64{0}); err == nil || batch != nil {
		t.Fatalf("over-limit: err=%v batch=%v, want penolakan", err, batch)
	}
}

func TestT34LegacyBoundaryStraddleRejected(t *testing.T) {
	tokenizer := t34ChatTokenizer(t, false)
	collate, err := NewInstructionCollate(tokenizer, 128, TruncateEnd)
	if err != nil {
		t.Fatal(err)
	}
	// Regresi oracle O8 audit T34.0: merge Ġa melintasi batas prompt
	// "Balasan: " + "at". Perilaku lama menghasilkan mask kosong diam-diam;
	// perilaku T34.1 menolak secara eksplisit.
	sample := mustSample(t, map[string]any{"instruction": "x", "input": "", "output": "at"})
	batch, err := collate.Collate(context.Background(), []Sample{sample}, []int64{0})
	if !errors.Is(err, errs.ErrInvalidArgument) || batch != nil {
		t.Fatalf("straddle: err=%v batch=%v, want ErrInvalidArgument tanpa batch", err, batch)
	}
	// Batas bersih tetap diterima pada jalur legacy.
	okSample := mustSample(t, map[string]any{"instruction": "x", "input": "", "output": "One."})
	batch, err = collate.Collate(context.Background(), []Sample{okSample}, []int64{0})
	if err != nil {
		t.Fatalf("legacy batas bersih: %v", err)
	}
	got, _, err := batch.At(0)
	if err != nil {
		t.Fatal(err)
	}
	labels := t34Value[[]int64](t, got, "labels")
	mask := t34Value[[]bool](t, got, "loss_mask")
	promptLen := t34Value[int64](t, got, "prompt_len")
	ids := t34Value[[]int64](t, got, "input_ids")
	for i := 0; i < len(ids); i++ {
		wantMask := int64(i) >= promptLen
		if mask[i] != wantMask || (wantMask && labels[i] != ids[i]) || (!wantMask && labels[i] != LabelIgnoreIndex) {
			t.Fatalf("legacy pos %d ids=%d labels=%d mask=%v promptLen=%d", i, ids[i], labels[i], mask[i], promptLen)
		}
	}
}

func TestT34LegacyCollateLabelsWithMock(t *testing.T) {
	tok := newMockTokenizer()
	collate, err := NewInstructionCollate(tok, 64, TruncateEnd)
	if err != nil {
		t.Fatal(err)
	}
	samples := []Sample{
		mustSample(t, map[string]any{"instruction": "hi", "input": "", "output": "ho"}),
		mustSample(t, map[string]any{"instruction": "hello", "input": " world", "output": "bye"}),
	}
	batch, err := collate.Collate(context.Background(), samples, []int64{10, 20})
	if err != nil {
		t.Fatalf("Collate: %v", err)
	}
	for i := 0; i < batch.Len(); i++ {
		sample, _, err := batch.At(i)
		if err != nil {
			t.Fatal(err)
		}
		ids := t34Value[[]int64](t, sample, "input_ids")
		labels := t34Value[[]int64](t, sample, "labels")
		attention := t34Value[[]int64](t, sample, "attention_mask")
		promptLen := t34Value[int64](t, sample, "prompt_len")
		realLen := 0
		for _, a := range attention {
			realLen += int(a)
		}
		// Token [EOS] wrapper mock adalah token terakhir nyata dan
		// terlatih sebagai bagian completion.
		if ids[realLen-1] != tok.vocab["[EOS]"] || labels[realLen-1] != tok.vocab["[EOS]"] {
			t.Fatalf("sampel %d EOS wrapper: ids=%v labels=%v realLen=%d", i, ids, labels, realLen)
		}
		for pos := 0; pos < len(ids); pos++ {
			want := LabelIgnoreIndex
			if int64(pos) >= promptLen && pos < realLen {
				want = ids[pos]
			}
			if labels[pos] != want {
				t.Fatalf("sampel %d pos %d label=%d want %d", i, pos, labels[pos], want)
			}
		}
	}
}

func TestT34FixtureFileCollate(t *testing.T) {
	tokenizer := t34ChatTokenizer(t, false)
	collate, err := NewInstructionCollateWithConfig(tokenizer, t34ChatConfig(t))
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile("../training/testdata/t34_instruction_fixture.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	var samples []Sample
	var outputs []string
	for _, line := range strings.Split(strings.TrimSpace(string(raw)), "\n") {
		if strings.TrimSpace(line) == "" {
			continue
		}
		var fields map[string]any
		if err := json.Unmarshal([]byte(line), &fields); err != nil {
			t.Fatalf("fixture line: %v", err)
		}
		samples = append(samples, mustSample(t, fields))
		outputs = append(outputs, fields["output"].(string))
	}
	if len(samples) != 6 {
		t.Fatalf("fixture samples = %d, want 6", len(samples))
	}
	indices := make([]int64, len(samples))
	for i := range indices {
		indices[i] = int64(i)
	}
	batch, err := collate.Collate(context.Background(), samples, indices)
	if err != nil {
		t.Fatalf("fixture collate: %v", err)
	}
	for i := 0; i < batch.Len(); i++ {
		sample, _, err := batch.At(i)
		if err != nil {
			t.Fatal(err)
		}
		ids := t34Value[[]int64](t, sample, "input_ids")
		attention := t34Value[[]int64](t, sample, "attention_mask")
		realLen := 0
		for _, a := range attention {
			realLen += int(a)
		}
		if realLen > 128 || ids[0] != 256 || ids[realLen-1] != 257 {
			t.Fatalf("fixture sampel %d realLen=%d first=%d last=%d", i, realLen, ids[0], ids[realLen-1])
		}
		decoded, err := tokenizer.Decode(context.Background(), ids[:realLen])
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(decoded, outputs[i]) {
			t.Fatalf("fixture sampel %d decoded %q tidak mengandung %q", i, decoded, outputs[i])
		}
		t.Logf("fixture %d: realLen=%d promptLen=%d decoded=%q", i, realLen, t34Value[int64](t, sample, "prompt_len"), decoded)
	}
}
