package data

import (
	"bytes"
	"context"
	"fmt"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
)

// chatTemplateSeq membuat nama versi template unik per pengulangan test
// dalam satu proses (go test -count>1): registrasi global menolak versi
// duplikat, jadi nama versi yang tetap akan gagal pada putaran kedua.
var chatTemplateSeq atomic.Int32

func concatOffsetSlices(t *testing.T, text string, enc *Encoding) string {
	t.Helper()
	var sb strings.Builder
	for _, off := range enc.Offsets() {
		if off[0] < 0 || off[1] < off[0] || off[1] > int64(len(text)) {
			t.Fatalf("offset %v out of range for %q", off, text)
		}
		sb.WriteString(text[off[0]:off[1]])
	}
	return sb.String()
}

func TestBPEOffsetsCoverText(t *testing.T) {
	tokenizer := NewCharLevelBPETokenizer(100, DefaultSpecialIDs())
	if err := tokenizer.Train([]string{"hello world", "hello there", "world of code", "hello code world"}, 100); err != nil {
		t.Fatalf("Train: %v", err)
	}
	for _, text := range []string{"hello world", "hello  world", "  hello   code  "} {
		enc, err := tokenizer.Encode(context.Background(), text)
		if err != nil {
			t.Fatalf("Encode %q: %v", text, err)
		}
		for i, off := range enc.Offsets() {
			if off[1] <= off[0] {
				t.Fatalf("text %q token %d has empty offset %v (tokens=%v)", text, i, off, enc.Tokens())
			}
			if i > 0 && off[0] < enc.Offsets()[i-1][0] {
				t.Fatalf("text %q offsets not monotonic at %d: %v", text, i, enc.Offsets())
			}
		}
		// Potongan offset token-token harus merekonstruksi kata di antara
		// spasi normalisasi Fields: untuk teks tanpa spasi ganda dan tanpa
		// spasi tepi, gabungannya persis teks asal.
		if !strings.Contains(text, "  ") && !strings.HasPrefix(text, " ") && !strings.HasSuffix(text, " ") {
			if got := concatOffsetSlices(t, text, enc); got != text {
				t.Fatalf("offset slices concat %q, want %q (tokens=%v offsets=%v)", got, text, enc.Tokens(), enc.Offsets())
			}
		}
	}
}

func TestWordPieceOffsets(t *testing.T) {
	vocab := map[string]int64{
		"[BOS]": 0, "[EOS]": 1, "[UNK]": 2, "[PAD]": 3,
		"h": 4, "e": 5, "l": 6, "o": 7, "he": 8, "llo": 9, " ": 10, "[CLS]": 11,
	}
	tokenizer, err := NewWordPieceTokenizerWithVocab(vocab, DefaultSpecialIDs())
	if err != nil {
		t.Fatalf("NewWordPieceTokenizerWithVocab: %v", err)
	}
	enc, err := tokenizer.Encode(context.Background(), "hello hello")
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}
	wantOffsets := [][2]int64{{0, 2}, {2, 5}, {5, 6}, {6, 8}, {8, 11}}
	if !reflect.DeepEqual(enc.Offsets(), wantOffsets) {
		t.Fatalf("offsets = %v, want %v (tokens=%v)", enc.Offsets(), wantOffsets, enc.Tokens())
	}
	if got := concatOffsetSlices(t, "hello hello", enc); got != "hello hello" {
		t.Fatalf("concat = %q", got)
	}
	cls, err := tokenizer.Encode(context.Background(), "[CLS] hello")
	if err != nil {
		t.Fatalf("Encode CLS: %v", err)
	}
	if !cls.SpecialTokensMask()[0] || cls.Tokens()[0] != "[CLS]" {
		t.Fatalf("special token not preserved: tokens=%v mask=%v", cls.Tokens(), cls.SpecialTokensMask())
	}
}

func TestUnigramOffsets(t *testing.T) {
	vocab := map[string]int64{
		"[UNK]": 0, "he": 1, "llo": 2, " ": 3, "h": 4, "e": 5, "l": 6, "o": 7,
	}
	logProb := map[int64]float64{}
	for _, id := range vocab {
		logProb[id] = -1
	}
	tokenizer, err := NewUnigramTokenizerWithVocab(vocab, logProb, map[string]int64{UNKName: 0})
	if err != nil {
		t.Fatalf("NewUnigramTokenizerWithVocab: %v", err)
	}
	enc, err := tokenizer.Encode(context.Background(), "hello hello")
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}
	wantOffsets := [][2]int64{{0, 2}, {2, 5}, {5, 6}, {6, 8}, {8, 11}}
	if !reflect.DeepEqual(enc.Offsets(), wantOffsets) {
		t.Fatalf("offsets = %v, want %v (tokens=%v)", enc.Offsets(), wantOffsets, enc.Tokens())
	}
}

func TestByteTokenizerUnicodeRoundTripAndOffsets(t *testing.T) {
	tokenizer := NewByteTokenizer()
	text := "héllo→"
	enc, err := tokenizer.Encode(context.Background(), text)
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}
	decoded, err := tokenizer.Decode(context.Background(), enc.IDs())
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	if decoded != text {
		t.Fatalf("round trip = %q, want %q", decoded, text)
	}
	// Token byte pertama (setelah BOS) harus menunjuk byte pertama teks.
	offsets := enc.Offsets()
	if offsets[1] != [2]int64{0, 1} {
		t.Fatalf("first byte offset = %v, want [0 1]", offsets[1])
	}
	// Byte arbitrer (termasuk tidak valid UTF-8) lossless pada level byte.
	raw := string([]byte{0xff, 0x41, 0x80})
	enc2, err := tokenizer.Encode(context.Background(), raw)
	if err != nil {
		t.Fatalf("Encode raw: %v", err)
	}
	decoded2, err := tokenizer.Decode(context.Background(), enc2.IDs())
	if err != nil {
		t.Fatalf("Decode raw: %v", err)
	}
	if decoded2 != raw {
		t.Fatalf("raw round trip mismatch: %q vs %q", decoded2, raw)
	}
}

func TestComputeVocabularyDigest(t *testing.T) {
	train := func(texts []string) *BPETokenizer {
		tok := NewCharLevelBPETokenizer(100, DefaultSpecialIDs())
		if err := tok.Train(texts, 100); err != nil {
			t.Fatal(err)
		}
		return tok
	}
	d1, err := ComputeVocabularyDigest(train([]string{"hello world", "hello there"}))
	if err != nil {
		t.Fatalf("digest: %v", err)
	}
	d2, err := ComputeVocabularyDigest(train([]string{"hello world", "hello there"}))
	if err != nil {
		t.Fatalf("digest2: %v", err)
	}
	if d1 != d2 {
		t.Fatalf("same vocab must digest equal: %s vs %s", d1, d2)
	}
	d3, err := ComputeVocabularyDigest(train([]string{"hello world", "another corpus"}))
	if err != nil {
		t.Fatalf("digest3: %v", err)
	}
	if d1 == d3 {
		t.Fatal("different vocab must digest differently")
	}
	if !strings.HasPrefix(d1, "sha256:") || len(d1) != len("sha256:")+64 {
		t.Fatalf("digest format wrong: %q", d1)
	}
	// TokenizerFunc tidak mengekspos kosakata reguler: error eksplisit.
	fnTok, err := NewTokenizerFunc(
		func(context.Context, string) (*Encoding, error) { return NewEncoding(nil, nil, nil, nil) },
		func(context.Context, []int64) (string, error) { return "", nil },
		10, DefaultSpecialIDs(),
	)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ComputeVocabularyDigest(fnTok); err == nil {
		t.Fatal("digest for opaque tokenizer must fail explicitly")
	}
}

func TestNormalizeTextOps(t *testing.T) {
	got, err := NormalizeText("  HéLLo   World ", []TextNormalization{LowerCase, CollapseWhitespace, TrimSpaces})
	if err != nil {
		t.Fatalf("NormalizeText: %v", err)
	}
	if got != "héllo world" {
		t.Fatalf("normalized = %q", got)
	}
	if _, err := NormalizeText("x", []TextNormalization{"bogus"}); err == nil {
		t.Fatal("unknown normalization op must be rejected")
	}
}

func TestPadAndTruncateEncoding(t *testing.T) {
	enc, err := NewEncoding([]int64{1, 2, 3}, []string{"a", "b", "c"}, [][2]int64{{0, 1}, {1, 2}, {2, 3}}, []bool{false, false, false})
	if err != nil {
		t.Fatal(err)
	}
	padded, mask, err := PadEncoding(enc, 99, 5, true)
	if err != nil {
		t.Fatalf("PadEncoding: %v", err)
	}
	if !reflect.DeepEqual(padded.IDs(), []int64{1, 2, 3, 99, 99}) {
		t.Fatalf("right pad ids = %v", padded.IDs())
	}
	if !reflect.DeepEqual(mask, []bool{true, true, true, false, false}) {
		t.Fatalf("attention mask = %v", mask)
	}
	leftPadded, maskLeft, err := PadEncoding(enc, 99, 5, false)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(leftPadded.IDs(), []int64{99, 99, 1, 2, 3}) || !reflect.DeepEqual(maskLeft, []bool{false, false, true, true, true}) {
		t.Fatalf("left pad = %v mask=%v", leftPadded.IDs(), maskLeft)
	}
	if _, _, err := PadEncoding(enc, 99, 2, true); err == nil {
		t.Fatal("padding to shorter length must fail")
	}
	truncated, err := TruncateEncoding(enc, 2, TruncateEnd)
	if err != nil || !reflect.DeepEqual(truncated.IDs(), []int64{1, 2}) {
		t.Fatalf("truncate end = %v err=%v", truncated, err)
	}
	truncatedStart, err := TruncateEncoding(enc, 2, TruncateStart)
	if err != nil || !reflect.DeepEqual(truncatedStart.IDs(), []int64{2, 3}) {
		t.Fatalf("truncate start = %v err=%v", truncatedStart, err)
	}
	if _, err := TruncateEncoding(enc, 2, TruncateNone); err == nil {
		t.Fatal("TruncateNone over limit must fail")
	}
}

func testConfigVocab() map[string]int64 {
	return map[string]int64{
		"[BOS]": 0, "[EOS]": 1, "[UNK]": 2, "[PAD]": 3, "[CLS]": 4, "[SEP]": 5, "[MASK]": 6,
		" ": 7, "h": 8, "e": 9, "l": 10, "o": 11, "he": 12, "ll": 13, "llo": 14, "hello": 15,
	}
}

func TestTokenizerFromConfigAlgorithms(t *testing.T) {
	cfg := &TokenizerConfig{
		Vocab: testConfigVocab(),
		Merges: []MergeRule{
			{Left: "h", Right: "e", Rank: 0, ID: 12},
			{Left: "l", Right: "l", Rank: 1, ID: 13},
			{Left: "ll", Right: "o", Rank: 2, ID: 14},
			{Left: "he", Right: "llo", Rank: 3, ID: 15},
		},
		SpecialTokens: map[string]string{"bos_token": "[BOS]", "eos_token": "[EOS]", "unk_token": "[UNK]"},
	}
	ctx := context.Background()

	bpeTok, err := NewTokenizerFromConfig(cfg, TokenizerAlgorithmBPE)
	if err != nil {
		t.Fatalf("bpe factory: %v", err)
	}
	enc, err := bpeTok.Encode(ctx, "hello")
	if err != nil {
		t.Fatalf("bpe encode: %v", err)
	}
	if !reflect.DeepEqual(enc.IDs(), []int64{15}) {
		t.Fatalf("bpe merge chain ids = %v, want [15]", enc.IDs())
	}
	if decoded, err := bpeTok.Decode(ctx, enc.IDs()); err != nil || decoded != "hello" {
		t.Fatalf("bpe decode = %q err=%v", decoded, err)
	}

	wpTok, err := NewTokenizerFromConfig(cfg, TokenizerAlgorithmWordPiece)
	if err != nil {
		t.Fatalf("wordpiece factory: %v", err)
	}
	enc, err = wpTok.Encode(ctx, "hello")
	if err != nil {
		t.Fatalf("wordpiece encode: %v", err)
	}
	if !reflect.DeepEqual(enc.IDs(), []int64{15}) {
		t.Fatalf("wordpiece ids = %v, want [15] longest match", enc.IDs())
	}

	uniTok, err := NewTokenizerFromConfig(cfg, TokenizerAlgorithmUnigram)
	if err != nil {
		t.Fatalf("unigram factory: %v", err)
	}
	enc, err = uniTok.Encode(ctx, "hello")
	if err != nil {
		t.Fatalf("unigram encode: %v", err)
	}
	if !reflect.DeepEqual(enc.IDs(), []int64{15}) {
		t.Fatalf("unigram ids = %v, want [15] single piece under uniform prior", enc.IDs())
	}

	byteTok, err := NewTokenizerFromConfig(NewTokenizerConfig(), TokenizerAlgorithmByte)
	if err != nil {
		t.Fatalf("byte factory: %v", err)
	}
	enc, err = byteTok.Encode(ctx, "hi")
	if err != nil {
		t.Fatalf("byte encode: %v", err)
	}
	if !reflect.DeepEqual(enc.IDs(), []int64{0, 'h' + 7, 'i' + 7, 1}) {
		t.Fatalf("byte ids = %v", enc.IDs())
	}

	if _, err := NewTokenizerFromConfig(cfg, "sentencepiece-auto"); err == nil {
		t.Fatal("unknown algorithm must be rejected, no silent fallback")
	}
	if _, err := NewTokenizerFromConfig(nil, TokenizerAlgorithmBPE); err == nil {
		t.Fatal("nil config must be rejected")
	}
}

func TestTokenizerFromConfigMalformed(t *testing.T) {
	// ID duplikat.
	dupCfg := &TokenizerConfig{Vocab: map[string]int64{"a": 0, "b": 0}}
	if _, err := NewTokenizerFromConfig(dupCfg, TokenizerAlgorithmWordPiece); err == nil {
		t.Fatal("duplicate vocabulary ids must be rejected")
	}
	// ID tidak kontigu.
	gapCfg := &TokenizerConfig{Vocab: map[string]int64{"a": 0, "b": 2}}
	if _, err := NewTokenizerFromConfig(gapCfg, TokenizerAlgorithmWordPiece); err == nil {
		t.Fatal("non-contiguous vocabulary ids must be rejected")
	}
	// Merge menunjuk token yang tidak ada di kosakata.
	badMergeCfg := &TokenizerConfig{
		Vocab:  testConfigVocab(),
		Merges: []MergeRule{{Left: "z", Right: "e", Rank: 0, ID: 12}},
	}
	if _, err := NewTokenizerFromConfig(badMergeCfg, TokenizerAlgorithmBPE); err == nil {
		t.Fatal("merge referencing unknown token must be rejected")
	}
	// Special token tidak ada di kosakata.
	badSpecialCfg := &TokenizerConfig{
		Vocab:         testConfigVocab(),
		SpecialTokens: map[string]string{"bos_token": "[MISSING]"},
	}
	if _, err := NewTokenizerFromConfig(badSpecialCfg, TokenizerAlgorithmWordPiece); err == nil {
		t.Fatal("special token missing from vocabulary must be rejected")
	}
	// Kosakata kosong.
	if _, err := NewTokenizerFromConfig(NewTokenizerConfig(), TokenizerAlgorithmBPE); err == nil {
		t.Fatal("empty vocabulary must be rejected")
	}
}

type countingWriter struct {
	buf    bytes.Buffer
	writes int
}

func (w *countingWriter) Write(p []byte) (int, error) {
	w.writes++
	return w.buf.Write(p)
}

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
