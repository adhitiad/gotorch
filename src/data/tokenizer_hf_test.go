package data

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"reflect"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func hfTestAlphabet() [256]rune {
	var alphabet [256]rune
	var assigned [256]bool
	for _, r := range [][2]int{{33, 126}, {161, 172}, {174, 255}} {
		for b := r[0]; b <= r[1]; b++ {
			alphabet[b] = rune(b)
			assigned[b] = true
		}
	}
	next := 0
	for b := 0; b < 256; b++ {
		if !assigned[b] {
			alphabet[b] = rune(256 + next)
			next++
		}
	}
	return alphabet
}

func hfTestTokenizerJSON(t *testing.T, mutate func(map[string]any)) []byte {
	t.Helper()
	alphabet := hfTestAlphabet()
	vocab := make(map[string]int64, 260)
	for b := 0; b < 256; b++ {
		vocab[string(alphabet[b])] = int64(b)
	}
	vocab["Ġt"] = 256
	vocab["Ġa"] = 257
	vocab["at"] = 258
	vocab["<|special|>"] = 259
	doc := map[string]any{
		"version": "1.0",
		"added_tokens": []map[string]any{
			{"id": 259, "content": "<|special|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
		},
		"normalizer": nil,
		"pre_tokenizer": map[string]any{
			"type": "Sequence",
			"pretokenizers": []any{
				map[string]any{"type": "Digits", "individual_digits": true},
				map[string]any{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
			},
		},
		"post_processor": nil,
		"decoder":        map[string]any{"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
		"model": map[string]any{
			"type": "BPE", "dropout": nil, "unk_token": nil, "continuing_subword_prefix": nil,
			"end_of_word_suffix": nil, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
			"vocab":  vocab,
			"merges": []string{"Ġ t", "Ġ a", "a t"},
		},
	}
	if mutate != nil {
		mutate(doc)
	}
	data, err := json.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func TestHuggingFaceByteLevelTokenizerSynthetic(t *testing.T) {
	tokenizer, err := LoadHuggingFaceByteLevelTokenizerJSON(hfTestTokenizerJSON(t, nil))
	if err != nil {
		t.Fatalf("load synthetic tokenizer.json: %v", err)
	}
	ctx := context.Background()
	cases := []struct {
		name string
		text string
		want []int64
	}{
		{name: "rank order keeps space-a merge", text: " at", want: []int64{257, 116}},
		{name: "digits individual", text: "123", want: []int64{49, 50, 51}},
		{name: "utf8 bytes via alphabet", text: "café", want: []int64{99, 97, 102, 195, 169}},
		{name: "special added token", text: "x<|special|>y", want: []int64{120, 259, 121}},
		{name: "empty", text: "", want: nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			enc, err := tokenizer.Encode(ctx, tc.text)
			if err != nil {
				t.Fatalf("Encode(%q): %v", tc.text, err)
			}
			if !reflect.DeepEqual(enc.IDs(), tc.want) {
				t.Fatalf("Encode(%q) ids = %v, want %v", tc.text, enc.IDs(), tc.want)
			}
		})
	}

	enc, err := tokenizer.Encode(ctx, "x<|special|>y")
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(enc.SpecialTokensMask(), []bool{false, true, false}) {
		t.Fatalf("special mask = %v", enc.SpecialTokensMask())
	}
	if !reflect.DeepEqual(enc.Offsets(), [][2]int64{{0, 1}, {1, 12}, {12, 13}}) {
		t.Fatalf("offsets = %v", enc.Offsets())
	}
	decoded, err := tokenizer.Decode(ctx, []int64{120, 259, 121})
	if err != nil || decoded != "xy" {
		t.Fatalf("Decode with special = %q, %v; want xy with special skipped", decoded, err)
	}
	decoded, err = tokenizer.Decode(ctx, []int64{257, 116})
	if err != nil || decoded != " at" {
		t.Fatalf("Decode byte-level = %q, %v; want %q", decoded, err, " at")
	}
	if tokenizer.VocabSize() != 260 || tokenizer.ID("<|special|>") != 259 || tokenizer.Token(257) != "Ġa" {
		t.Fatalf("accessors vocab=%d id=%d token=%q", tokenizer.VocabSize(), tokenizer.ID("<|special|>"), tokenizer.Token(257))
	}

	// Simbol byte yang absen dari vocab produser dibuang saat encode,
	// mengikuti perilaku BPE referensi tanpa unk_token (kasus nyata:
	// byte kontrol tak terpakai pada vocab terpin SmolLM2).
	dropped, err := LoadHuggingFaceByteLevelTokenizerJSON(hfTestTokenizerJSON(t, func(doc map[string]any) {
		vocab := doc["model"].(map[string]any)["vocab"].(map[string]int64)
		delete(vocab, string(hfTestAlphabet()[0]))
	}))
	if err != nil {
		t.Fatalf("load tokenizer without byte-0 symbol: %v", err)
	}
	enc, err = dropped.Encode(ctx, "\x00a")
	if err != nil {
		t.Fatalf("encode with dropped byte symbol: %v", err)
	}
	if !reflect.DeepEqual(enc.IDs(), []int64{97}) {
		t.Fatalf("encode dropped-byte ids = %v, want [97]", enc.IDs())
	}

	// Bentuk merges alternatif (array pasangan dan objek lhs/rhs)
	// harus menghasilkan urutan merge yang sama dengan bentuk string.
	for name, merges := range map[string]any{
		"array form":  []any{[]string{"Ġ", "t"}, []string{"Ġ", "a"}, []string{"a", "t"}},
		"object form": []any{map[string]string{"lhs": "Ġ", "rhs": "t"}, map[string]string{"lhs": "Ġ", "rhs": "a"}, map[string]string{"lhs": "a", "rhs": "t"}},
	} {
		variant, err := LoadHuggingFaceByteLevelTokenizerJSON(hfTestTokenizerJSON(t, func(doc map[string]any) {
			doc["model"].(map[string]any)["merges"] = merges
		}))
		if err != nil {
			t.Fatalf("load %s tokenizer: %v", name, err)
		}
		variantEnc, err := variant.Encode(ctx, " at")
		if err != nil {
			t.Fatalf("%s encode: %v", name, err)
		}
		if !reflect.DeepEqual(variantEnc.IDs(), []int64{257, 116}) {
			t.Fatalf("%s encode ids = %v, want [257 116]", name, variantEnc.IDs())
		}
	}
}

func TestHuggingFaceByteLevelTokenizerZeroValue(t *testing.T) {
	var tokenizer HuggingFaceByteLevelTokenizer
	if _, err := tokenizer.Encode(context.Background(), "hello"); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("zero-value Encode error = %v, want ErrInvalidState (not silent empty encoding)", err)
	}
	if _, err := tokenizer.Decode(context.Background(), []int64{1}); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("zero-value Decode error = %v, want ErrInvalidState", err)
	}
}

func TestHuggingFaceByteLevelTokenizerParserRejections(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(map[string]any)
		want   error
	}{
		{name: "normalizer unsupported", mutate: func(doc map[string]any) {
			doc["normalizer"] = map[string]any{"type": "Lowercase"}
		}, want: errs.ErrUnsupportedTokenizer},
		{name: "post processor unsupported", mutate: func(doc map[string]any) {
			doc["post_processor"] = map[string]any{"type": "TemplateProcessing"}
		}, want: errs.ErrUnsupportedTokenizer},
		{name: "byte fallback unsupported", mutate: func(doc map[string]any) {
			doc["model"].(map[string]any)["byte_fallback"] = true
		}, want: errs.ErrUnsupportedTokenizer},
		{name: "merge result missing from vocab", mutate: func(doc map[string]any) {
			doc["model"].(map[string]any)["merges"] = []string{"x y"}
		}, want: errs.ErrInvalidArgument},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := LoadHuggingFaceByteLevelTokenizerJSON(hfTestTokenizerJSON(t, tc.mutate))
			if !errors.Is(err, tc.want) {
				t.Fatalf("load error = %v, want errors.Is %v", err, tc.want)
			}
		})
	}

	raw := hfTestTokenizerJSON(t, nil)
	withUnknown := append(append([]byte(nil), raw[:len(raw)-1]...), []byte(`,"future_field":1}`)...)
	if _, err := LoadHuggingFaceByteLevelTokenizerJSON(withUnknown); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("unknown top-level field error = %v, want ErrInvalidSerialization", err)
	}
}

func hfIDsEqual(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// hfPinnedParityFixture adalah satu golden vector dari library
// referensi tokenizers (Python) terhadap tokenizer.json terpin
// SmolLM2 revisi 83212e1e, digenerate satu kali saat pengembangan
// T32.3. Decode adalah hasil decode default referensi (special token
// dilewati), sama dengan konvensi Decode Go di paket ini.
type hfPinnedParityFixture struct {
	text   string
	ids    []int64
	decode string
}

var hfPinnedParityFixtures = []hfPinnedParityFixture{
	{text: "", ids: []int64{}, decode: ""},
	{text: "Hello world", ids: []int64{19556, 905}, decode: "Hello world"},
	{text: "The quick brown fox jumps over the lazy dog.", ids: []int64{504, 2365, 6354, 16438, 27003, 690, 260, 23790, 2767, 30}, decode: "The quick brown fox jumps over the lazy dog."},
	{text: "I'm you're we've they'll he'd", ids: []int64{57, 5248, 346, 2316, 392, 3543, 502, 3060, 384, 6737}, decode: "I'm you're we've they'll he'd"},
	{text: "Order 66: 3.14159 and 1,000,000", ids: []int64{22977, 216, 38, 38, 42, 216, 35, 30, 33, 36, 33, 37, 41, 284, 216, 33, 28, 32, 32, 32, 28, 32, 32, 32}, decode: "Order 66: 3.14159 and 1,000,000"},
	{text: "  leading and  double  spaces  ", ids: []int64{216, 2899, 284, 216, 5561, 216, 5600, 256}, decode: "  leading and  double  spaces  "},
	{text: "tabs\tand\nnewlines\r\nend", ids: []int64{100, 7366, 197, 397, 198, 2241, 5110, 201, 198, 486}, decode: "tabs\tand\nnewlines\r\nend"},
	{text: "def f(x):\n    return x+1  # comment", ids: []int64{1604, 275, 24, 104, 727, 472, 1003, 1792, 27, 33, 216, 907, 5189}, decode: "def f(x):\n    return x+1  # comment"},
	{text: "Bonjour le monde, ça va ?", ids: []int64{30904, 24583, 425, 283, 31006, 28, 5549, 117, 81, 46316, 9148}, decode: "Bonjour le monde, ça va ?"},
	{text: "Über die Straße ist gut", ids: []int64{142, 246, 593, 5437, 19144, 34878, 85, 43424, 8420}, decode: "Über die Straße ist gut"},
	{text: "こんにちは世界", ids: []int64{7365, 237, 10391, 237, 41152, 7365, 111, 7365, 124, 7906, 240, 178, 239, 230}, decode: "こんにちは世界"},
	{text: "你好，世界", ids: []int64{18645, 250, 48392, 138, 12831, 7906, 240, 178, 239, 230}, decode: "你好，世界"},
	{text: "I love 🦀 and 🚀!", ids: []int64{57, 2606, 15107, 116, 218, 284, 15107, 244, 218, 17}, decode: "I love 🦀 and 🚀!"},
	{text: "Hello 世界, this is a test", ids: []int64{19556, 216, 7906, 240, 178, 239, 230, 28, 451, 314, 253, 1028}, decode: "Hello 世界, this is a test"},
	{text: "<|im_start|>user\nHi there<|im_end|>", ids: []int64{1, 4093, 198, 26843, 665, 2}, decode: "user\nHi there"},
	{text: "trailing<|endoftext|>text", ids: []int64{4861, 4966, 0, 2692}, decode: "trailingtext"},
	{text: "café", ids: []int64{83, 1939, 2756}, decode: "café"},
	{text: "café", ids: []int64{83, 9980, 151, 219}, decode: "café"},
	{text: "$3.50 €4 £5 ¥6", ids: []int64{20, 35, 30, 37, 32, 24927, 36, 10257, 37, 3351, 115, 38}, decode: "$3.50 €4 £5 ¥6"},
	{text: "supercalifragilisticexpialidocious", ids: []int64{14174, 5020, 342, 1808, 301, 40482, 104, 96, 409, 311, 42288}, decode: "supercalifragilisticexpialidocious"},
	{text: "a", ids: []int64{81}, decode: "a"},
	{text: "12345", ids: []int64{33, 34, 35, 36, 37}, decode: "12345"},
	{text: "'quoted' \"speech\" (parens) [brackets] {braces}", ids: []int64{23, 385, 5036, 23, 476, 37525, 18, 365, 7126, 5400, 25, 933, 6838, 936, 1175, 77, 1662, 6838, 561, 109}, decode: "'quoted' \"speech\" (parens) [brackets] {braces}"},
	{text: "State-of-the-art don'ts isn't it?", ids: []int64{10024, 29, 1714, 29, 1195, 29, 434, 1326, 982, 99, 3247, 982, 357, 47}, decode: "State-of-the-art don'ts isn't it?"},
	{text: "email@example.com and https://example.com/a?b=c&d=e", ids: []int64{10349, 48, 7434, 30, 824, 284, 5141, 1742, 7434, 30, 824, 31, 81, 47, 82, 45, 83, 22, 84, 45, 85}, decode: "email@example.com and https://example.com/a?b=c&d=e"},
}

// TestHuggingFaceByteLevelTokenizerPinnedParity adalah gerbang
// paritas T32.3 terhadap tokenizer.json terpin SmolLM2. Test ini
// env-gated seperti kualifikasi checkpoint GGUF TASK_30: atur
// GOTORCH_SMOLLM2_TOKENIZER_JSON ke berkas tokenizer.json terpin
// revisi 83212e1e untuk menjalankannya; tanpa variabel itu test
// dilewati (CI tidak mengunduh berkas eksternal).
func TestHuggingFaceByteLevelTokenizerPinnedParity(t *testing.T) {
	path := os.Getenv("GOTORCH_SMOLLM2_TOKENIZER_JSON")
	if path == "" {
		t.Skip("GOTORCH_SMOLLM2_TOKENIZER_JSON not set; pinned tokenizer parity fixture skipped")
	}
	tokenizer, err := LoadHuggingFaceByteLevelTokenizerFile(path)
	if err != nil {
		t.Fatalf("load pinned tokenizer.json: %v", err)
	}
	if tokenizer.VocabSize() != 49152 {
		t.Fatalf("pinned vocab size = %d, want 49152", tokenizer.VocabSize())
	}
	specials := tokenizer.SpecialTokens()
	for token, wantID := range map[string]int64{"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2} {
		if specials[token] != wantID {
			t.Fatalf("special token %q id = %d, want %d", token, specials[token], wantID)
		}
	}
	ctx := context.Background()
	for _, fixture := range hfPinnedParityFixtures {
		enc, err := tokenizer.Encode(ctx, fixture.text)
		if err != nil {
			t.Fatalf("Encode(%q): %v", fixture.text, err)
		}
		if !hfIDsEqual(enc.IDs(), fixture.ids) {
			t.Fatalf("Encode(%q) ids mismatch:\n got %v\nwant %v", fixture.text, enc.IDs(), fixture.ids)
		}
		var previousEnd int64
		for _, offset := range enc.Offsets() {
			if offset[0] < previousEnd || offset[1] < offset[0] || offset[1] > int64(len(fixture.text)) {
				t.Fatalf("Encode(%q) offsets not monotonic/in-range: %v textlen=%d", fixture.text, enc.Offsets(), len(fixture.text))
			}
			previousEnd = offset[1]
		}
		decoded, err := tokenizer.Decode(ctx, fixture.ids)
		if err != nil {
			t.Fatalf("Decode(%q ids): %v", fixture.text, err)
		}
		if decoded != fixture.decode {
			t.Fatalf("Decode(%q) = %q, want %q", fixture.text, decoded, fixture.decode)
		}
	}
}
