package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/machine"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestMain(m *testing.M) {
	if err := machine.Check(); err != nil {
		fmt.Fprintln(os.Stderr, "machine check failed:", err)
		os.Exit(1)
	}
	os.Exit(m.Run())
}

const t34ConfigJSON = `{
  "architectures": ["LlamaForCausalLM"],
  "model_type": "llama",
  "vocab_size": 260,
  "hidden_size": 8,
  "intermediate_size": 16,
  "num_attention_heads": 2,
  "num_hidden_layers": 2,
  "num_key_value_heads": 1,
  "max_position_embeddings": 128,
  "rope_theta": 10000.0,
  "tie_word_embeddings": true,
  "hidden_act": "silu",
  "rms_norm_eps": 0.00001,
  "torch_dtype": "float32",
  "bos_token_id": 256,
  "eos_token_id": 257,
  "pad_token_id": 257
}`

const t34GenerationJSON = `{
  "bos_token_id": 256,
  "eos_token_id": 257,
  "pad_token_id": 257,
  "do_sample": false
}`

func writeTinyCheckpointDir(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(t34ConfigJSON), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "generation_config.json"), []byte(t34GenerationJSON), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), t34TokenizerJSON(t), 0o600); err != nil {
		t.Fatal(err)
	}
	entries := t34Entries(t)
	defer func() {
		for _, e := range entries {
			_ = e.Tensor.Close()
		}
	}()
	if err := interop.WriteSafetensorsFile(filepath.Join(dir, "model.safetensors"), entries, nil, interop.DefaultSafetensorsLimits()); err != nil {
		t.Fatal(err)
	}
	return dir
}

func t34TokenizerJSON(t *testing.T) []byte {
	t.Helper()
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
	vocab := make(map[string]int64, 260)
	for b := 0; b < 256; b++ {
		vocab[string(alphabet[b])] = int64(b)
	}
	vocab["<|im_start|>"] = 256
	vocab["<|im_end|>"] = 257
	vocab["<|endoftext|>"] = 258
	vocab["Ġa"] = 259
	doc := map[string]any{
		"version": "1.0",
		"added_tokens": []map[string]any{
			{"id": 256, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
			{"id": 257, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
			{"id": 258, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
		},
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
	return raw
}

func t34Entries(t *testing.T) []interop.SafetensorsWriteEntry {
	t.Helper()
	var entries []interop.SafetensorsWriteEntry
	add := func(name string, dims []int64, seed int) {
		count := 1
		for _, d := range dims {
			count *= int(d)
		}
		values := make([]float32, count)
		for i := range values {
			values[i] = float32(math.Sin(float64(i*31+seed*101)) * 0.05)
		}
		tt, err := tensor.From(values, dims...)
		if err != nil {
			t.Fatal(err)
		}
		entries = append(entries, interop.SafetensorsWriteEntry{Name: name, Tensor: tt})
	}
	add("model.embed_tokens.weight", []int64{260, 8}, 1)
	add("model.norm.weight", []int64{8}, 2)
	for layer := 0; layer < 2; layer++ {
		prefix := fmt.Sprintf("model.layers.%d.", layer)
		base := 10 + layer*10
		add(prefix+"self_attn.q_proj.weight", []int64{8, 8}, base)
		add(prefix+"self_attn.k_proj.weight", []int64{4, 8}, base+1)
		add(prefix+"self_attn.v_proj.weight", []int64{4, 8}, base+2)
		add(prefix+"self_attn.o_proj.weight", []int64{8, 8}, base+3)
		add(prefix+"input_layernorm.weight", []int64{8}, base+4)
		add(prefix+"post_attention_layernorm.weight", []int64{8}, base+5)
		add(prefix+"mlp.gate_proj.weight", []int64{16, 8}, base+6)
		add(prefix+"mlp.up_proj.weight", []int64{16, 8}, base+7)
		add(prefix+"mlp.down_proj.weight", []int64{8, 16}, base+8)
	}
	return entries
}

func TestSFTCLIEndToEnd(t *testing.T) {
	dir := writeTinyCheckpointDir(t)
	datasetPath := filepath.Join(t.TempDir(), "data.jsonl")
	dataset := "{\"instruction\":\"Say the number one.\",\"input\":\"\",\"output\":\"One.\"}\n" +
		"{\"instruction\":\"Add one and one.\",\"input\":\"\",\"output\":\"Two.\"}\n"
	if err := os.WriteFile(datasetPath, []byte(dataset), 0o600); err != nil {
		t.Fatal(err)
	}
	outPath := filepath.Join(t.TempDir(), "sft-checkpoint.bin")
	var stdout bytes.Buffer
	err := run(context.Background(), []string{
		"-checkpoint-dir", dir,
		"-tokenizer", filepath.Join(dir, "tokenizer.json"),
		"-dataset", datasetPath,
		"-out", outPath,
		"-epochs", "30",
		"-batch-size", "1",
		"-lr", "0.05",
		"-tokenizer-revision", "synthetic-t34/1",
		"-source-revision", "t34-tiny-rev",
	}, &stdout)
	if err != nil {
		t.Fatalf("run: %v\noutput:\n%s", err, stdout.String())
	}
	output := stdout.String()
	t.Logf("cli output:\n%s", output)
	for _, want := range []string{"model architecture=llama", "epoch 1 loss=", "epoch 30 loss=", "checkpoint saved", "reloaded=true eval_loss=", "inference continuation="} {
		if !strings.Contains(output, want) {
			t.Fatalf("output tidak mengandung %q:\n%s", want, output)
		}
	}
	info, err := os.Stat(outPath)
	if err != nil || info.Size() == 0 {
		t.Fatalf("checkpoint output hilang/kosong: %v", err)
	}
	var losses []float64
	for _, line := range strings.Split(output, "\n") {
		if strings.HasPrefix(line, "epoch ") {
			fields := strings.Fields(line)
			for _, f := range fields {
				if strings.HasPrefix(f, "loss=") {
					v, err := strconv.ParseFloat(strings.TrimPrefix(f, "loss="), 64)
					if err != nil {
						t.Fatal(err)
					}
					losses = append(losses, v)
				}
			}
		}
	}
	if len(losses) != 30 {
		t.Fatalf("epochs parsed=%d want 30", len(losses))
	}
	if !(losses[29] < losses[0]) {
		t.Fatalf("loss tidak menurun: first=%g final=%g", losses[0], losses[29])
	}
}

func TestRunRejectsMissingFlags(t *testing.T) {
	var stdout bytes.Buffer
	if err := run(context.Background(), nil, &stdout); err == nil {
		t.Fatal("tanpa flag wajib harus error")
	}
}

func TestRunHelp(t *testing.T) {
	var stdout bytes.Buffer
	if err := run(context.Background(), []string{"-h"}, &stdout); err != nil {
		t.Fatalf("help err=%v", err)
	}
	if !strings.Contains(stdout.String(), "Usage of sft") {
		t.Fatalf("help tidak tercetak: %q", stdout.String())
	}
}
