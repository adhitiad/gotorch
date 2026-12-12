package interop

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// Fixture config ini mereproduksi field dan nilai config.json terpin
// HuggingFaceTB/SmolLM2-135M-Instruct revisi 83212e1e (audit T32.0 §5)
// sebagai string statis; tidak ada unduhan saat test berjalan.
const smolLM2PinnedConfigJSON = `{
  "architectures": ["LlamaForCausalLM"],
  "attention_bias": false,
  "attention_dropout": 0.0,
  "bos_token_id": 1,
  "eos_token_id": 2,
  "hidden_act": "silu",
  "hidden_size": 576,
  "initializer_range": 0.041666666666666664,
  "intermediate_size": 1536,
  "is_llama_config": true,
  "max_position_embeddings": 8192,
  "mlp_bias": false,
  "model_type": "llama",
  "num_attention_heads": 9,
  "num_hidden_layers": 30,
  "num_key_value_heads": 3,
  "pad_token_id": 2,
  "pretraining_tp": 1,
  "rms_norm_eps": 1e-05,
  "rope_interleaved": false,
  "rope_scaling": null,
  "rope_theta": 100000,
  "tie_word_embeddings": true,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.42.3",
  "transformers.js_config": {"kv_cache_dtype": {"q4f16": "float16", "fp16": "float16"}},
  "use_cache": true,
  "vocab_size": 49152
}`

func TestHuggingFaceConfigPinnedSmolLM2Schema(t *testing.T) {
	config := parseHuggingFaceTestConfig(t, smolLM2PinnedConfigJSON)
	// Field dinyatakan eksplisit pada config terpin, jadi Has harus
	// true sementara nilai efektifnya false.
	if !config.HasAttentionBias || config.AttentionBias {
		t.Fatalf("pinned attention_bias = has=%v value=%v, want explicit false", config.HasAttentionBias, config.AttentionBias)
	}
	if !config.HasMLPBias || config.MLPBias {
		t.Fatalf("pinned mlp_bias = has=%v value=%v, want explicit false", config.HasMLPBias, config.MLPBias)
	}
	if config.AttentionDropout != 0 || config.RopeInterleaved {
		t.Fatalf("pinned dropout/interleaved = %v/%v, want 0/false", config.AttentionDropout, config.RopeInterleaved)
	}
	if config.GoTorchDType != dtype.BFloat16 || config.VocabSize != 49152 || config.HiddenSize != 576 ||
		config.NumAttentionHeads != 9 || config.NumKeyValueHeads != 3 || config.NumHiddenLayers != 30 ||
		config.RoPETheta != 100000 || !config.TieWordEmbeddings {
		t.Fatalf("pinned config dims/dtype mismatch: %+v", config)
	}
	plan, err := ResolveHuggingFacePlan(config, nil)
	if err != nil {
		t.Fatalf("ResolveHuggingFacePlan(pinned): %v", err)
	}
	if plan.ModelDim != 576 || plan.HiddenDim != 1536 || plan.QueryHeads != 9 || plan.KeyValueHeads != 3 ||
		plan.HeadDim != 64 || plan.Layers != 30 || plan.VocabularySize != 49152 || !plan.TieWordEmbeddings {
		t.Fatalf("pinned plan = %+v", plan)
	}

	absent := parseHuggingFaceTestConfig(t, validHuggingFaceConfigJSON)
	if absent.HasAttentionBias || absent.AttentionBias || absent.HasMLPBias || absent.MLPBias {
		t.Fatalf("absent bias fields must default to undeclared false: %+v", absent)
	}
}

func TestHuggingFaceConfigSchemaPolicyRejections(t *testing.T) {
	replaceOnce := func(old, new string) string {
		return strings.Replace(smolLM2PinnedConfigJSON, old, new, 1)
	}
	t.Run("attention bias true parses and plans (builder supports biased qkv)", func(t *testing.T) {
		config := parseHuggingFaceTestConfig(t, replaceOnce(`"attention_bias": false`, `"attention_bias": true`))
		plan, err := ResolveHuggingFacePlan(config, nil)
		if err != nil {
			t.Fatalf("plan error = %v, want nil (attention bias supported since T41.4)", err)
		}
		if !plan.AttentionBias {
			t.Fatalf("plan.AttentionBias = false, want true")
		}
	})
	t.Run("mlp bias true parses but plan rejects", func(t *testing.T) {
		config := parseHuggingFaceTestConfig(t, replaceOnce(`"mlp_bias": false`, `"mlp_bias": true`))
		if _, err := ResolveHuggingFacePlan(config, nil); !errors.Is(err, errs.ErrUnsupportedOperation) {
			t.Fatalf("plan error = %v, want ErrUnsupportedOperation", err)
		}
	})
	t.Run("rope interleaved rejected at parse", func(t *testing.T) {
		_, err := ParseHuggingFaceConfig([]byte(replaceOnce(`"rope_interleaved": false`, `"rope_interleaved": true`)), DefaultHuggingFaceLimits())
		if !errors.Is(err, errs.ErrUnsupportedOperation) {
			t.Fatalf("parse error = %v, want ErrUnsupportedOperation", err)
		}
	})
	t.Run("rope scaling object rejected", func(t *testing.T) {
		_, err := ParseHuggingFaceConfig([]byte(replaceOnce(`"rope_scaling": null`, `"rope_scaling": {"type": "linear", "factor": 8.0}`)), DefaultHuggingFaceLimits())
		if !errors.Is(err, errs.ErrUnsupportedOperation) {
			t.Fatalf("parse error = %v, want ErrUnsupportedOperation", err)
		}
	})
	t.Run("negative attention dropout rejected", func(t *testing.T) {
		_, err := ParseHuggingFaceConfig([]byte(replaceOnce(`"attention_dropout": 0.0`, `"attention_dropout": -0.5`)), DefaultHuggingFaceLimits())
		if !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("parse error = %v, want ErrInvalidArgument", err)
		}
	})
	t.Run("unknown field still rejected", func(t *testing.T) {
		_, err := ParseHuggingFaceConfig([]byte(replaceOnce(`"use_cache": true,`, `"future_field": 1, "use_cache": true,`)), DefaultHuggingFaceLimits())
		if !errors.Is(err, errs.ErrUnsupportedOperation) {
			t.Fatalf("parse error = %v, want ErrUnsupportedOperation", err)
		}
	})
}

func TestCheckpointTieExpectedKeysAndDTypePolicy(t *testing.T) {
	tieTrue := new(bool)
	*tieTrue = true
	tieFalse := new(bool)

	cases := []struct {
		name      string
		hasConfig bool
		configTie bool
		hasLMHead bool
		override  *bool
		wantTied  bool
		wantErr   bool
	}{
		{name: "absence rule tied", hasLMHead: false, wantTied: true},
		{name: "absence rule untied", hasLMHead: true, wantTied: false},
		{name: "config tied without lm head", hasConfig: true, configTie: true, wantTied: true},
		{name: "config untied with lm head", hasConfig: true, configTie: false, hasLMHead: true, wantTied: false},
		{name: "override untied wins over config", hasConfig: true, configTie: true, wantTied: false, override: tieFalse},
		{name: "override tied without lm head", hasLMHead: false, wantTied: true, override: tieTrue},
		{name: "config tied with lm head conflicts", hasConfig: true, configTie: true, hasLMHead: true, wantErr: true},
		{name: "override tied with lm head conflicts", hasLMHead: true, override: tieTrue, wantErr: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ResolveCheckpointTiedWeights(tc.hasConfig, tc.configTie, tc.hasLMHead, tc.override)
			if tc.wantErr {
				if !errors.Is(err, errs.ErrInvalidArgument) {
					t.Fatalf("ResolveCheckpointTiedWeights error = %v, want ErrInvalidArgument", err)
				}
				return
			}
			if err != nil || got != tc.wantTied {
				t.Fatalf("ResolveCheckpointTiedWeights = %v, %v; want %v", got, err, tc.wantTied)
			}
		})
	}

	nameMap := map[string]string{
		"embedding.weight":  "model.embed",
		"final_norm.weight": "model.norm",
		"lm_head.weight":    "model.lm_head.linear",
	}
	untied, err := ExpectedCheckpointKeys(nameMap, false)
	if err != nil {
		t.Fatal(err)
	}
	wantUntied := []string{"lm_head.weight", "model.embed_tokens.weight", "model.norm.weight"}
	if strings.Join(untied, ",") != strings.Join(wantUntied, ",") {
		t.Fatalf("untied expected keys = %v, want %v", untied, wantUntied)
	}
	tiedKeys, err := ExpectedCheckpointKeys(nameMap, true)
	if err != nil {
		t.Fatal(err)
	}
	wantTied := []string{"model.embed_tokens.weight", "model.norm.weight"}
	if strings.Join(tiedKeys, ",") != strings.Join(wantTied, ",") {
		t.Fatalf("tied expected keys = %v, want %v", tiedKeys, wantTied)
	}
	if _, err := ExpectedCheckpointKeys(map[string]string{"unknown.weight": "model.x"}, false); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("unmappable logical parameter error = %v, want ErrInvalidState", err)
	}

	for _, tc := range []struct {
		source, target dtype.DType
		want           bool
	}{
		{dtype.Float16, dtype.Float32, true},
		{dtype.BFloat16, dtype.Float64, true},
		{dtype.Float64, dtype.Float32, true},
		{dtype.Float32, dtype.Float64, true},
		{dtype.Float32, dtype.Float32, true},
		{dtype.Int32, dtype.Float32, false},
		{dtype.Float32, dtype.Int32, false},
		{dtype.Invalid, dtype.Float32, false},
		{dtype.Float16, dtype.Int16, false},
	} {
		if got := CheckpointDTypeConversionAllowed(tc.source, tc.target); got != tc.want {
			t.Fatalf("conversion %s->%s allowed = %v, want %v", tc.source, tc.target, got, tc.want)
		}
	}

	if mode, err := CheckpointLoadMode("").Normalized(); err != nil || mode != CheckpointLoadStrict {
		t.Fatalf("empty mode normalized = %q, %v; want strict", mode, err)
	}
	if _, err := CheckpointLoadMode("yolo").Normalized(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("bogus mode error = %v, want ErrInvalidArgument", err)
	}
}

func TestBuildAndLoadDecoderOnlyPermissiveMode(t *testing.T) {
	plan := tinyLlamaPlan(t, nil)

	t.Run("unexpected tensor ignored only in permissive", func(t *testing.T) {
		dir := t.TempDir()
		entries := hfEntries(t, true, false)
		defer closeEntries(entries)
		entries = append(entries, SafetensorsWriteEntry{Name: "model.extra.weight", Tensor: seqF32Tensor(t, []int64{2}, 99)})
		index := writeTwoShards(t, dir, entries)
		model, report, err := BuildAndLoadDecoderOnlyModel(context.Background(), plan, dir, index, ModelBuildOptions{LoadMode: CheckpointLoadPermissive})
		if err != nil {
			t.Fatalf("permissive build with extra tensor: %v", err)
		}
		defer model.Close()
		if report.LoadMode != "permissive" || report.LoadedKeys != 21 {
			t.Fatalf("permissive report = %+v, want load_mode permissive and 21 loaded keys", report)
		}
	})

	t.Run("missing tensor still fails in permissive", func(t *testing.T) {
		dir := t.TempDir()
		entries := hfEntries(t, true, false)
		trimmed := entries[:len(entries)-1]
		index := writeTwoShards(t, dir, trimmed)
		closeEntries(entries)
		model, _, err := BuildAndLoadDecoderOnlyModel(context.Background(), plan, dir, index, ModelBuildOptions{LoadMode: CheckpointLoadPermissive})
		if model != nil {
			_ = model.Close()
			t.Fatal("permissive build with missing tensor must not publish a model")
		}
		if err == nil || !strings.Contains(err.Error(), "missing checkpoint keys") || !strings.Contains(err.Error(), "model.layers.1.mlp.down_proj.weight") {
			t.Fatalf("permissive missing error = %v, want actionable missing-key error", err)
		}
	})

	t.Run("manual bias plan requires bias tensors (strict missing keys)", func(t *testing.T) {
		dir := t.TempDir()
		entries := hfEntries(t, true, false)
		defer closeEntries(entries)
		index := writeTwoShards(t, dir, entries)
		biased := tinyLlamaPlan(t, nil)
		biased.AttentionBias = true
		_, _, err := BuildAndLoadDecoderOnlyModel(context.Background(), biased, dir, index, ModelBuildOptions{})
		if err == nil || !strings.Contains(err.Error(), "missing") {
			t.Fatalf("biased plan without bias tensors error = %v, want strict missing-key error", err)
		}
		if errors.Is(err, errs.ErrUnsupportedOperation) {
			t.Fatalf("biased plan error must not be unsupported anymore: %v", err)
		}
	})

	t.Run("invalid load mode rejected", func(t *testing.T) {
		dir := t.TempDir()
		entries := hfEntries(t, true, false)
		defer closeEntries(entries)
		index := writeTwoShards(t, dir, entries)
		if _, _, err := BuildAndLoadDecoderOnlyModel(context.Background(), tinyLlamaPlan(t, nil), dir, index, ModelBuildOptions{LoadMode: "yolo"}); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("invalid mode error = %v, want ErrInvalidArgument", err)
		}
	})
}

// TestBuilderAttentionBiasFromCheckpointWeights memverifikasi keputusan
// bias dari tensor checkpoint: bias hadir tanpa deklarasi config memuat
// sukses, sedangkan attention_bias=false eksplisit yang bertentangan
// dengan tensor bias ditolak sebagai konflik.
func TestBuilderAttentionBiasFromCheckpointWeights(t *testing.T) {
	addBiases := func(entries []SafetensorsWriteEntry) []SafetensorsWriteEntry {
		for layer := 0; layer < 2; layer++ {
			prefix := fmt.Sprintf("model.layers.%d.", layer)
			entries = append(entries,
				SafetensorsWriteEntry{Name: prefix + "self_attn.q_proj.bias", Tensor: seqF32Tensor(t, []int64{8}, 30)},
				SafetensorsWriteEntry{Name: prefix + "self_attn.k_proj.bias", Tensor: seqF32Tensor(t, []int64{4}, 31)},
				SafetensorsWriteEntry{Name: prefix + "self_attn.v_proj.bias", Tensor: seqF32Tensor(t, []int64{4}, 32)},
			)
		}
		return entries
	}

	t.Run("absent declaration with bias tensors loads", func(t *testing.T) {
		dir := t.TempDir()
		entries := addBiases(hfEntries(t, true, false))
		defer closeEntries(entries)
		index := writeTwoShards(t, dir, entries)
		plan := tinyLlamaPlan(t, nil)
		plan.AttentionBias = false
		plan.HasAttentionBias = false
		model, _, err := BuildAndLoadDecoderOnlyModel(context.Background(), plan, dir, index, ModelBuildOptions{})
		if err != nil {
			t.Fatalf("absent declaration + bias tensors: %v", err)
		}
		defer model.Close()
		if _, ok := model.ParameterNameMap()["layers.0.attention.query.bias"]; !ok {
			t.Fatalf("query bias parameter missing after biased load: %v", model.ParameterNameMap())
		}
	})
	t.Run("explicit false with bias tensors conflicts", func(t *testing.T) {
		dir := t.TempDir()
		entries := addBiases(hfEntries(t, true, false))
		defer closeEntries(entries)
		index := writeTwoShards(t, dir, entries)
		plan := tinyLlamaPlan(t, nil)
		plan.AttentionBias = false
		plan.HasAttentionBias = true
		if _, _, err := BuildAndLoadDecoderOnlyModel(context.Background(), plan, dir, index, ModelBuildOptions{}); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("explicit false + bias tensors error = %v, want ErrInvalidArgument conflict", err)
		}
	})
}
