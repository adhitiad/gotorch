package interop

import (
	"errors"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestParseHuggingFaceGenerationMetadata(t *testing.T) {
	metadata := parseHuggingFaceTestGeneration(t, validHuggingFaceGenerationJSON)
	if len(metadata.EOS) != 2 || metadata.EOS[1] != 3 || metadata.BOS[0] != 1 {
		t.Fatalf("unexpected token ids: %+v", metadata)
	}
	if !metadata.HasMaxLength || metadata.MaxLength != 2048 || !metadata.HasMaxNewTokens || metadata.MaxNewTokens != 128 {
		t.Fatalf("unexpected lengths: %+v", metadata)
	}
	if !metadata.HasDoSample || !metadata.DoSample || !metadata.HasTemperature || metadata.Temperature != 0.8 {
		t.Fatalf("unexpected sampling flags: %+v", metadata)
	}
	if !metadata.HasTopK || metadata.TopK != 50 || !metadata.HasTopP || metadata.TopP != 0.9 {
		t.Fatalf("unexpected top-k/top-p: %+v", metadata)
	}
	if !metadata.HasRepetitionPenalty || metadata.RepetitionPenalty != 1.1 || !metadata.HasNumReturnSequences || metadata.NumReturnSequences != 1 {
		t.Fatalf("unexpected penalty/sequences: %+v", metadata)
	}

	clone := metadata.Clone()
	clone.EOS[0] = 99
	clone.BOS[0] = 99
	if metadata.EOS[0] != 2 || metadata.BOS[0] != 1 {
		t.Fatal("Clone did not isolate generation slices")
	}
	if (*HuggingFaceGenerationMetadata)(nil).Clone() != nil {
		t.Fatal("nil metadata Clone should return nil")
	}
}

func TestParseHuggingFaceGenerationDefaults(t *testing.T) {
	metadata := parseHuggingFaceTestGeneration(t, `{}`)
	if metadata.HasMaxLength || metadata.HasMaxNewTokens || metadata.HasDoSample || metadata.HasTemperature {
		t.Fatalf("empty metadata should leave flags unset: %+v", metadata)
	}
}

func TestParseHuggingFaceGenerationRejectsUnsupportedInput(t *testing.T) {
	cases := []struct {
		name    string
		content string
		want    error
		limit   bool
	}{
		{"unknown field", strings.Replace(validHuggingFaceGenerationJSON, `"temperature": 0.8`, `"bad_words_ids": [1]`, 1), errs.ErrUnsupportedOperation, false},
		{"duplicate field", strings.Replace(validHuggingFaceGenerationJSON, `"temperature": 0.8`, `"temperature": 0.8, "temperature": 0.9`, 1), errs.ErrInvalidSerialization, false},
		{"trailing JSON", validHuggingFaceGenerationJSON + ` {}`, errs.ErrInvalidSerialization, false},
		{"negative temperature", strings.Replace(validHuggingFaceGenerationJSON, `"temperature": 0.8`, `"temperature": -0.1`, 1), errs.ErrInvalidArgument, false},
		{"top_p out of range", strings.Replace(validHuggingFaceGenerationJSON, `"top_p": 0.9`, `"top_p": 1.5`, 1), errs.ErrInvalidArgument, false},
		{"non-positive penalty", strings.Replace(validHuggingFaceGenerationJSON, `"repetition_penalty": 1.1`, `"repetition_penalty": 0`, 1), errs.ErrInvalidArgument, false},
		{"multiple sequences", strings.Replace(validHuggingFaceGenerationJSON, `"num_return_sequences": 1`, `"num_return_sequences": 2`, 1), errs.ErrUnsupportedOperation, false},
		{"negative token id", strings.Replace(validHuggingFaceGenerationJSON, `"bos_token_id": 1`, `"bos_token_id": -1`, 1), nil, true},
		{"negative max tokens", strings.Replace(validHuggingFaceGenerationJSON, `"max_new_tokens": 128`, `"max_new_tokens": -1`, 1), nil, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseHuggingFaceGeneration([]byte(tc.content), DefaultHuggingFaceLimits())
			if err == nil {
				t.Fatal("expected error")
			}
			if tc.limit {
				if !IsResourceLimit(err) {
					t.Fatalf("expected ResourceLimitError, got %v", err)
				}
				return
			}
			if !errors.Is(err, tc.want) {
				t.Fatalf("error = %v, want %v", err, tc.want)
			}
		})
	}
}

func TestParseHuggingFaceGenerationResourceLimits(t *testing.T) {
	cases := []struct {
		name    string
		limits  HuggingFaceLimits
		content string
	}{
		{"file bytes", func() HuggingFaceLimits { l := DefaultHuggingFaceLimits(); l.MaxFileBytes = 10; return l }(), validHuggingFaceGenerationJSON},
		{"object fields", func() HuggingFaceLimits { l := DefaultHuggingFaceLimits(); l.MaxObjectFields = 2; return l }(), validHuggingFaceGenerationJSON},
		{"array items", func() HuggingFaceLimits { l := DefaultHuggingFaceLimits(); l.MaxArrayItems = 1; return l }(), validHuggingFaceGenerationJSON},
		{"depth", func() HuggingFaceLimits { l := DefaultHuggingFaceLimits(); l.MaxDepth = 1; return l }(), strings.Replace(validHuggingFaceGenerationJSON, `"eos_token_id": [2, 3]`, `"eos_token_id": [[2, 3]]`, 1)},
		{"generation length", func() HuggingFaceLimits { l := DefaultHuggingFaceLimits(); l.MaxGenerationLength = 10; return l }(), validHuggingFaceGenerationJSON},
		{"token id", func() HuggingFaceLimits { l := DefaultHuggingFaceLimits(); l.MaxTokenID = 1; return l }(), validHuggingFaceGenerationJSON},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseHuggingFaceGeneration([]byte(tc.content), tc.limits)
			if !IsResourceLimit(err) {
				t.Fatalf("expected ResourceLimitError, got %v", err)
			}
		})
	}
}

func TestReadHuggingFaceGenerationFile(t *testing.T) {
	path := writeHuggingFaceTestFile(t, HuggingFaceGenerationFileName, validHuggingFaceGenerationJSON)
	metadata, err := ReadHuggingFaceGenerationFile(path, DefaultHuggingFaceLimits())
	if err != nil {
		t.Fatalf("ReadHuggingFaceGenerationFile: %v", err)
	}
	if metadata.MaxNewTokens != 128 {
		t.Fatalf("max_new_tokens = %d, want 128", metadata.MaxNewTokens)
	}

	limits := DefaultHuggingFaceLimits()
	limits.MaxFileBytes = 10
	if _, err := ReadHuggingFaceGenerationFile(path, limits); !IsResourceLimit(err) {
		t.Fatalf("expected ResourceLimitError, got %v", err)
	}
	missing := filepath.Join(t.TempDir(), "missing.json")
	if _, err := ReadHuggingFaceGenerationFile(missing, DefaultHuggingFaceLimits()); err == nil {
		t.Fatal("missing file should fail")
	}
}
