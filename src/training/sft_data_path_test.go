package training

import (
	"context"
	"errors"
	"reflect"
	"testing"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
)

func newLabeledSFTLoader(t *testing.T, samples []data.Sample) *data.DataLoader {
	t.Helper()
	dataset := &recipeSliceDataset{samples: samples}
	t.Cleanup(func() { _ = dataset.Close() })
	sampler, err := data.NewSequentialSampler(int64(len(samples)))
	if err != nil {
		t.Fatal(err)
	}
	batcher, err := data.NewBatcher(2, data.KeepLast, data.DefaultCollate)
	if err != nil {
		t.Fatal(err)
	}
	loader, err := data.NewDataLoader(batcher, dataset, sampler, 1, 0)
	if err != nil {
		t.Fatal(err)
	}
	return loader
}

func TestT34CollectSFTSamplesFromLabels(t *testing.T) {
	ignore := data.LabelIgnoreIndex
	samples := []data.Sample{}
	raw := []map[string]any{
		{ // prompt [10,11], completion [12,13], padding 2
			"input_ids":      []int64{10, 11, 12, 13, 0, 0},
			"labels":         []int64{ignore, ignore, 12, 13, ignore, ignore},
			"loss_mask":      []bool{false, false, true, true, false, false},
			"attention_mask": []int64{1, 1, 1, 1, 0, 0},
			"prompt_len":     int64(2),
		},
		{ // prompt [20,21,22], completion [23]
			"input_ids":      []int64{20, 21, 22, 23},
			"labels":         []int64{ignore, ignore, ignore, 23},
			"loss_mask":      []bool{false, false, false, true},
			"attention_mask": []int64{1, 1, 1, 1},
			"prompt_len":     int64(3),
		},
	}
	for _, fields := range raw {
		sample, err := data.NewSample(fields)
		if err != nil {
			t.Fatal(err)
		}
		samples = append(samples, sample)
	}
	got, err := CollectSFTSamples(context.Background(), newLabeledSFTLoader(t, samples))
	if err != nil {
		t.Fatalf("CollectSFTSamples: %v", err)
	}
	want := []SFTSample{
		{InputIDs: []int64{10, 11}, TargetIDs: []int64{12, 13}},
		{InputIDs: []int64{20, 21, 22}, TargetIDs: []int64{23}},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("collected = %+v, want %+v", got, want)
	}
}

func TestT34CollectSFTSamplesRejectsInconsistentLabels(t *testing.T) {
	ignore := data.LabelIgnoreIndex
	cases := []struct {
		name   string
		fields map[string]any
	}{
		{"label completion tidak sama input", map[string]any{
			"input_ids": []int64{10, 11, 12}, "labels": []int64{ignore, 99, 12}, "prompt_len": int64(1),
		}},
		{"label prompt bukan ignore", map[string]any{
			"input_ids": []int64{10, 11, 12}, "labels": []int64{10, 11, 12}, "prompt_len": int64(2),
		}},
		{"prompt_len melebihi real", map[string]any{
			"input_ids": []int64{10, 11, 12}, "labels": []int64{ignore, ignore, 12},
			"attention_mask": []int64{1, 1, 0}, "prompt_len": int64(3),
		}},
		{"completion kosong", map[string]any{
			"input_ids": []int64{10, 11}, "labels": []int64{ignore, ignore}, "prompt_len": int64(2),
		}},
		{"panjang labels beda", map[string]any{
			"input_ids": []int64{10, 11, 12}, "labels": []int64{ignore, 12}, "prompt_len": int64(1),
		}},
	}
	for _, tc := range cases {
		sample, err := data.NewSample(tc.fields)
		if err != nil {
			t.Fatal(err)
		}
		_, err = CollectSFTSamples(context.Background(), newLabeledSFTLoader(t, []data.Sample{sample}))
		if !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("%s: err=%v, want ErrInvalidArgument", tc.name, err)
		}
	}
}
