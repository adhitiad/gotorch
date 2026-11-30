package main

import (
	"bytes"
	"strings"
	"testing"
)

func TestExampleOutputs(t *testing.T) {
	tests := []struct {
		name string
		args []string
		want string
	}{
		{
			name: "inference",
			args: []string{"inference"},
			want: "stage=1 status=running workers=2 queue=4\n" +
				"stage=2 id=1 input=[1 2 3] output=2.5\n" +
				"stage=2 id=2 input=[0 1 -1] output=3.5\n" +
				"stage=2 id=3 input=[2 0 4] output=-1.5\n" +
				"stage=3 status=closed submitted=3 completed=3 failed=0 rejected=0 active=0\n",
		},
		{
			name: "training",
			args: []string{"training"},
			want: "stage=1 epochs=6 batches=4 learning_rate=0.1 seed=7\n" +
				"stage=2 epochs=6 final_loss=0.0001 converged=true\n" +
				"stage=3 resumed=true checkpoint_epoch=6 next_epoch=7\n" +
				"stage=4 restored_weight=2.0056 restored_bias=0.9881\n",
		},
		{
			name: "distributed",
			args: []string{"distributed"},
			want: "stage=1 run=example-run worker=worker-0 rank=0 world=2 added=true members=2 version=2\n" +
				"stage=2 limits_valid=true transport=noop peer=worker-1 authenticated=true\n" +
				"stage=2 strategy=contiguous indices=[0 1 2 3 4] ranges=0:4:1,4:4:1\n" +
				"stage=3 collective=all_reduce simulated=true bytes=4 dtype=float32 shape=[4]\n" +
				"stage=4 version=1 local_parameters=[1 2 3 4] local_optimizer=[0.1 0.2]\n" +
				"stage=5 checkpoint_batch=7 run=example-run rank=0 resumable=true shards=2 manifest_version=1\n",
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			var out bytes.Buffer
			if err := run(test.args, &out); err != nil {
				t.Fatalf("run(%v): %v", test.args, err)
			}
			if got := out.String(); got != test.want {
				t.Fatalf("unexpected output\nwant:\n%s\n got:\n%s", test.want, got)
			}
		})
	}
}

func TestRunHelp(t *testing.T) {
	var out bytes.Buffer
	if err := run([]string{"help"}, &out); err != nil {
		t.Fatalf("run(help): %v", err)
	}
	if out.String() != helpText {
		t.Fatalf("unexpected help output: %q", out.String())
	}
}

func TestRunRejectsInvalidArguments(t *testing.T) {
	tests := []struct {
		name string
		args []string
		want string
	}{
		{name: "empty", args: nil, want: "expected exactly one example name"},
		{name: "too many", args: []string{"inference", "training"}, want: "expected exactly one example name"},
		{name: "unknown", args: []string{"missing"}, want: `unknown example "missing"`},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			var out bytes.Buffer
			err := run(test.args, &out)
			if err == nil {
				t.Fatalf("run(%v) returned nil error", test.args)
			}
			if !strings.Contains(err.Error(), test.want) {
				t.Fatalf("error %q does not contain %q", err.Error(), test.want)
			}
			if out.Len() != 0 {
				t.Fatalf("unexpected output for invalid arguments: %q", out.String())
			}
		})
	}
}
