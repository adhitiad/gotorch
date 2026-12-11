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
			name: "mlp",
			args: []string{"mlp"},
			want: "stage=1 epochs=12 first_loss=545.1608 final_loss=2.9413\n" +
				"stage=2 eval_loss=0.7842 decreased=true\n" +
				"stage=3 resumed=true restored_eval_loss=0.7842\n",
		},
		{
			name: "transformer",
			args: []string{"transformer"},
			// Nilai T34.2: loss kausal bergeser yang benar menggantikan
			// angka loss lama yang terlatih pada posisi token itu sendiri.
			want: "stage=1 epochs=4 first_loss=4.6269 final_loss=0.8385\n" +
				"stage=2 eval_loss=0.5249\n",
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

func TestCompiledExampleOutput(t *testing.T) {
	var out bytes.Buffer
	if err := run([]string{"compiled"}, &out); err != nil {
		t.Fatalf("run(compiled): %v", err)
	}
	want := "stage=1 graph=compiled-example nodes=4\n" +
		"stage=2 compiled_output_id=7 values=[0 0]\n" +
		"stage=3 eager_values=[0 0] match=true\n"
	if got := out.String(); got != want {
		t.Fatalf("unexpected output\nwant:\n%s\n got:\n%s", want, got)
	}
}

func TestInteropExampleOutput(t *testing.T) {
	var out bytes.Buffer
	if err := run([]string{"interop"}, &out); err != nil {
		t.Fatalf("run(interop): %v", err)
	}
	want := "stage=1 format=onnx bytes=96\n" +
		"stage=2 graph=interop-example inputs=2 outputs=1 nodes=1\n" +
		"stage=3 node[0]=Add\n"
	if got := out.String(); got != want {
		t.Fatalf("unexpected output\nwant:\n%s\n got:\n%s", want, got)
	}
}

func TestBackendExampleOutput(t *testing.T) {
	var out bytes.Buffer
	if err := run([]string{"backend"}, &out); err != nil {
		t.Fatalf("run(backend): %v", err)
	}
	got := out.String()
	for _, want := range []string{
		"stage=1 backends=",
		"stage=1 backend[0]=",
		"stage=2 op=add selected=",
		"stage=3 output=[6 8 10 12]\n",
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("output missing %q\n%s", want, got)
		}
	}
}

func TestAllAdvertisedExamplesRun(t *testing.T) {
	// Compatibility smoke: setiap contoh yang diiklankan di help harus dapat dijalankan.
	for _, name := range []string{"inference", "training", "distributed", "compiled", "interop", "backend", "workflow", "rag"} {
		t.Run(name, func(t *testing.T) {
			var out bytes.Buffer
			if err := run([]string{name}, &out); err != nil {
				t.Fatalf("run(%s): %v", name, err)
			}
			if out.Len() == 0 {
				t.Fatalf("example %s produced empty output", name)
			}
		})
	}
}

func TestArchExampleOutput(t *testing.T) {
	var out bytes.Buffer
	if err := run([]string{"arch"}, &out); err != nil {
		t.Fatalf("run(arch): %v", err)
	}
	got := out.String()
	for _, want := range []string{
		"arch=llama status=experimental",
		"arch=gpt2 status=planned",
		"arch=bert status=planned",
		"lookup=llama found=true status=experimental",
		"lookup=unknown-arch found=false",
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("output missing %q:\n%s", want, got)
		}
	}
}

func TestWorkflowExampleOutput(t *testing.T) {
	var out bytes.Buffer
	if err := run([]string{"workflow"}, &out); err != nil {
		t.Fatalf("run(workflow): %v", err)
	}
	want := "stage=1 workflow=tool-workflow nodes=2 order=shout,resp\n" +
		"event seq=1 node=shout kind=tool phase=start category=node reason=\n" +
		"event seq=2 node=shout kind=tool phase=finish category=node reason=\n" +
		"event seq=3 node=resp kind=response phase=start category=node reason=\n" +
		"event seq=4 node=resp kind=response phase=finish category=node reason=\n" +
		"event seq=5 node= kind= phase=terminal category=terminal reason=completed\n" +
		"stage=2 status=completed result=HELLO WORKFLOW steps=2\n" +
		"stage=3 events=5 terminal=completed category_terminal=1\n"
	if got := out.String(); got != want {
		t.Fatalf("unexpected output\nwant:\n%s\n got:\n%s", want, got)
	}
}

func TestRAGExampleOutput(t *testing.T) {
	var out bytes.Buffer
	if err := run([]string{"rag"}, &out); err != nil {
		t.Fatalf("run(rag): %v", err)
	}
	got := out.String()
	for _, want := range []string{
		"stage=1 document=demo-doc revision=demo-doc@",
		"chunks=1 indexed=1\n",
		"stage=2 answer=\"Cats are small domesticated mammals.\" abstained=false hits=1\n",
		"stage=3 citation chunk=demo-doc@",
		"document=demo-doc revision=demo-doc@",
		"span=0:68\n",
		"stage=4 grounding=supported claims=1\n",
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("output missing %q:\n%s", want, got)
		}
	}
	// Contoh tidak boleh membocorkan prompt lengkap ke stdout contoh
	// (jawaban ter-grounding dan sitasi saja yang dicetak).
	if strings.Contains(got, "They sleep for most of the day") {
		t.Fatalf("output contoh membocorkan teks dokumen penuh:\n%s", got)
	}
}

func TestBundleWorkflowExampleOutput(t *testing.T) {
	var out bytes.Buffer
	if err := run([]string{"bundle"}, &out); err != nil {
		t.Fatalf("run(bundle): %v", err)
	}
	got := out.String()
	for _, want := range []string{
		"stage=verify ok=true arch=llama dtype=float32",
		"stage=generate prompt_tokens=4 generated_tokens=2",
		"stage=fine_tune status=skipped reason=not_supported_in_this_bundle_workflow",
		"stage=serve status=200 has_output=true",
		"stage=export exported_bundle=true",
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("output missing %q:\n%s", want, got)
		}
	}
}
