# `cmd/sft` executable

> Status: `Implemented` · Path: `cmd/sft/main.go`

## Summary

End-to-end causal-LM supervised fine-tuning in pure Go: loads a Hugging Face SafeTensors checkpoint through the qualified TASK_32 loader, trains on JSONL instruction records rendered with a versioned chat template, writes a resumable training checkpoint, then reloads the resulting model for evaluation and a short greedy continuation. The dataset collate emits position-aligned `-100`-ignore labels; the trainer's causal loss scores each label from the previous position's logits.

## Usage

```bash
go run ./cmd/sft \
  -checkpoint-dir /path/to/hf-snapshot \
  -tokenizer /path/to/tokenizer.json \
  -dataset data.jsonl \
  -out sft-checkpoint.bin \
  -epochs 2 -lr 0.01 \
  -tokenizer-revision <tokenizer-revision>
```

Required flags: `-checkpoint-dir` (snapshot directory with `config.json` and `model.safetensors`), `-tokenizer` (ByteLevel `tokenizer.json`), `-dataset` (JSONL with `instruction`/`input`/`output` per line), `-out` (training checkpoint path), `-tokenizer-revision` (explicit tokenizer identity stored in the checkpoint). Optional: `-epochs`, `-lr`, `-seed`, `-batch-size`, `-accum-steps`, `-max-len`, `-template` (`chatml/1` default, `llama3/1` also supported), `-source-revision` (defaults to the checkpoint directory base name). Over-limit or malformed dataset records are rejected by the collate, not truncated.

Output lines: `model architecture=...`, one `epoch N loss=...` per epoch, `checkpoint saved path=...`, `reloaded=true eval_loss=...`, and `inference continuation="..."` from greedy decoding of the first dataset prompt on the reloaded model. The end-to-end flow is covered by `TestSFTCLIEndToEnd` in `cmd/sft`, which generates a tiny tied Llama checkpoint fixture in a temp directory (no network, no Python).

## Contracts

- Loading is strict: a missing/incompatible weight, vocabulary, or special token fails before any model is published; the training checkpoint identity (source revision, tokenizer revision, template version, architecture) must match on restore or restore is rejected before any live state changes.
- Training uses the eager forward/backward path only (float32 target). Packed forward-only heads/embeddings are rejected.
- The training checkpoint restores model, optimizer (including learning rate), scheduler, sampler, recipe RNG, and progress. Tape gradients and open accumulation groups are not restored; checkpoints are taken only between `Train` calls at optimizer-step boundaries.
- The reloaded model is a fresh load plus `Restore`; evaluation and greedy inference run on those restored weights.

## Limitations

- Float32 only; no mixed precision, compiled backward, or distributed training is claimed.
- Tape graph nodes accumulate until the tape is closed (about 151 nodes/step on the tiny qualification fixture); very long runs need the future autograd pruning work.
- `-dataset` materializes up to 1M records in memory (bounded by the data-engine source-dataset contract).
- Loss decrease on a tiny fixture proves memorization capacity of the path, not general model quality.

## See also

- [`training` package](training.md)
- [`optim` package](optim.md)
- [`cmd/dpo` example](cmd-dpo.md)
