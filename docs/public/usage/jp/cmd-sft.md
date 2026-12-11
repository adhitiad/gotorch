# `cmd/sft` 実行可能ファイル

> ステータス: `Implemented（実装済み）` · パス: `cmd/sft/main.go`

## 概要

純粋な Go による因果言語モデルの end-to-end supervised fine-tuning（SFT）です。Hugging Face SafeTensors チェックポイントを TASK_32 のローダーで読み込み、バージョン付きチャットテンプレートでレンダリングした JSONL 指示データで学習し、再開可能な訓練チェックポイントを保存して、結果のモデルを再読み込みして評価と短い greedy 生成を行います。データセットの collate は位置合わせされた `-100` ignore ラベルを出力し、トレーナーの因果損失は各ラベルを 1 つ前の位置のロジットで学習します。

## 使い方

```bash
go run ./cmd/sft \
  -checkpoint-dir /path/to/hf-snapshot \
  -tokenizer /path/to/tokenizer.json \
  -dataset data.jsonl \
  -out sft-checkpoint.bin \
  -epochs 2 -lr 0.01 \
  -tokenizer-revision <tokenizer-revision>
```

必須フラグ: `-checkpoint-dir`（`config.json` と `model.safetensors` を含むスナップショットディレクトリ）、`-tokenizer`（ByteLevel の `tokenizer.json`）、`-dataset`（1 行ごとに `instruction`/`input`/`output` を持つ JSONL）、`-out`（訓練チェックポイントのパス）、`-tokenizer-revision`（チェックポイントに保存される明示的な tokenizer 識別子）。任意フラグ: `-epochs`、`-lr`、`-seed`、`-batch-size`、`-accum-steps`、`-max-len`、`-template`（デフォルト `chatml/1`、`llama3/1` も対応）、`-source-revision`（デフォルトはチェックポイントディレクトリのベース名）。不正なデータセットレコードや上限を超えるレコードは切り捨てられず、collate で拒否されます。

出力行: `model architecture=...`、エポックごとの `epoch N loss=...`、`checkpoint saved path=...`、`reloaded=true eval_loss=...`、および再読み込みしたモデルで最初のデータセットプロンプトを greedy デコードした `inference continuation="..."` です。end-to-end の流れは `cmd/sft` の `TestSFTCLIEndToEnd` でカバーされ、一時ディレクトリに小さな tied Llama チェックポイントフィクスチャを生成します（ネットワークも Python も不要）。

## 契約

- ロードは厳密です。不足・不整合な重み、語彙、特殊トークンがあればモデルが公開される前に失敗し、訓練チェックポイントの識別情報（ソースリビジョン、tokenizer リビジョン、テンプレートバージョン、アーキテクチャ）が復元時に一致しなければ、ライブ状態が変更される前に復元は拒否されます。
- 学習は eager な forward/backward 経路のみを使用します（float32 ターゲット）。packed な forward-only ヘッド/埋め込みは拒否されます。
- 訓練チェックポイントはモデル、オプティマイザ（学習率を含む）、スケジューラ、サンプラー、レシピ RNG、進捗を復元します。tape の勾配と開いた累積グループは復元されません。チェックポイントは `Train` 呼び出し間、オプティマイザステップ境界でのみ取得されます。
- 再読み込みモデルは新規ロードに `Restore` を適用したもので、評価と greedy 推論はその復元済み重みで実行されます。

## 制限

- float32 のみで、mixed precision、コンパイル済み backward、分散学習は主張しません。
- tape グラフノードは tape が閉じられるまで蓄積します（小さな認定フィクスチャで約 151 ノード/ステップ）。非常に長い実行には将来の autograd pruning が必要です。
- `-dataset` は最大 100 万レコードをメモリに展開します（data engine の source-dataset 契約による上限）。
- 小さなフィクスチャでの損失低下は本経路の記憶容量を示すものであり、汎用的なモデル品質を示すものではありません。

## 関連項目

- [`training` パッケージ](training.md)
- [`optim` パッケージ](optim.md)
- [`cmd/dpo` の例](cmd-dpo.md)
