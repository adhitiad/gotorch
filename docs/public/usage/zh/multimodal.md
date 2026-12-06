# `multimodal` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/multimodal`

## 概述

`multimodal` 定义模态合同（文本/图像/音频/视频序列与时间戳）、到共享空间的逐模态投影、交叉注意力融合块、对已解码张量的视频抽帧，以及基于 vision、audio 与 transformer 编码器的文本-图像/文本-音频/视频-文本打分器。

## 用法

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/multimodal"
)

func main() {
	seq := multimodal.ModalitySequence{Modality: multimodal.ModalityAudio, SampleRateHz: 8000}
	fmt.Println(multimodal.IsModality(seq.Modality), seq.Validate(0))
}
```

## 合同

- `ModalityProjector` 将模态特征维度投影到共享维度；其偏置是确定性的逐模态类型嵌入，且保持可训练。
- `FusionBlock` 执行非因果自注意力、到上下文序列的交叉注意力与前馈网络，各带残差与归一化。
- `SampleVideoFrames` 按 FPS 比对已解码的 `[frames,H,W,C]` 张量步进抽帧，并为每帧生成 `Timestamp`；不提供容器解码（MP4 等）。

## 限制

- 工作流已用确定性种子的微型编码器与合成媒体完成端到端验证；不对预训练编码器的检索质量作声明。
- 视频输入必须为已解码帧；打分器的音频输入必须为 mel 特征。

## 另见

- [`vision` 包](vision.md)
- [`audio` 包](audio.md)
- [`transformer` 包](transformer.md)
