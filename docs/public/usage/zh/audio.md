# `audio` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/audio`

## 概述

`audio` 解码受限的 PCM WAV，对波形进行重采样与分帧，计算幅度与 mel 频谱图（基数-2 FFT + HTK mel 滤波器组），并用编码器栈编码 mel 特征。

## 用法

```go
package main

import (
	"fmt"
	"os"

	"github.com/adhitiad/gotorch/src/audio"
)

func main() {
	f, err := os.Open("clip.wav")
	if err != nil {
		panic(err)
	}
	defer f.Close()
	wave, info, err := audio.DecodeWAV(f, audio.DefaultWavLimits())
	if err != nil {
		panic(err)
	}
	defer wave.Close()
	fmt.Println(info.SampleRate, info.NumSamples)
}
```

## 合同

- WAV 输入被视为不可信：字节与样本上限强制执行，块大小按实际数据校验，仅接受 PCM 8/16 位单声道/立体声（立体声取平均下混）。
- `ResampleLinear` 为无抗锯齿的线性插值；大幅降采样前请先低通滤波。
- `MelSpectrogram` 在内部 float64 中应用分帧、可选 Hann 窗、FFT 幅度与功率 mel 滤波。

## 限制

- 不支持 MP3/FLAC/Ogg 解码，也不提供 float WAV。
- 不支持流式解码；输入在字节限制内读入内存。

## 另见

- [`multimodal` 包](multimodal.md)
- [`transformer` 包](transformer.md)
