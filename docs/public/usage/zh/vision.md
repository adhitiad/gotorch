# `vision` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/vision`

## 概述

`vision` 在显式字节与尺寸限制下解码 PNG/JPEG/GIF 图像，提供预处理（双线性缩放、逐通道归一化、HWC/CHW 布局、批量堆叠），并基于 transformer 编码器栈的 patch embedding 图像编码器。

## 用法

```go
package main

import (
	"bytes"
	"fmt"
	"os"

	"github.com/adhitiad/gotorch/src/vision"
)

func main() {
	data, err := os.ReadFile("photo.png")
	if err != nil {
		panic(err)
	}
	img, info, err := vision.DecodeImage(bytes.NewReader(data), vision.DefaultLimits())
	if err != nil {
		panic(err)
	}
	defer img.Close()
	fmt.Println(info.Format, info.Width, info.Height)
}
```

## 合同

- 解码边界在读取时检查字节数，随后在完整像素解码前根据图像头校验宽、高与像素数。输出为 float32 `[H,W,3]`，值域 [0,1]，alpha 被丢弃。
- 预处理保持输入 dtype（float32/float64）。`VisionEncoder` 接受 `[batch,C,H,W]` 并返回池化后的 `[batch,hidden]`。

## 限制

- 仅支持 PNG/JPEG/GIF。视频容器解码不在本包范围。
- 缩放为双线性插值，不作抗锯齿声明。

## 另见

- [`multimodal` 包](multimodal.md)
- [`transformer` 包](transformer.md)
