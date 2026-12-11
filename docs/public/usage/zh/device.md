# `device` 包

> 状态：`Implemented（已实现，不属于 project 规范任务列表）` · 导入路径：`github.com/adhitiad/gotorch/src/device` · API 语言：印度尼西亚语

## 概述

`device` 报告本地设备信息，并检查设备是否满足训练要求。标识符以印度尼西亚语导出（`Deteksi`、`PersyaratanDefault`、`PraPelatihan`），必须按原样使用。

## 用法

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/device"
)

func main() {
	info, err := device.Deteksi()
	if err != nil {
 panic(err)
	}
	persyaratan := device.PersyaratanDefault()
	pemeriksa := device.Pemeriksa{}
	penasihat := device.Penasihat{}

	fmt.Println(info.Jenis, info.CPU, info.Memori, info.Platform)
	fmt.Println(pemeriksa.Lulus(info, persyaratan))
	for _, pelanggaran := range pemeriksa.Memeriksa(info, persyaratan) {
 fmt.Println("pelanggaran:", pelanggaran)
	}
	for _, saran := range penasihat.Sarankan(info) {
 fmt.Println("saran:", saran)
	}
	device.CetakLaporan(info, persyaratan)

	if err := device.PeriksaSebelumPelatihan(&info, device.PersyaratanModelLatih()); err != nil {
 fmt.Println("belum memenuhi:", err)
	}
}
```

## 契约

- `Deteksi` 收集 CPU、内存、GPU 和平台信息，不修改系统配置。
- `Pemeriksa.Memeriksa` 返回 `Pelanggaran` 列表；只有不存在必须处理的违规项时 `Lulus` 才为 true。
- `PersyaratanDefault`、`PersyaratanModelLatih` 和 `PersyaratanModelLatihBerat` 是可直接使用的三个要求级别。
- `Penasihat.Sarankan` 仅提供建议，不保证自动修复。
- `CetakLaporan` 写入 stdout；如需自定义格式请使用 `String`。

## 限制

- 本包不分配设备、不选择后端，也不执行计算。
- GPU 信息是被动收集的；GoTorch 核心不要求 GPU。
- 由于在 `the project checklist` 中没有任务 ID，如有变更会记为 off-task。

## 参见

- [`platform` 包](platform.md)
- [`compute` 包](compute.md)
- [公开文档](../../README.md)
