# `metering` 包

> 状态：`Experimental（实验）` · 导入路径：`github.com/adhitiad/gotorch/src/metering`

## 概述

metering 包记录带版本的使用量事件，覆盖 token、模型耗时、请求、存储与选定的资源测量。每个事件都携带其 provenance（measured、estimated 或 derived）、来源与测量区间。Collector 以幂等方式去重，并维护按 provenance 分离的有界聚合。

## 用法

```go
package main

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/metering"
)

func main() {
	collector, err := metering.NewCollector(metering.Config{})
	if err != nil {
		panic(err)
	}
	start := time.Unix(3600, 0).UTC()
	_, err = collector.Record(context.Background(), metering.Event{
		SchemaVersion: metering.CurrentSchemaVersion,
		EventID:       "evt-1",
		TenantID:      "tenant-a",
		Kind:          metering.KindInputTokens,
		Value:         100,
		Unit:          metering.UnitTokens,
		Provenance:    metering.ProvenanceMeasured,
		Source:        "gateway.router",
		IntervalStart: start,
		IntervalEnd:   start.Add(time.Second),
		OccurredAt:    start.Add(time.Second),
	})
	if err != nil {
		panic(err)
	}
	fmt.Println(collector.Aggregates()[0].Total) // 100
}
```

## 契约

- 非当前版本的 schema 会被拒绝。每种 kind 有唯一固定单位；单位不一致与负值都会被拒绝。
- 投递按（tenant, event ID）幂等：完全相同的重放会被报告为重复且永不二次计数；相同 ID 内容不同则作为冲突被拒绝。
- 聚合键包含 tenant、kind、provenance、source、model 与时间桶，因此 measured、estimated 与 derived 永不合并为一个总数。
- 保留的事件与聚合都有界。淘汰为 FIFO 并在 `Stats` 中计数；需要更宽去重窗口的生产者必须导出或更久地保留 ID。
- 导出仅使用应用自有目标：`Exporter` 接口、写入 `io.Writer` 的 JSON Lines 导出器，以及直接写出聚合的 JSONL。不涉及任何支付处理器或计费厂商。

## 限制

- 实验性质：gateway、inference 与 quota 生产者尚未接入；本包提供事件契约、collector 与导出器。
- 状态为内存且有界。持久存储与跨进程投递保证由应用通过其导出器负责。

## 参见

- [`identity` 包](identity.md) · [`quota` 包](quota.md) · [`observability` 包](observability.md)
