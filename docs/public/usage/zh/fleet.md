# `fleet` 包

> 状态：`Experimental（实验）` · 导入路径：`github.com/adhitiad/gotorch/src/fleet`

## 概述

fleet 包定义 worker fleet 的 control-plane 契约：cluster、worker group 与 instance 拓扑；操作者声明的 desired state；以及 worker 上报的 observed state。desired state 与 observed state 是两个独立的、带 schema 版本的类型。纯函数 `Plan` 将两者的差分转换为带显式 owner、deadline 与 retry budget 的、typed、确定且幂等的动作。本包不包含任何网络代码：它不注册 worker、不连接远程主机、也不执行命令。

## 用法

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/fleet"
)

func main() {
	ctx := context.Background()
	store, err := fleet.NewStore(fleet.StoreOptions{})
	if err != nil {
		panic(err)
	}
	desired := fleet.DesiredState{
		SchemaVersion: fleet.SchemaVersion,
		ClusterID:     "cluster-a",
		Generation:    1,
		Groups: []fleet.DesiredGroup{{
			GroupID:  "inference",
			Replicas: 2,
			Revision: fleet.Revision{BinaryVersion: "v1.2.3", ConfigRevision: "cfg-7"},
		}},
	}
	if _, err := store.PutDesired(ctx, desired); err != nil {
		panic(err)
	}
	drifted := fleet.ObservedState{
		SchemaVersion: fleet.SchemaVersion,
		ClusterID:     "cluster-a",
		GroupID:       "inference",
		InstanceID:    "worker-1",
		Generation:    1,
		Sequence:      1,
		Revision:      fleet.Revision{BinaryVersion: "v1.2.3", ConfigRevision: "cfg-6"},
		Lifecycle:     fleet.LifecycleActive,
	}
	if _, err := store.ReportObserved(ctx, drifted); err != nil {
		panic(err)
	}
	actions, err := fleet.Plan(desired, store.ListObserved("cluster-a"), fleet.DefaultReconcilePolicy("controller-1"))
	if err != nil {
		panic(err)
	}
	for _, action := range actions {
		fmt.Println(action.Kind) // create_instance，然后是 update_instance
	}
}
```

## 契约

- desired state 由操作者或 controller 写入；observed state 仅是 worker 对其实际运行的 binary、configuration 与 model revision 的报告。健康状态绝不从注册本身推断。
- desired 的 `Generation` 单调递增并作为 fencing token：较小的 generation 视为过期，相同 generation 内容不同视为冲突，相同内容的重放则幂等。observed 报告携带每个 instance 单调递增的 `Sequence`，适用相同的过期/冲突规则。
- lifecycle 是封闭集合（`pending`、`active`、`draining`、`quarantined`、`failed`、`retired`），并有显式的状态转移表；`retired` 是终态，重新加入必须经过 `pending`。
- `Plan` 是纯函数且结果确定。缺失的 slot 产生 `create_instance`，发生 drift 的 active/pending instance 产生 `update_instance`，发生 drift 的 draining/quarantined/failed instance 产生 `hold_instance` 而非强制更新，超额或已删除 group 的 instance 产生 `retire_instance`（最差的 lifecycle 状态优先）。每个动作都携带稳定的幂等键、policy 的 deadline 与 retry budget。
- retry policy 有界且经过校验：尝试次数有上限，backoff 在不溢出的前提下倍增至上限，动作 deadline 也有上限。幂等键使动作重跑安全，但并不宣称网络投递的 exactly-once。
- schema 版本 1 对 group、replica、model 引用、observed 输入与生成的动作数做了限制。超出限制时以 resource error 失败关闭，而不是返回部分 plan。
- 内存中的 `Store` 是进程内参考实现，不是持久存储。本地 serving 从不要求 fleet controller。
- enrollment 将 scoped 的 bootstrap secret（`fleet:enroll`，绑定到单个 instance 与 tenant）交换为短生命周期的 worker credential（`fleet:report`），前提是 group 存在于 desired state、trust domain 映射到该 tenant 且期望 generation 匹配。重复、过期、冲突、已撤销、已轮换或未认证的尝试都将失败关闭并记录无 secret 的审计。Request ID 使重试幂等，且绝不重新签发 secret。
- worker 通过 `AuthenticateWorker` 重新认证。轮换返回新 secret 并拒绝被轮换掉的旧 secret；撤销要求携带 `fleet:revoke` 的 operator credential；已过期的 worker credential 通过新的 bootstrap secret 重新 enrollment。
- capability reconciliation 将 worker 的 advertisement 与其精确 model revision 对应的 immutable registry manifest 进行比较：architecture、tokenizer、dtype、已声明的 quantization、必需的 operator 与 feature、context limit 以及 runtime version（点分数字格式，如 `1.2.0`）。未知 revision 一律失败关闭。
- readiness 将四个维度分开：process liveness、worker readiness、按 revision 划分的 model readiness 以及 draining。只有当 capability 兼容且每个维度都 ready 且新鲜时，worker 才具备 placement 资格。过期的 report 与 snapshot 会被排除，但不会被 quarantine。
- incompatible、corrupt 或 identity mismatch 的 advertisement 会被记录到 quarantine ledger。之后出现兼容的 report 也不会自动解除 quarantine；重新资格化需要 operator 层显式 clear。
- placement 在 verdict 之上叠加 query（model revision、platform、context、memory、quantization、必需的 operator 与 dtype）以及可选的应用 policy。policy 出错时 placement query 失败，而不是被放行。
- deployment manifest 带版本并签名（对 canonical digest 的 Ed25519 签名，依据 registry trust root 验证；轮换与撤销遵循 trust root 条目）。manifest 只引用 binary、configuration 与 model 的 revision，从不包含 inline configuration 或 secret。
- deployment 的应用在 control plane 层是事务性的：结构、signature、desired state 中的 group 以及 preflight（API version、platform、runtime version、memory/context 资源、registry model revision）必须全部通过，desired state 才会推进。任何失败都不会改变 desired state 与 deployment 历史。
- 在每个 desired instance 都报告了应用 generation 上的精确 revision 之前，deployment 一直处于 pending，partial update 永远不会变为 ready。最后一个 ready 的 deployment 会保留记录为 known-good，rollback 是对该 revision 的显式事务性重新应用。
- rolling update 受显式的 surge 与 unavailable 数量约束：一步绝不超过 replicas+surge 的总 instance 数，也绝不 drain 到可用性 floor 之下。unavailable 为零时，drain 必须等 surge replacement 就绪。
- 开始 drain 会先停止该 instance 的新 admission，然后才开始 drain 会话；placement 会排除正在 draining 的 instance。
- drain deadline 是显式的：超时时，policy 要么将剩余会话失败终止并记录与审计数量，要么中止 drain 并将 instance 恢复服务。会话绝不会被静默终止。
- 只有在确认会话已清理后才释放 model 与 KV-cache 引用（drain 完成，或终止后确认干净）。更早的释放尝试一律失败关闭。
- failure classification 区分 crash、slow worker、network partition、unhealthy model state 与证据不确定的情况。除非 supervisor 报告进程已死，否则远程沉默会被归类为 partition，而非 crash。
- 重复失败在达到可配置的连续阈值后升级为 quarantine。quarantine 只能通过显式的 operator 批准，或 policy 路径（满足已配置 streak 的新鲜 healthy verdict）解除；仅凭 healthy 报告不会被静默解除。
- recovery 受 budget 约束：permit 在滑动窗口内携带 attempt 编号、backoff 与稳定的 idempotency key，budget 耗尽时失败关闭。partition 中的 instance 不会获得跨 partition 的 recovery permit。
- operation permit 在仅淘汰 completed operation 的有界 ledger 中按 operation ID 与 payload digest 保持幂等。transport 仍是 at-least-once：这可防止重复 ID 的重复副作用，但并不宣称 exactly-once 投递。
- resume checkpoint 仅当在捕获时已 persisted 且无 active session 时才可使用。unsafe checkpoint 不能签发 recovery permit。
- fleet control plane 是与 inference data-plane 路由分离的、经认证的 HTTP API（`/fleet/v1`）。除 health 检查外，每个操作都需要 scoped 的 operator credential action（`fleet:inspect`、`fleet:configure`、`fleet:enroll`、`fleet:deploy`、`fleet:rollback`、`fleet:drain`、`fleet:retire`、`fleet:requalify`）；被轮换掉的 secret 会被拒绝，请求体有大小上限，未知 JSON 字段会被拒绝。
- 不存在 remote shell 操作：enroll、configure、deploy、drain、release、retire、rollback 与 requalify 都是对同一批 fleet service 的 typed 调用，`fleetctl` CLI 只与这个 API 通信。

## 限制

- Experimental：enrollment 与 deployment 在进程内以内存记录运行。worker 端执行 rollout 动作（创建进程、获取并应用 revision）由应用 executor 完成；fleet 协调上限、drain 状态与释放门禁，runtime 层在释放被记录后 unload model 并重置 KV cache。未签名的 deployment manifest 仅在显式启用本地 allow-unsigned 模式时才被接受。带认证的 transport（包括 peer 证书认证）、持久化的 enrollment 存储、deployment 应用、rolling rollout 执行与持久化的 controller 存储都是构建在其上的独立层。
- gateway 的 capability descriptor 尚未包含 dtype、runtime version 或 feature 字段，因此必须先构建一个从 worker runtime introspection 填充 fleet report 的 adapter，fleet placement 才能管理 gateway worker。由 durable registry 支持的 manifest source 属于应用层 wiring；内存 map source 仅是本地参考实现。fleet 的 lifecycle state 不替代 gateway 的 model readiness 或 distributed 的 collective membership。
- 分类质量依赖 observer 证据（heartbeat age、可达性、latency 样本、process state）。coordinator 为内存实现，在应用 executor 接入之前不会自行重启进程，也不会在 gateway 中 fence partition 内的 worker。提供 control handler（listener、TLS 终止）属于应用层 wiring；enroll 响应携带一次性 worker secret，只能经认证的 TLS 信道传输。
- 本地 standalone 运行完全不需要 control plane：同一批 service 可在进程内直接调用，inference serving 无需任何 fleet controller 即可工作。外部 scheduler（例如 container orchestrator）是可选 adapter，在此契约外围实现相同的 service interface（desired store、manifest source、placement policy）；core 的 lifecycle 语义不依赖它们。

## 参见

- [`gateway` 包](gateway.md) · [`distributed` 包](distributed.md) · [`registry` 包](registry.md) · [`credential` 包](credential.md)
