# `fleet` パッケージ

> ステータス: `Experimental` · インポート: `github.com/adhitiad/gotorch/src/fleet`

## 概要

fleet パッケージは、ワーカー fleet の control-plane 契約を定義します：cluster、worker group、instance のトポロジー、オペレーターが宣言する desired state、ワーカーが報告する observed state です。desired state と observed state は別の、スキーマ version 付きの型であり、純粋関数 `Plan` がその差分を、明示的な owner、deadline、retry budget を持つ、typed で決定的かつ冪等なアクションに変換します。このパッケージにネットワークコードはなく、ワーカーの登録、remote host への接続、コマンドの実行は一切行いません。

## 使用法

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
		fmt.Println(action.Kind) // create_instance、続いて update_instance
	}
}
```

## 契約

- desired state はオペレーターまたは controller が書き、observed state はワーカーが実際に実行している binary、configuration、model revision の報告のみです。健全性は registration だけから推測されません。
- desired の `Generation` は単調であり fencing token として働きます：小さい generation は stale であり、同一 generation で内容が異なれば conflict であり、同一内容の replay は冪等です。Observed report は instance ごとの単調な `Sequence` を持ち、同じ stale/conflict 規則が適用されます。
- lifecycle は閉じた集合（`pending`、`active`、`draining`、`quarantined`、`failed`、`retired`）であり、明示的な遷移表を持ちます。`retired` は終端状態であり、再参加は常に `pending` を通ります。
- `Plan` は純粋で決定的です。不足した slot は `create_instance` を、drift した active/pending instance は `update_instance` を、drift した draining/quarantined/failed instance は強制 update ではなく `hold_instance` を、超過分や削除された group の instance は `retire_instance`（最も悪い lifecycle state が先）を生じます。各アクションは安定した冪等キー、policy の deadline、retry budget を持ちます。
- retry policy は有界で検証されます：試行回数は上限があり、backoff は overflow なしに上限まで倍増し、アクションの deadline も上限があります。冪等キーによりアクションの再実行は安全ですが、network delivery の exactly-once を主張するものではありません。
- schema version 1 は group、replica、model 参照、observed 入力、生成されるアクションを制限します。上限を超えると、部分的な plan ではなく resource error で fail-closed します。
- in-memory の `Store` はプロセス内参照であり、persistent storage ではありません。ローカル serving が fleet controller を必要とすることはありません。
- enrollment は、scoped な bootstrap secret（`fleet:enroll`、単一 instance と tenant に binding）を短命の worker credential（`fleet:report`）に交換します。これは group が desired state にあり、trust domain がその tenant に mapping され、期待 generation が一致する場合に限ります。duplicate、stale、conflict、revoked、rotated-out、unauthenticated な試行は fail-closed で、secret なしに audit されます。Request ID により再試行は冪等になり、secret が再発行されることはありません。
- worker は `AuthenticateWorker` で再認証します。rotation は新しい secret を返し、rotated-out な旧 secret を拒否します。revocation には `fleet:revoke` を持つ operator credential が必要であり、期限切れの worker credential は新しい bootstrap secret で再 enrollment します。
- capability reconciliation は worker の advertisement を正確な model revision に対する immutable な registry manifest と比較します：architecture、tokenizer、dtype、宣言された quantization、必須 operator と feature、context limit、runtime version（ドット付き数値、例：`1.2.0`）です。未知の revision は fail-closed です。
- readiness は4つの次元を分離します：process liveness、worker readiness、revision ごとの model readiness、draining です。worker が placement eligible になるのは capability が compatible で、すべての次元が ready かつ fresh な場合のみです。stale な report と snapshot は quarantine なしに除外されます。
- incompatible、corrupt、identity mismatch な advertisement は ledger に quarantine されます。quarantine は後続の compatible な report で自動解除されることはなく、再資格は operator レイヤーによる明示的な clear です。
- placement は verdict の上に query（model revision、platform、context、memory、quantization、必須 operator と dtype）と任意の application policy を加えます。policy error は placement を許可せず、placement query を失敗させます。
- deployment manifest は versioned で署名されます（canonical digest に対する Ed25519、registry trust root で検証。rotation と revocation は trust root エントリに従います）。manifest が参照するのは binary、configuration、model の revision のみであり、inline configuration や secret を含むことはありません。
- deployment の適用は control plane で transactional です：構造、signature、desired state 上の group、preflight（API version、platform、runtime version、memory/context resources、registry model revision）がすべて通過してから desired state が進みます。失敗時は desired state と deployment history が変わりません。
- deployment は、desired instance のすべてが適用 generation で正確な revision を報告するまで pending であり、partial update が ready になることはありません。最後に ready になった deployment は known-good として記録され、rollback はその revision の明示的な transactional な再適用です。
- rolling update は明示的な surge 数の上限で制限されます：1つの step で replicas+surge を超えることはなく、可用性 floor を下回って drain することもありません。unavailable がゼロの場合、drain は surge replacement が ready になるまで待ちます。
- drain の開始は、セッションを drain する前にその instance への新規 admission を停止します。placement は draining 中の instance を除外します。
- drain deadline は明示的です：timeout 時、policy は残存セッションを失敗として記録・audit するか、drain を中止して instance をサービスに復帰させます。セッションが黙って終了することはありません。
- model と KV-cache の参照は、セッション cleanup が確認された後にのみ解放されます（drain 完了、または終了後にクリーンであることを確認）。それ以前の解放試行は fail-closed です。
- failure classification は crash、slow worker、network partition、unhealthy model state、不確定な証跡を区別します。remote の沈黙は、supervisor がプロセスの死亡を報告しない限り crash ではなく partition です。
- 繰り返す failure は、設定可能な連続失敗の閾値で quarantine にエスカレーションします。quarantine は明示的な operator 承認、または policy 経路（設定された streak を満たす fresh な healthy verdict）でのみ解除され、healthy report だけでは黙って解除されません。
- recovery は budget 制です：permit は sliding window 内で attempt 番号、backoff、安定した idempotency key を持ち、budget 枯渇時は fail-closed です。partition 中の instance は partition を越えた recovery permit を受け取りません。
- operation permit は、completed operation のみを evict する有界 ledger 内で operation ID と payload digest により冪等です。transport は at-least-once のままであり、これは繰り返し ID に対する副作用の重複を防ぎますが、exactly-once delivery を主張するものではありません。
- resume checkpoint は、取得時点で persisted かつ active session がゼロの場合のみ使用できます。unsafe な checkpoint では recovery permit を発行できません。
- fleet control plane は inference data-plane route とは別の、認証された HTTP API（`/fleet/v1`）です。healthz を除くすべての操作には scoped な operator credential action が必要です（`fleet:inspect`、`fleet:configure`、`fleet:enroll`、`fleet:deploy`、`fleet:rollback`、`fleet:drain`、`fleet:retire`、`fleet:requalify`）。rotated-out な secret は拒否され、body はサイズ制限され、未知の JSON field は拒否されます。
- remote shell 操作は存在しません：enroll、configure、deploy、drain、release、retire、rollback、requalify はすべて同じ fleet service への typed な呼び出しであり、`fleetctl` CLI はこの API とだけ通信します。

## 制限

- Experimental：enrollment と deployment は in-memory record を用いてプロセス内で実行されます。worker 側での rollout アクション実行（プロセス生成、revision の取得と適用）はアプリケーション executor が行います。fleet は上限、drain 状態、解放ゲートを調整し、解放が記録された後に runtime レイヤーが model を unload し KV cache をリセットします。署名なし deployment manifest は、明示的なローカル allow-unsigned mode が有効な場合にのみ受け入れられます。認証付き transport（peer certificate 認証を含む）、durable な enrollment storage、deployment の適用、rolling rollout の実行、durable な controller storage はその上に構築される別レイヤーです。
- gateway の capability descriptor はまだ dtype、runtime version、feature フィールドを持っていないため、fleet placement が gateway worker を統治できるようになる前に、worker runtime の introspection から fleet report を埋める adapter が必要です。durable な registry に裏付けられた manifest source はアプリケーションの wiring であり、in-memory map source はローカル参照です。fleet の lifecycle state は gateway の model readiness や distributed の collective membership を置き換えるものではありません。
- 分類の品質は observer の証跡（heartbeat age、到達可能性、latency sample、process state）に依存します。coordinator は in-memory であり、application executor が wiring するまで、プロセスを再起動したり gateway 内で partition 中の worker を fence したりすることはありません。control handler の提供（listener、TLS 終端）はアプリケーションの wiring です。enroll 応答には worker secret が一度だけ含まれ、認証済み TLS 経路でのみ送信しなければなりません。
- ローカル standalone 運用には control plane は一切不要です。同じ service をプロセス内で呼び出せ、inference serving は fleet controller なしで動作します。外部 scheduler（例えば container orchestrator）は、この契約の周囲で同じ service interface（desired store、manifest source、placement policy）を実装する任意の adapter であり、core の lifecycle semantics はそれに依存しません。

## 関連

- [`gateway` パッケージ](gateway.md) · [`distributed` パッケージ](distributed.md) · [`registry` パッケージ](registry.md) · [`credential` パッケージ](credential.md)
