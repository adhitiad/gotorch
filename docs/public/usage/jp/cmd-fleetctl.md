# `cmd/fleetctl` 実行ファイル

> ステータス: `Implemented` · パス: `cmd/fleetctl/main.go`

## 概要

fleet control plane 向けの operator CLI です。認証済み fleet HTTP API（`/fleet/v1`）とのみ通信し、typed な操作（inspect、desired state の configure、enroll、deploy、rollback、drain、release、retire、requalify）を提供します。worker host への remote shell アクセスはありません。hosted platform は不要であり、server 側はローカルで model を提供するのと同じ Go プロセスです。

## 使用法

```bash
export GOTORCH_FLEET_TOKEN='<operator-scoped-credential>'
go run ./cmd/fleetctl -server https://controller.example:8443 health
go run ./cmd/fleetctl -server https://controller.example:8443 workers cluster-a
go run ./cmd/fleetctl -server https://controller.example:8443 desired-get cluster-a
go run ./cmd/fleetctl -server https://controller.example:8443 desired-put cluster-a desired.json
go run ./cmd/fleetctl -server https://controller.example:8443 enroll enroll.json
go run ./cmd/fleetctl -server https://controller.example:8443 deploy cluster-a inference deploy.json
go run ./cmd/fleetctl -server https://controller.example:8443 drain cluster-a inference worker-1 2 0
go run ./cmd/fleetctl -server https://controller.example:8443 drain-progress cluster-a inference worker-1 0 0
go run ./cmd/fleetctl -server https://controller.example:8443 retire cluster-a inference worker-1
```

| Flag | Default | Purpose |
| --- | --- | --- |
| `-server` | required | Control-plane base URL（`http://` loopback または `https://`） |
| `-token-env` | `GOTORCH_FLEET_TOKEN` | Bearer token を保持する環境変数 |
| `-timeout` | `30s` | 実行ごとの request timeout |
| `-allow-plaintext` | `false` | non-loopback server への plaintext HTTP を明示的に許可 |

## 契約

- Bearer token は `-token-env` が指定する環境変数から読み取られ、argv から取得されることはありません。各 command にはその credential 上の対応する scoped operator action が必要であり、欠けた token や rotated-out な token は、状態を変更する呼び出しが信頼される前に失敗します。
- non-loopback server への plaintext HTTP は、`-allow-plaintext` が明示されていない限り拒否されます。enroll 応答には worker secret が一度だけ含まれます。`enroll` command の標準出力はそのように扱い、bootstrap secret を含む enroll request file の権限を制限してください。
- 入力ファイル（`desired.json`、`deploy.json`、`enroll.json`）は CLI でサイズ制限され、未知の JSON field を拒否する server により再検証されます。ファイルパスは command 名の後の位置引数です。
- 終了コード：`0` 成功、`1` server または transport の失敗（server のエラーボディが標準エラーに出力）、`2` 使用法/設定のエラー。

## 制限

- CLI は薄い operator client です。control-plane server を起動すること、`enroll` API 呼び出し以外で自ら worker を登録すること、状態を継続監視すること、worker host で何かを実行することはありません。提供と TLS 終端は fleet handler をマウントするアプリケーションが行います。

## 関連

- [`fleet` パッケージ](fleet.md) · [`gateway` 実行ファイル](cmd-gateway.md)
