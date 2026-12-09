# `cmd/fleetctl` executable

> Status: `Implemented` · Path: `cmd/fleetctl/main.go`

## Summary

Operator CLI for the fleet control plane. It speaks only to the authenticated fleet HTTP API (`/fleet/v1`) and offers typed operations — inspect, configure desired state, enroll, deploy, rollback, drain, release, retire, and requalify — without any remote-shell access to worker hosts. There is no hosted platform requirement: the server side is the same Go processes that serve models locally.

## Usage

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
| `-server` | required | Control-plane base URL (`http://` loopback or `https://`) |
| `-token-env` | `GOTORCH_FLEET_TOKEN` | Environment variable holding the bearer token |
| `-timeout` | `30s` | Per-run request timeout |
| `-allow-plaintext` | `false` | Explicitly allow plaintext HTTP to a non-loopback server |

## Contracts

- The bearer token is read from the environment named by `-token-env`, never from argv. Each command requires the matching scoped operator action on that credential; missing or rotated-out tokens fail before any state-changing call is trusted.
- Plaintext HTTP to a non-loopback server is refused unless `-allow-plaintext` is given explicitly. Enroll responses contain a one-time worker secret; treat stdout of the `enroll` command accordingly and keep the enroll request file (which contains the bootstrap secret) permission-restricted.
- Input files (`desired.json`, `deploy.json`, `enroll.json`) are size-bounded by the CLI and re-validated by the server with unknown JSON fields refused. File paths are positional arguments after the command name.
- Exit codes: `0` success, `1` server or transport failure (server error body printed to stderr), `2` usage/configuration error.

## Limitations

- The CLI is a thin operator client: it does not start the control-plane server, enroll workers by itself beyond the `enroll` API call, watch state continuously, or execute anything on worker hosts. Serving and TLS termination are provided by the application that mounts the fleet handler.

## See also

- [`fleet` package](fleet.md) · [`gateway` executable](cmd-gateway.md)
