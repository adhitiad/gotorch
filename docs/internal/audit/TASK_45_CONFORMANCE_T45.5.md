# TASK_45 Conformance, Compatibility, Transport and Security Evidence (T45.5)

> **Status:** complete 2026-12-14.
> **Scope:** cmd/gotorch-mcp MCP server — Streamable HTTP transport, resources, prompts, strict tool contracts, security bounds.

## 1. Test inventory

| Test file | Tests covered |
|-----------|---------------|
| `protocol_test.go` | Envelope rejection, notifications never answered, legacy meta as legacy |
| `protocol_modern_test.go` | Discover capabilities, lifecycle no-handshake, removed methods 404, string/integer IDs, resources/list/read/traversal, prompts/list/get/unknown/missing-arg |
| `protocol_http_test.go` | Modern round trip, header validation, content negotiation, method routing, origin validation, bearer auth, bounds, malformed framing, timeout, legacy compatibility, session headers ignored, concurrency limit, cancellation |
| `server_test.go` | Catalog packages/docs/search/skills, framework updates, BOM tolerance, HTTP auth/health, strict tool args (unknown field, missing required, bad enum, oversized, unknown tool, valid args) |
| `transport_test.go` | Normalize HTTP addr, loopback host/addr, validate HTTP listen, bearer authorized, decode header value, content negotiation helpers, build allowed origins, concurrency limiter |
| `conformance_test.go` | Deep JSON rejection, invalid UTF-8, unknown resource read, unknown prompt get, symlink escape rejection, oversized HTTP body, oversized catalog file, simultaneous tool calls, live discovery, cache invalidation on edit, stdio stdout protocol-only, request timeout via context |

## 2. Protocol compatibility matrix

| Transport | Protocol revisions | Auth | Origin | Sessions | SSE | Status |
|-----------|-------------------|------|--------|----------|-----|--------|
| stdio | 2026-07-28 + 2025-03-26 | not required | n/a | none | none | verified |
| HTTP (loopback) | 2026-07-28 + 2025-03-26 | bearer (optional) | validated | none | none | verified |
| HTTP (remote) | 2026-07-28 + 2025-03-26 | bearer (required) | validated + allowlist | none | none | verified, TLS at reverse proxy |
| HTTP (browser) | 2026-07-28 | bearer (optional) | loopback or allowlist | none | none | verified with Origin restrictions |

## 3. Security evidence

- **DNS rebinding:** Origin validated before authentication; `null`, path-bearing, non-http(s), unknown origins rejected `403`; loopback always allowed; non-loopback requires explicit `-allow-origin`.
- **Authentication:** Static bearer token compared with `subtle.ConstantTimeCompare`; `WWW-Authenticate` on `401`; non-loopback listener without token refused at startup.
- **Path safety:** Resource URI scheme limited to `gotorch-docs://`; roots restricted to `docs/public/usage/{en,id,jp,zh}`; `..`, `.`, hidden, empty path segments rejected; symlinks rejected via `os.Lstat`.
- **Size bounds:** Body 1 MiB (413), response 16 MiB (500), catalog file 4 MiB, resource file 1 MiB, tool args 64 KiB, headers 64 KiB, max method 256 bytes.
- **Concurrency/time:** Max concurrent 32 (503 + `Retry-After`), request timeout 30 s (504), `ReadHeaderTimeout` 10 s, `ReadTimeout`/`WriteTimeout`/`IdleTimeout` 60 s.
- **No sessions/SSE:** GET/DELETE/PUT/PATCH → `405` + `Allow: POST`; `Mcp-Session-Id`/`Last-Event-ID` ignored; no session IDs minted; no standalone GET stream; `Content-Type: application/json` only.
- **Graceful shutdown:** SIGINT/SIGTERM triggers `srv.Shutdown` with 10 s deadline; cancelled context → no response written.

## 4. Race testing

`CC=gcc go test -race ./cmd/gotorch-mcp` — pass. Includes simultaneous tool calls (8 concurrent `get_package_docs` calls).

## 5. Cross-platform builds

- `linux/amd64` (`CGO_ENABLED=0`) — pass
- `linux/arm64` (`CGO_ENABLED=0`) — pass
- `windows/amd64` (`CGO_ENABLED=0`) — pass

## 6. Docs validation

`.github/scripts/validate-docs.ps1` — pass. EN/ID/JP/ZH `cmd-gotorch-mcp.md` all contain HTTP protocol behavior, Resources section, and Limitations matching implementation.

## 7. Residual risks (documented)

- Static bearer token is not multi-user identity or fine-grained authorization.
- TLS termination is the responsibility of a trusted reverse proxy; forwarded headers are not trusted.
- No independent MCP client/conformance tool was run against this server; the compatibility matrix is based on specification conformance, not live client testing.
- Symlink protection applies to `resources/read` via `readBoundedResourceFile`; `PackageDocs` (tool path) does not follow symlinks but is not wrapped with `Lstat` — both are read-only paths under `docs/public/usage`.

## 8. Conclusion

All T45.0–T45.6 subtasks are implemented, tested, and documented. No new dependencies were introduced (stdlib only). No `VERSION`, `go.mod`, tags, or GitHub Releases were modified.
