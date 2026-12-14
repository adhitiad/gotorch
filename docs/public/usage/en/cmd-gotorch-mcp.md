# `cmd/gotorch-mcp` executable

> Status: `Implemented` · Path: `cmd/gotorch-mcp/main.go`

## Summary

A read-only MCP (Model Context Protocol) server that serves the GoTorch
documentation in this repository to any MCP-capable agent, per package:
package list with import paths and available languages, full usage
documentation per package/executable, substring search across the usage
docs, and the repository agent skills under `.agents/skills/`.

It runs in two transports so the same documentation is available both
offline/locally and online/remotely:

- **stdio (default)** — the agent spawns the process locally; no network.
- **HTTP** — `POST /mcp` JSON-RPC endpoint (plus `/healthz`) for remote
  agents, optionally protected by a static bearer token. Terminate TLS at
  your reverse proxy for internet-facing use.

## Usage

Local (offline) agent configuration, generic MCP client shape:

```json
{
  "mcpServers": {
    "gotorch-docs": {
      "command": "go",
      "args": ["run", "./cmd/gotorch-mcp"]
    }
  }
}
```

Flags and environment:

```bash
go run ./cmd/gotorch-mcp                          # stdio, docs root = cwd
go run ./cmd/gotorch-mcp -root /path/to/repo      # explicit docs root
GOTORCH_DOCS_ROOT=/path/to/repo go run ./cmd/gotorch-mcp
go run ./cmd/gotorch-mcp -http 127.0.0.1:8080     # HTTP on /mcp + /healthz
go run ./cmd/gotorch-mcp -http 8080               # port-only also binds 127.0.0.1
GOTORCH_MCP_TOKEN=secret go run ./cmd/gotorch-mcp -http 127.0.0.1:8080
go run ./cmd/gotorch-mcp -http 127.0.0.1:8080 -allow-origin https://app.example.com
go run ./cmd/gotorch-mcp -version
```

Port-only `-http` values bind loopback. Any other address (`:8080`,
`0.0.0.0:8080`, a hostname or LAN IP) is treated as remote, requires a
non-empty `GOTORCH_MCP_TOKEN`/`-token`, and logs a TLS warning. Remote clients
send `Authorization: Bearer <token>` when a token is set.

### HTTP protocol behavior

The endpoint speaks MCP `2026-07-28` (stateless, per-request `_meta`) and a
frozen legacy `2025-03-26` initialize path. There are no sessions, no
`Mcp-Session-Id`, no standalone GET stream and no SSE responses.

- Modern requests must send `MCP-Protocol-Version: 2026-07-28`, `Mcp-Method`,
  and `Mcp-Name` for `tools/call`; headers are compared with the body and any
  mismatch is `400` + `-32020`. Missing `_meta` is `400` + `-32602`;
  unsupported versions are `400` + `-32022` listing the supported versions.
- Legacy `initialize` clients may omit the headers; a missing
  `MCP-Protocol-Version` is treated as pre-`2025-06-18` traffic only when the
  body carries no modern `_meta`.
- `Content-Type: application/json` is required, and `Accept` must permit
  JSON. SSE-only clients are rejected with `406` because this server always
  answers with one JSON object.
- `Origin` is validated before authentication. Present `Origin` values must be
  loopback or listed with `-allow-origin`; `null`, `file://`, path-bearing and
  unknown origins get `403`. Absent `Origin` is accepted for non-browser
  clients such as CLI agents — browsers always send it, so this is not a
  browser-safety relaxation.
- Notifications are accepted with `202` and an empty body. GET/DELETE/PUT/
  PATCH return `405` with `Allow: POST`. Bodies over 1 MiB are `413`,
  responses over 16 MiB are rejected, request timeout is 30 s, and excess
  concurrency returns `503` with `Retry-After`.


## Tools

| Tool | Purpose |
| --- | --- |
| `list_packages` | Every documented package/executable: name, import path, languages, doc paths, status, source presence |
| `get_package_docs` | Full Markdown of one page (`name`, optional `language`: en/id/jp/zh) |
| `search_docs` | Case-insensitive substring search (`query`, optional `language`/`limit`) with line numbers and snippets |
| `list_skills` | Repository skills with name, description, and path |
| `get_skill` | Full `SKILL.md` content by skill directory name |

## Resources

The server exposes read-only MCP resources for approved usage documentation, discovered live from `docs/public/usage/{en,id,jp,zh}`:

| Resource URI pattern | Purpose |
| --- | --- |
| `gotorch-docs://docs/public/usage/{lang}/{name}.md` | Full Markdown of one usage page (`text/markdown`) |

- `resources/list` returns every available resource with URI, name, MIME type, and size.
- `resources/read` returns the text content of one resource by URI.
- URI resolution is restricted to the approved public-doc root; traversal, symlink escapes, and unsupported schemes (`file://`, `http://`, etc.) are rejected.
- Each resource file is bounded at 1 MiB and validated as UTF-8.


## Contracts

- Live following: package, executable, and skill discovery reads the docs
  tree and source layout on every tool call (no cache), so framework
  updates — new/removed/renamed packages or pages, edited docs, new skills —
  are reflected immediately without restarting the server. Source
  directories without a usage page still appear, with empty languages,
  marking them as undocumented.
- Read-only: the server never writes files, executes code, or makes
  outbound network requests. The only socket it opens is the HTTP
  listener in `-http` mode.
- The docs root must contain `docs/public/usage/en/`; startup fails fast
  with a clear error otherwise. Missing `.agents/skills/` simply yields an
  empty skill list.
- Package names are validated against path traversal; unknown
  packages/languages/skills return tool errors (`isError: true`), not
  crash-level protocol errors.
- Notifications receive no response; unknown methods/tools follow MCP
  conventions.

## Limitations

- The HTTP transport is intentionally minimal: one JSON request/response per
  POST, no server-initiated SSE streams, no sessions and no resumability.
- One static bearer token only — no per-client identity or fine-grained
  authorization. Put TLS termination and per-client auth at a trusted reverse
  proxy for shared deployments; forwarded headers are not trusted.
- `SourceExists` in `list_packages` reflects a full repo checkout layout;
  in a docs-only deployment it may be false even though docs are served.

## See also

- [Root package](root.md)
- [`workflow` package](workflow.md)
- [Usage guide index](README.md)
