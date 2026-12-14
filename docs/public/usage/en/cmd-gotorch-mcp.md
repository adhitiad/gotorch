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
GOTORCH_MCP_TOKEN=secret go run ./cmd/gotorch-mcp -http 127.0.0.1:8080
go run ./cmd/gotorch-mcp -version
```

Remote clients send `Authorization: Bearer <token>` when a token is set.

## Tools

| Tool | Purpose |
| --- | --- |
| `list_packages` | Every documented package/executable: name, import path, languages, doc paths, status, source presence |
| `get_package_docs` | Full Markdown of one page (`name`, optional `language`: en/id/jp/zh) |
| `search_docs` | Case-insensitive substring search (`query`, optional `language`/`limit`) with line numbers and snippets |
| `list_skills` | Repository skills with name, description, and path |
| `get_skill` | Full `SKILL.md` content by skill directory name |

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

- The HTTP transport is intentionally minimal: single JSON request/response
  per POST, no server-initiated SSE streams or session resumability.
- One static bearer token only — no per-client identity. Put TLS and
  per-client auth at a reverse proxy for shared deployments.
- `SourceExists` in `list_packages` reflects a full repo checkout layout;
  in a docs-only deployment it may be false even though docs are served.

## See also

- [Root package](root.md)
- [`workflow` package](workflow.md)
- [Usage guide index](README.md)
