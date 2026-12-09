# adapterproto package

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/src/adapterproto` · Language: English

## Summary

Versioned (protocol version 1), authenticated, bounded wire protocol for
optional external compute workers: handshake exchanging a `polyglot`
advertisement, negotiated operation calls, chunked digest-verified tensor
payloads, cancellation, and graceful shutdown.

## Usage

```bash
go doc github.com/adhitiad/gotorch/src/adapterproto
go test ./src/adapterproto -count=1
```

## Contract

- Handshake is fail-closed: the first frame must be a hello with the
  supported protocol version and a credential the server's
  `Authenticator` accepts. A nil authenticator rejects every handshake.
  The callback returns the authenticated worker identity; applications
  bind it to existing gateway/fleet credential checks.
- After authentication the server sends its `polyglot.Advertisement`;
  the client negotiates it with `polyglot.Negotiate` against its
  `HostRequirements`. Incompatible negotiation fails the connection.
- Operations are Go handlers registered by the application and must
  match the advertisement exactly. The protocol never executes network
  commands or loads code.
- Payloads are length-framed, chunked above `MaxChunkBytes`, digest
  verified over the reassembled payload, and bounded by `Limits` on both
  sides. Version 1 supports contiguous row-major tensors only.
- Deadlines travel in the call header and bound the handler context;
  cancellation frames cancel the matching in-flight handler. Completed
  results are cached by (operation, request ID) with bounded entries and
  bytes; replaying a completed request ID returns the cached result
  without re-executing the handler.
- Client retries are bounded (`RetryPolicy`) and apply only to transport
  failures, always reusing the same request ID. Structured errors use a
  closed code set; handler error text is never forwarded.
- Shutdown is an explicit frame exchange: in-flight handlers are
  cancelled and awaited within a grace period before the connection
  closes.
- Tenant and correlation IDs propagate from the caller's observability
  context for attribution only; they never grant authorization. The
  idempotency cache is scoped by authenticated identity plus tenant.
  Tensor payloads are little-endian contiguous copies on the wire; no
  zero-copy or shared-memory semantics are assumed.

## Verification

```bash
go test ./src/adapterproto -count=1
```

## See also

- [Polyglot interoperability guide](../../guides/POLYGLOT_INTEROPERABILITY.md) · [`polyglot` package](polyglot.md) · [`gateway` package](gateway.md)
