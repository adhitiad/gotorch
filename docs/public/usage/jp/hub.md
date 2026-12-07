# `hub` package

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/src/hub`

## Summary

`hub` defines an optional, provider-neutral interface for model artifact distribution. It currently contains contract types only (no network/provider implementation). Revisions must be pinned; mutable refs such as `latest` are rejected by `RevisionID.Validate()`. Checksum verification is an integrity signal, not identity authentication or a signature.

## Notes

- No remote hub client is implemented.
- Implementations must not execute artifact contents.
- Keep provider-specific features outside core packages.