# TASK_7 — Security audit T7.9 (transport, checkpoint, worker inputs, artifacts)

> **Scope:** code-and-test review of the surfaces T7.9 names: transport authentication, checkpoint file limits, worker inputs, and training artifact exposure. **Method:** read the enforcing code and the tests that pin it; no new penetration test was run. Findings state the control, its evidence, and the residual risk that remains. Public contract text lives in `docs/public/guides/DISTRIBUTED.md` (Security, Limits) and `CORE_CONTRACTS.md`; this file is the audit record, not a user guide.

## 1. Transport authentication

- **Control:** a network endpoint refuses to start without access control. Unless the explicit `AllowInsecure` test opt-in is set, `TCPTransport` requires `TLSPolicyRequired`, a certificate/key pair, a CA bundle, and `tls.RequireAndVerifyClientCert` (mutual TLS). The CA bundle feeds both `RootCAs` and `ClientCAs`, so server and client certificates are both verified against it.
- **Handshake ordering:** inbound connections complete the TLS handshake and pass `Authenticator.AuthenticatePeer` before any frame is read; every message then passes `AuthenticateMessage`. An unauthenticated peer cannot reach the framing layer.
- **Evidence:** `TestMultiProcessDDPWeightedTLS` runs full DDP training over mutual TLS with generated CA/certs on loopback; transport validation tests reject plaintext/one-way configurations where the policy requires mTLS. Bug found and fixed in T7.5: `tls_config.go` PEM handling now uses `encoding/pem` (DER bytes for the CA pool, working `ExtractCertificateInfo`/`VerifyCertificateChain`).
- **Residual risk:** mTLS authenticates the peer *node*; it does not authorize ranks. The default `NoopAuthenticator` performs no application-level checks — acceptable only where mTLS or a trusted local transport already authenticates peers. `AllowInsecure` disables all of this and must be treated as a test-only escape hatch; reaching a network endpoint with it set is a deployment/configuration error, not a code path the library can detect.

## 2. Worker inputs and resource bounds

- **Control:** `ResourceLimits` (`src/distributed/limits.go`) bounds every remotely influenceable allocation: `MaxMessageSize` 1 MiB, `MaxTensorElements` 1,000,000, `MaxTensorBytes` 1 GiB, `MaxWorldSize` 64, plus dial/RPC/collective timeouts, heartbeat interval/timeout (timeout must exceed interval), inbound connection cap, and receive-queue backpressure. Zero/invalid limits are rejected at construction.
- **Identity:** `ValidateMembership` rejects duplicate ranks/worker IDs and inconsistent run metadata; DDP constructors cross-check sampler identity against engine rank/world (`errs.ErrInvalidDistributedID`). Terminal workers rejoin only with identical identity (including rank); stale-epoch identities are rejected.
- **Wire validation:** `NetworkCollectiveEngine` validates dtype, shape, tensor byte/element limits, chunk metadata consistency, duplicate chunks, and sequence order before applying any collective result. Chunk-aware `MessageDedupe` (bounded window per worker, 4096 entries) drops at-least-once duplicate deliveries before sequence processing. Malformed headers, unknown ops/kinds/dtypes, truncated payloads, and malformed acknowledgements are rejected with the `errs` taxonomy.
- **Evidence:** wire-payload validation tests, `TestNetworkDuplicateMessageDropped`, `TestDDPTrainerIdentityMismatchRejected`, `TestDDPTrainerBoundedPayloadRejected`, heartbeat/stale-membership tests in `fault_tolerance_test.go`.
- **Residual risk:** bounds stop resource exhaustion, not a correctly framed but semantically wrong contribution from an authenticated rank (e.g. poisoned gradients). Byzantine-rank tolerance is out of scope and not claimed; the trust boundary is "authenticated peers are correct participants", enforced by construction-time identity checks.

## 3. Checkpoint file safety

- **Training checkpoints (v3):** reads are capped at 256 MiB (`maxCheckpointFileBytes`, enforced by `Stat` and by `io.LimitReader`); per-entry caps bound model/optimizer/metadata fields (1 GiB per entry, 256 B run ID) and are re-checked during decode before allocation/slicing. A SHA-256 trailer over the payload is verified **before** any field is parsed. `UnmarshalBinary` assigns the receiver only after full validation; `RestoreAll` snapshots and rolls back on failure, so a corrupt or mismatched checkpoint cannot partially mutate trainer state.
- **Distributed checkpoints:** manifest sidecar reads are byte-bounded; format v2 carries a SHA-256 trailer; `LoadForResume` cross-checks identity and shard lengths against the manifest before any collective runs.
- **Write path:** both packages write via temp file in the target directory + `Sync` + atomic rename, cleaning the temp file on failure. Temp files are created with `os.CreateTemp` (0600), and the renamed checkpoint inherits those permissions.
- **Evidence:** `TestCheckpointV3ChecksumRejectsCorruption`, `TestCheckpointValidateRejectsBadV3Fields`, `TestDistributedCheckpointChecksumRejectsCorruption`, `TestLoadAllShardsCoordinatorRecovery` (corrupt latest shard checkpoint fails the whole load).
- **Residual risk (declared):** the SHA-256 trailer is **integrity, not authenticity** — anyone able to write the file can recompute it. There is no signature and no encryption. Protecting checkpoint authenticity/confidentiality is an operator responsibility (directory permissions, trusted storage). This is stated in the public contracts and must not be upgraded in wording without an actual signature scheme.

## 4. Training artifact exposure

- **Contents:** a training checkpoint is plaintext model parameters/buffers plus optimizer, scheduler, sampler, and RNG state; a distributed checkpoint adds a plaintext JSON manifest sidecar (run ID, epoch, world/rank, shard layout and counts). Anyone who can read the artifact can reconstruct the model and optimizer state — treat checkpoint directories as sensitive as the model itself.
- **Secrets:** no private key material is committed to the repository (tree-wide search for PEM private-key headers returned no matches at audit time); TLS test certificates are generated ephemerally by the test harness. Certificate/key load errors do not embed key material in messages. Operators supply cert/key/CA files externally and are responsible for their file permissions and rotation.
- **Residual risk:** the checkpoint *directory* created by training `Save` uses 0755 (traversable/listable by other local users; files inside are 0600, so contents stay private). Deployments that care about metadata exposure (filenames, sizes, run IDs in sidecars) should use a dedicated directory with restrictive permissions.

## 5. Recommendations (non-blocking, tracked here)

1. If checkpoint authenticity across untrusted storage ever becomes a requirement, add an explicit signature field with a new format version — do not reinterpret the SHA-256 trailer as a MAC.
2. Deployment guidance should set the checkpoint directory to owner-only permissions (0755 is the library default for created directories).
3. Keep `AllowInsecure` out of any production configuration template; review templates for it like a credential.

**Audit conclusion:** the named surfaces have enforcing code with regression tests and declared residuals. No blocking finding was identified in this review; the open items above are documented limitations/recommendations, not hidden gaps.

## 6. Addendum (2026-12-06): race-detector verification

After installing WinLibs GCC 16.2.0 (UCRT) locally, `go test -race ./...` was run on this host. The detector found one production data race: `WorkerManager.Member()` (and the identical `Membership` accessors `Member`/`MemberByRank`/`Members`) returned pointers to internal `Member` records after releasing the lock, so callers reading fields raced with locked writers (`CheckStale` marking a worker `Failed`). Fix: all six accessors now return copies (`*member` dereferenced under the lock), making the returned values safe to read concurrently; no caller depended on mutating through the returned pointer. After the fix, targeted race runs (`src/training`, `src/distributed`, `src/data`) and the full `go test -race ./...` pass on Windows/AMD64. The Linux CI race job remains the cross-platform authority (native Linux runners), but local race evidence now exists and caught a bug that non-race tests could not.
