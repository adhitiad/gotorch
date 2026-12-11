# Memory and Ownership Model

## Memory classes

- Parameter storage: persistent for model/session lifetime.
- User input storage: owned by caller or explicitly transferred.
- Output storage: ownership and validity documented by API.
- Activation storage: temporary for one execution/training step.
- Workspace: reusable scratch with explicit completion/lifetime.
- Distributed staging: buffers used for serialization/communication.

## Rules

- Views retain backing storage.
- A buffer cannot be reused while any view or asynchronous operation references it.
- Pooling is an optimization, not an ownership model.
- `sync.Pool` is opportunistic and may be cleared by GC; do not use it for deterministic resource accounting.
- Arena reset is legal only after all allocations from the arena are dead.
- Track allocated, active, cached, and peak bytes separately.
- Define behavior under allocation failure and memory pressure.

## Bounded scheduler and memory implementation

- `memory.Pool` implements `storage.Allocator` with an explicit cache keyed by exact byte size. It never uses `sync.Pool`, so active, allocated, cached and peak bytes are deterministic.
- `Pool.Allocate` returns zero-initialized storage. `Retain` creates an independent handle, and the backing buffer returns to the cache only after the final handle is released. A reused buffer is zeroed before it becomes visible again.
- `PoolConfig.MaxCachedBytes` caps cached bytes, and `MaxTotalBytes` caps all bytes counted by the pool including cached buffers. A zero limit means no bound for that dimension; the default cache is 64 MiB. Exceeding a limit returns `ErrMemoryLimit` instead of growing without bound.
- `memory.Arena` is a fixed-capacity bump allocator with 8-byte alignment. `Reset` and `Close` return `ErrArenaLive` while any handle from the arena is alive; they never invalidate a live handle.
- `memory.Workspace` owns named arenas. `Reset` validates every arena before clearing any of them, and `Close` stops arenas in reverse registration order. A failed `Close` leaves the workspace open so the caller can release handles and retry.
- `PoolStats`, `ArenaStats` and `WorkspaceStats` report allocated, active, cached and peak byte counts. Cache reuse and rejection counters make pressure and backpressure observable.
- Allocation failure, cancellation and closed lifecycles are ordinary errors (`ErrMemoryLimit`, `ErrPoolClosed`, `ErrArenaClosed`, `ErrArenaFull`, `ErrArenaLive`, `ErrWorkspaceClosed`); no invalid user input panics.

## Mapped read-only storage (T15)

- `storage.MmapReadOnly`/`MmapReadOnlyRegion` memetakan file read-only sebagai storage dengan handle independen (`Retain` mengembalikan handle baru). Region mapping meng-align offset ke granularity alokasi Windows / page size Linux dan mengekspos subrange logis.
- Mapped storage adalah strategi I/O/address-space: OS dapat melakukan demand paging; byte ter-map **bukan** bukti resident RAM. Akuntansi `storage.Stats()` melacak `open_mappings`, `mapped_bytes` (virtual bytes yang sedang ter-map), dan `outstanding_handles`.
- Fallback: `storage.OpenReadOnly/OpenReadOnlyStorage` mencoba mmap lalu fallback ke `OpenFileReadOnly` (ReaderAt berbasis file) bila mmap gagal/tidak didukung. `BoundedReaderAt` membatasi window ReaderAt.
- Lifecycle: final unmap/close hanya terjadi saat ref terakhir dilepas. Unmap/close gagal bersifat retry-safe (tidak double-unmap). Handle yang sudah di-`Release` tidak bisa dipakai lagi.
- Perubahan file setelah mapping: file sumber model tidak boleh dipendekkan/ditukar saat masih termap sebagai sumber aktif. Window mapping memvalidasi ukuran saat open; perubahan sesudahnya berperilaku platform-specific (mis. SIGBUS pada akses halaman di luar EOF di Unix, atau error I/O saat page-in di Windows), sehingga loader memvalidasi metadata sebelum open dan menolak reload ke file yang berubah. Penghapusan path: Linux mengizinkan unlink saat mapping aktif (data hidup sampai mapping terakhir dilepas); Windows membuka dengan share baca tanpa delete-share, sehingga delete/rename saat terbuka dapat ditolak sistem operasi — perlakukan sebagai error replace eksplisit, bukan fallback diam-diam.
- Akuntansi budget: loader mengadmisikan file ter-map pada kategori `mapped_virtual` sebesar ukuran file, terpisah dari estimasi heap materialisasi; `ResidentBytes()` bersifat best-effort per platform (Linux `/proc/self/statm`; Windows/other dapat `ErrUnsupportedBackend`) dan tidak pernah menjadi invariant kebenaran.
- Residency: `storage.Residency` memegang handle dasar immutable dan `Acquire()` memberi handle storage independen untuk session/pemakai; `Close()` residency tidak meng-invalidasi handle yang sudah di-acquire.
- Mapped weights interaction: tensor metadata is unchanged by backing-storage choice. Production kernel paths read values through `tensor.Read` → `storage.ReadAt` (audited across `nn`/`autograd`/`compute`/`transformer`; the only `unsafe` use is the optional BLAS backend operating on copied slices), so mmap and lazy storage materialize on first kernel touch. Parameter tensors retain their storage handles; the loaded model owns the file/residency handles and closes the model before file/residency, so closing the residency base never unmaps storage still retained by parameters. Mapped/lazy parameters are read-only (writes are rejected); optimizer updates require materialized mutable tensors.
- Mutable state stays off mapped storage: activations produced through `nn` operations are reserved from a configured `memory.Budget` (category `activations`) at the tensor conversion boundary — including tape snapshots of op outputs, attention outputs, direct allocations via `nn.Context.NewTensor` (dropout masks, control tensors, embedding index tensors), and backward gradient tensors when the caller passes `Context.BackwardContext` to `Tape.Backward`; reservations release when the owning tensor handles close. KV-cache growth is counted under the `MemoryKVCache` budget category when the cache is constructed with a budget (`NewKVCacheWithBudget`, or via `CachePolicy.Budget` which `generation.Generator` and `inference.TextGenerator` pass through), and session staging is reserved per request. Remaining heap paths are short-lived temporaries inside primitive autograd tensor arithmetic and gradient-accumulation copies inside backward; those are owned by the single op/backward execution and are not budget-reserved. No mapped-write design is approved or implemented.
- Current limitations: packed GEMM binding is opt-in (`LoadOptions.PackedWeights`) for the declared quantized types including Q6_K (TASK_36); the dense dequantized path remains the default and rows not divisible by their block size stay dense. Resident RSS reporting remains best-effort/platform-specific (`ResidentBytes` returns `ErrUnsupportedBackend` on Windows; test-level sampling uses working-set counters instead).
