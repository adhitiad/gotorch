# Performance report (generated)

Generated: 2026-12-07T06:35:14.7060623Z. Regenerate with `.github/scripts/generate-performance-report.ps1` from the same raw artifacts listed under Sources.

## Sources

| Series | Collected (UTC) | Git head | Dirty tree |
|---|---|---|---|
| Go reference (Pure Go) | 2026-12-07T05:31:32.9688060Z | 7bff2dc90160a1db5d8f1ddb88a0cb423eaaab39 | True |
| Go SIMD | 2026-12-07T06:29:59.0725058Z | 7bff2dc90160a1db5d8f1ddb88a0cb423eaaab39 | True |
| PyTorch harness | 2026-12-07T06:28:28.984029+00:00 | n/a (external harness) | n/a |

A dirty-tree source (git_dirty=true) is an interim snapshot: regenerate from a clean tree before quoting as a publishable baseline.

## Comparative medians (ns/op, same host, threads=1 for the PyTorch side)

| Workload | Equivalence | Go Pure Go | Go SIMD | PyTorch eager | PyTorch compile |
|---|---|---:|---:|---:|---:|
| elementwise-add-n65536 | exact | 2,026,126 | 483,626 | 11,304 | n/a |
| elementwise-relu-n65536 | exact | n/a | n/a | 8,229 | n/a |
| reduction-sum-n1048576 | exact | n/a | n/a | 104,841 | n/a |
| matmul-n64 | exact | 371,183 | n/a | 9,198 | 35,522 |
| matmul-n256 | exact | n/a | n/a | 337,718 | 394,540 |
| mlp-forward-batch1 | exact | 70,050 | n/a | 28,388 | n/a |
| decoder-forward-seq64 | shape-equivalent-approximate | n/a | n/a | 7,116,169 | n/a |

Ratios (Go ns/op divided by PyTorch eager ns/op) are in the JSON report. Vendor-BLAS matmul on the PyTorch side pairs like-for-like with Go optimized paths, not with the scalar Pure Go reference; decoder equivalence is shape-equivalent-approximate. Compile-mode failures on the reference host are recorded per workload in the JSON report (`pytorch_compile_status`) and must be shown wherever compile numbers are quoted.

## Support matrix

| Area | Pure Go | SIMD | OpenBLAS | PyTorch |
|---|---|---|---|---|
| elementwise binary/unary (contiguous) | measured | measured (staged) | unsupported | measured eager; compile failed (host compiler probe) |
| reductions | measured | backend exists, no benchmark series | unsupported | measured eager; compile failed (host compiler probe) |
| matmul | measured | measured (staged) | measured in CI job only (not paired here) | measured eager + compile |
| mlp forward | measured | unsupported in benchmark series | unsupported | measured eager; compile failed (host compiler probe) |
| decoder forward | measured (audit series, not collector) | unsupported | unsupported | measured eager (shape-equivalent-approximate); compile failed |
| gpu execution | n/a | n/a | n/a | not measured (no CUDA device on reference host) |

## Regeneration

```powershell
pwsh -NoProfile -File .github/scripts/collect-benchmarks.ps1 -OutputDir benchmarks/local -Benchtime 200ms -Count 5
$env:GOEXPERIMENT='simd'; pwsh -NoProfile -File .github/scripts/collect-benchmarks.ps1 -OutputDir benchmarks/local-simd -Benchtime 200ms -Count 5
py tools/pytorch-benchmark/pytorch_benchmark.py --output tools/pytorch-benchmark/results.json
```

Then re-run this generator with the new artifact paths. Measured values, unsupported configurations, and projections are labeled in the JSON report; this report contains no projections.
