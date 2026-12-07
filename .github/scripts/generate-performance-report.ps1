# Menghasilkan laporan performa machine-readable (JSON) dan Markdown dari
# artefak mentah: results.json collector GoTorch (schema gotorch-benchmark/1)
# dan/atau results.json harness PyTorch (schema pytorch-benchmark/1).
# Laporan dapat diregenerasi kapan pun dari artefak sumber yang sama;
# angka di dalamnya selalu merujuk kembali ke file sumber + git head-nya.
param(
    [Parameter(Mandatory = $true)][string]$GoReference,
    [string]$GoSIMD = '',
    [string]$PyTorch = '',
    [Parameter(Mandatory = $true)][string]$OutputJson,
    [Parameter(Mandatory = $true)][string]$OutputMd
)

$ErrorActionPreference = 'Stop'

function Get-ResultsIndex {
    param([string]$Path, [string]$ExpectedSchema)
    $doc = Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json
    if ($doc.schema -ne $ExpectedSchema) {
        throw "$Path is not a $ExpectedSchema document (schema=$($doc.schema))"
    }
    $index = @{}
    foreach ($entry in $doc.results) {
        $index[[string]$entry.benchmark] = $entry
        if ($null -ne $entry.workload) {
            $index[[string]$entry.workload + '|' + [string]$entry.mode] = $entry
        }
    }
    return @{ Index = $index; Doc = $doc }
}

function Get-MedianNs {
    param($Index, [string]$Key)
    if ($Index.ContainsKey($Key)) {
        return [double]$Index[$Key].median.ns_per_op
    }
    return $null
}

$goRefLoaded = Get-ResultsIndex -Path $GoReference -ExpectedSchema 'gotorch-benchmark/1'
$goSimdLoaded = $null
if ($GoSIMD -ne '') {
    $goSimdLoaded = Get-ResultsIndex -Path $GoSIMD -ExpectedSchema 'gotorch-benchmark/1'
}
$torchLoaded = $null
if ($PyTorch -ne '') {
    $torchLoaded = Get-ResultsIndex -Path $PyTorch -ExpectedSchema 'pytorch-benchmark/1'
}

# Peta workload harness -> nama benchmark seri Go. Nilai null berarti seri
# tersebut tidak ada di artifak collector (dicatat apa adanya di laporan).
$workloadMap = @(
    [pscustomobject]@{
        Workload = 'elementwise-add-n65536'; Equivalence = 'exact'
        GoReference = 'BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=65536'
        GoSIMD      = 'BenchmarkCPUElementwise/archsimd-cpu/add/float32/contiguous/n=65536'
        GoNote      = ''
    },
    [pscustomobject]@{
        Workload = 'elementwise-relu-n65536'; Equivalence = 'exact'
        GoReference = 'BenchmarkCPUElementwiseUnary/purego-reference/relu/float32/contiguous/n=65536'
        GoSIMD      = 'BenchmarkCPUElementwiseUnary/archsimd-cpu/relu/float32/contiguous/n=65536'
        GoNote      = ''
    },
    [pscustomobject]@{
        Workload = 'reduction-sum-n1048576'; Equivalence = 'exact'
        GoReference = 'BenchmarkCPUReduction/sum/float32/n=1048576'
        GoSIMD      = $null
        GoNote      = 'Go reduction benchmark is reference-only; no SIMD series exists.'
    },
    [pscustomobject]@{
        Workload = 'matmul-n64'; Equivalence = 'exact'
        GoReference = 'BenchmarkCPUMatMulReference/float32/contiguous/n=64'
        GoSIMD      = $null
        GoNote      = 'Comparative SIMD series starts at n=32; no SIMD n=64 series exists.'
    },
    [pscustomobject]@{
        Workload = 'matmul-n256'; Equivalence = 'exact'
        GoReference = 'BenchmarkCPUComparativeMatMul/purego-reference/float32/n=256'
        GoSIMD      = 'BenchmarkCPUComparativeMatMul/archsimd-cpu/float32/n=256'
        GoNote      = 'Like-for-like optimized Go pairing is the OpenBLAS path (not in collector artifacts).'
    },
    [pscustomobject]@{
        Workload = 'mlp-forward-batch1'; Equivalence = 'exact'
        GoReference = 'BenchmarkCPUModelLevel/mlp-small/batch=1/mixed'
        GoSIMD      = $null
        GoNote      = 'Go model-level benchmark drives the reference backend explicitly.'
    },
    [pscustomobject]@{
        Workload = 'decoder-forward-seq64'; Equivalence = 'shape-equivalent-approximate'
        GoReference = $null
        GoSIMD      = $null
        GoNote        = 'Transformer package is not in the collector series; see the inference audit for Go-side numbers.'
    }
)

$rows = @()
foreach ($w in $workloadMap) {
    $goRefNs = if ($w.GoReference) { Get-MedianNs -Index $goRefLoaded.Index -Key $w.GoReference } else { $null }
    $goSimdLoadedNs = $null
    if ($null -ne $goSimdLoaded -and $w.GoSIMD) {
        $goSimdLoadedNs = Get-MedianNs -Index $goSimdLoaded.Index -Key $w.GoSIMD
    }
    $torchEager = $null
    $torchCompile = $null
    $torchCompileTime = $null
    $torchCompileStatus = 'not-run'
    if ($null -ne $torchLoaded) {
        $eagerKey = $w.Workload + '|eager'
        $compileKey = $w.Workload + '|compile'
        if ($torchLoaded.Index.ContainsKey($eagerKey)) {
            $e = $torchLoaded.Index[$eagerKey]
            if ($e.status -eq 'ok') { $torchEager = [double]$e.median_ns_per_op }
        }
        if ($torchLoaded.Index.ContainsKey($compileKey)) {
            $c = $torchLoaded.Index[$compileKey]
            $torchCompileStatus = [string]$c.status
            if ($c.status -eq 'ok') {
                $torchCompile = [double]$c.median_ns_per_op
                $torchCompileTime = [double]$c.compile_time_s
            }
        }
    }
    $rows += [pscustomobject][ordered]@{
        workload = $w.Workload
        equivalence = $w.Equivalence
        go_purego_ns_per_op = $goRefNs
        go_simd_ns_per_op = $goSimdLoadedNs
        pytorch_eager_ns_per_op = $torchEager
        pytorch_compile_ns_per_op = $torchCompile
        pytorch_compile_time_s = $torchCompileTime
        pytorch_compile_status = $torchCompileStatus
        ratio_go_purego_over_pytorch_eager = if ($null -ne $goRefNs -and $null -ne $torchEager -and $torchEager -gt 0) { [math]::Round($goRefNs / $torchEager, 1) } else { $null }
        ratio_go_simd_over_pytorch_eager = if ($null -ne $goSimdLoadedNs -and $null -ne $torchEager -and $torchEager -gt 0) { [math]::Round($goSimdLoadedNs / $torchEager, 1) } else { $null }
        note = $w.GoNote
    }
}

$supportMatrix = @(
    [pscustomobject][ordered]@{ area = 'elementwise binary/unary (contiguous)'; purego = 'measured'; simd = 'measured (staged)'; openblas = 'unsupported'; pytorch = 'measured eager; compile failed (host compiler probe)' },
    [pscustomobject][ordered]@{ area = 'reductions'; purego = 'measured'; simd = 'backend exists, no benchmark series'; openblas = 'unsupported'; pytorch = 'measured eager; compile failed (host compiler probe)' },
    [pscustomobject][ordered]@{ area = 'matmul'; purego = 'measured'; simd = 'measured (staged)'; openblas = 'measured in CI job only (not paired here)'; pytorch = 'measured eager + compile' },
    [pscustomobject][ordered]@{ area = 'mlp forward'; purego = 'measured'; simd = 'unsupported in benchmark series'; openblas = 'unsupported'; pytorch = 'measured eager; compile failed (host compiler probe)' },
    [pscustomobject][ordered]@{ area = 'decoder forward'; purego = 'measured (audit series, not collector)'; simd = 'unsupported'; openblas = 'unsupported'; pytorch = 'measured eager (shape-equivalent-approximate); compile failed' },
    [pscustomobject][ordered]@{ area = 'gpu execution'; purego = 'n/a'; simd = 'n/a'; openblas = 'n/a'; pytorch = 'not measured (no CUDA device on reference host)' }
)

function Format-Ns {
    param($Value)
    if ($null -eq $Value) { return 'n/a' }
    return ([double]$Value).ToString('N0', [System.Globalization.CultureInfo]::InvariantCulture)
}

function Get-SourceBlock {
    param($Loaded, [string]$Path)
    if ($null -eq $Loaded) { return $null }
    return [pscustomobject][ordered]@{
        source = $Path
        collected_utc = $Loaded.Doc.collected_utc
        git_head = $Loaded.Doc.git_head
        git_dirty = $Loaded.Doc.git_dirty
    }
}

$torchSource = $null
if ($null -ne $torchLoaded) {
    $torchSource = [pscustomobject][ordered]@{
        source = $PyTorch
        collected_utc = $torchLoaded.Doc.collected_utc
        environment = $torchLoaded.Doc.environment
    }
}

$report = [pscustomobject][ordered]@{
    schema = 'gotorch-performance-report/1'
    generated_utc = [DateTime]::UtcNow.ToString('o')
    sources = [pscustomobject][ordered]@{
        go_reference = Get-SourceBlock -Loaded $goRefLoaded -Path $GoReference
        go_simd = Get-SourceBlock -Loaded $goSimdLoaded -Path $GoSIMD
        pytorch = $torchSource
    }
    claim_labels = [pscustomobject][ordered]@{
        measured = 'Median ns/op of recorded samples on the recorded host and configuration; ratios are quotients of those medians, not guarantees.'
        unsupported = 'Configurations marked unsupported or failed in the support matrix and per-workload status fields have no measured value and must not be interpolated.'
        projections = 'None. This report contains no projections or estimates.'
    }
    support_matrix = $supportMatrix
    comparative_rows = [object[]]$rows
}

Set-Content -LiteralPath $OutputJson -Value ($report | ConvertTo-Json -Depth 8) -Encoding utf8

$md = @()
$md += '# Performance report (generated)'
$md += ''
$md += "Generated: $($report.generated_utc). Regenerate with ``.github/scripts/generate-performance-report.ps1`` from the same raw artifacts listed under Sources."
$md += ''
$md += '## Sources'
$md += ''
$md += '| Series | Collected (UTC) | Git head | Dirty tree |'
$md += '|---|---|---|---|'
$md += "| Go reference (Pure Go) | $($goRefLoaded.Doc.collected_utc) | $($goRefLoaded.Doc.git_head) | $($goRefLoaded.Doc.git_dirty) |"
if ($null -ne $goSimdLoaded) {
    $md += "| Go SIMD | $($goSimdLoaded.Doc.collected_utc) | $($goSimdLoaded.Doc.git_head) | $($goSimdLoaded.Doc.git_dirty) |"
}
if ($null -ne $torchLoaded) {
    $md += "| PyTorch harness | $($torchLoaded.Doc.collected_utc) | n/a (external harness) | n/a |"
}
$md += ''
$md += 'A dirty-tree source (git_dirty=true) is an interim snapshot: regenerate from a clean tree before quoting as a publishable baseline.'
$md += ''
$md += '## Comparative medians (ns/op, same host, threads=1 for the PyTorch side)'
$md += ''
$md += '| Workload | Equivalence | Go Pure Go | Go SIMD | PyTorch eager | PyTorch compile |'
$md += '|---|---|---:|---:|---:|---:|'
foreach ($row in $rows) {
    $md += "| $($row.workload) | $($row.equivalence) | $(Format-Ns $row.go_purego_ns_per_op) | $(Format-Ns $row.go_simd_ns_per_op) | $(Format-Ns $row.pytorch_eager_ns_per_op) | $(Format-Ns $row.pytorch_compile_ns_per_op) |"
}
$md += ''
$md += 'Ratios (Go ns/op divided by PyTorch eager ns/op) are in the JSON report. Vendor-BLAS matmul on the PyTorch side pairs like-for-like with Go optimized paths, not with the scalar Pure Go reference; decoder equivalence is shape-equivalent-approximate. Compile-mode failures on the reference host are recorded per workload in the JSON report (`pytorch_compile_status`) and must be shown wherever compile numbers are quoted.'
$md += ''
$md += '## Support matrix'
$md += ''
$md += '| Area | Pure Go | SIMD | OpenBLAS | PyTorch |'
$md += '|---|---|---|---|---|'
foreach ($entry in $supportMatrix) {
    $md += "| $($entry.area) | $($entry.purego) | $($entry.simd) | $($entry.openblas) | $($entry.pytorch) |"
}
$md += ''
$md += '## Regeneration'
$md += ''
$md += '```powershell'
$md += 'pwsh -NoProfile -File .github/scripts/collect-benchmarks.ps1 -OutputDir benchmarks/local -Benchtime 200ms -Count 5'
if ($null -ne $goSimdLoaded) {
    $md += '$env:GOEXPERIMENT=''simd''; pwsh -NoProfile -File .github/scripts/collect-benchmarks.ps1 -OutputDir benchmarks/local-simd -Benchtime 200ms -Count 5'
}
$md += 'py tools/pytorch-benchmark/pytorch_benchmark.py --output tools/pytorch-benchmark/results.json'
$md += '```'
$md += ''
$md += 'Then re-run this generator with the new artifact paths. Measured values, unsupported configurations, and projections are labeled in the JSON report; this report contains no projections.'
Set-Content -LiteralPath $OutputMd -Value $md -Encoding utf8

Write-Host "Report written to $OutputMd and $OutputJson"

