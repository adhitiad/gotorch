# Mengumpulkan baseline performa yang dapat direproduksi pada satu host.
param(
    [string]$OutputDir = (Join-Path (Get-Location) 'benchmarks/local'),
    [string]$Benchtime = '200ms',
    [ValidateRange(1, 20)][int]$Count = 5,
    [string]$BuildTags = '',
    [string]$Filter = 'Benchmark(CPUElementwise|CPUMatMulReference|CPUModelLevel|CPUWorkerScaling|PoolAllocateRelease|ArenaAllocateRelease|SubmitWait|ParallelFor|NewExecutionPlan|FullCompilePipeline|BatchConstruction|QuantizeInt8PerTensor|QuantizedMatMul|TensorCopy|ExecutionEngineColdStart|CPUElementwisePeakMemory)',
    [string]$NameFilter = '^Benchmark(ArenaAllocateRelease|PoolAllocateRelease/size=4096|CPUElementwise/(purego-reference|archsimd-cpu)/add/float32/contiguous/n=65536|CPUMatMulReference/float32/contiguous/n=(8|64)|SubmitWait/workers=4|ParallelFor/chunk=256|NewExecutionPlan|FullCompilePipeline|BatchConstruction|QuantizeInt8PerTensor|QuantizedMatMul|TensorCopy|ExecutionEngineColdStart|CPUElementwisePeakMemory|CPUModelLevel/mlp-small/batch=1/mixed|CPUWorkerScaling/(elementwise-add|matmul)/float32/(purego-reference|archsimd-cpu)/workers=(1|4))$'
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$output = if ([System.IO.Path]::IsPathRooted($OutputDir)) { $OutputDir } else { Join-Path (Get-Location) $OutputDir }
New-Item -ItemType Directory -Force -Path $output | Out-Null

function Get-CpuModel {
    try {
        $cpu = Get-CimInstance -ClassName Win32_Processor -ErrorAction Stop | Select-Object -First 1
        if ($cpu -and $cpu.Name) {
            return $cpu.Name.Trim()
        }
    } catch {
    }
    if (Test-Path -LiteralPath '/proc/cpuinfo') {
        $line = Get-Content -LiteralPath '/proc/cpuinfo' | Where-Object { $_ -match '^model name\s*:' } | Select-Object -First 1
        if ($line) {
            return ($line -split ':', 2)[1].Trim()
        }
    }
    return 'unknown'
}

# Daftar paket didefinisikan di sini agar metadata run mencatat cakupannya
# secara eksplisit; urutan ini adalah permukaan baseline terjadwal.
$packages = @(
    './src/compute',
    './src/memory',
    './src/scheduler',
    './src/tensor',
    './src/compiler',
    './src/data',
    './src/quantization'
)

$environment = @(
    "collected_utc=$([DateTime]::UtcNow.ToString('o'))",
    "go_version=$((& go version).Trim())",
    "os=$([System.Runtime.InteropServices.RuntimeInformation]::OSDescription)",
    "cpu_model=$(Get-CpuModel)",
    "logical_processors=$([Environment]::ProcessorCount)"
)
foreach ($key in @('GOOS', 'GOARCH', 'GOAMD64', 'GOARM64', 'GOEXPERIMENT', 'CGO_ENABLED')) {
    $value = (& go env $key).Trim()
    $environment += "$key=$value"
}
$environment += "filter=$Filter"
$environment += "name_filter=$NameFilter"
$environment += "benchtime=$Benchtime"
$environment += "count=$Count"
$environment += "build_tags=$BuildTags"
$environment += "go_flags=$((& go env GOFLAGS).Trim())"
$environment += "openblas_library=$($env:GOTORCH_OPENBLAS_LIBRARY)"
$environment += "packages=$($packages -join ',')"
$environment += "gomaxprocs_env=$(if ($env:GOMAXPROCS) { $env:GOMAXPROCS } else { 'unset-runtime-default' })"

# Identitas kode yang diukur wajib tercatat: tanpa head commit dan status
# dirty, angka tidak dapat direproduksi atau dibandingkan secara historis.
$gitHead = 'unknown'
$gitDirty = 'unknown'
try {
    $headLine = (& git -C $root rev-parse HEAD 2>$null | Select-Object -First 1)
    if ($headLine) { $gitHead = $headLine.Trim() }
} catch {
}
try {
    $statusLines = @(& git -C $root status --porcelain 2>$null)
    $gitDirty = if ($statusLines.Count -gt 0) { 'true' } else { 'false' }
} catch {
}
$environment += "git_head=$gitHead"
$environment += "git_dirty=$gitDirty"

$environmentPath = Join-Path $output 'environment.txt'
Set-Content -LiteralPath $environmentPath -Value $environment -Encoding utf8

# Snapshot mesin dari perintah diagnostik internal: fitur CPU terdeteksi,
# GOMAXPROCS efektif, dan backend terdaftar pada proses yang sama.
$machinePath = Join-Path $output 'machine.json'
try {
    Push-Location $root
    $machineLines = & go run ./cmd/gotorch --format=json env 2>&1
    $machineExit = $LASTEXITCODE
    Pop-Location
    if ($machineExit -ne 0) {
        throw "gotorch env gagal dengan exit code $machineExit"
    }
    Set-Content -LiteralPath $machinePath -Value ($machineLines -join "`n") -Encoding utf8
} catch {
    try { Pop-Location } catch { }
    Write-Warning "machine snapshot gagal dicatat: $_"
    Set-Content -LiteralPath $machinePath -Value '{"error":"machine snapshot unavailable"}' -Encoding utf8
}
$rawPath = Join-Path $output 'benchmark.txt'
if (Test-Path -LiteralPath $rawPath) {
    Remove-Item -LiteralPath $rawPath -Force
}
foreach ($package in $packages) {
    $slug = ($package -replace '^\./src/', '') -replace '/', '-'
    $cpuProfile = if ($package -eq './src/compute') { Join-Path $output 'cpu.prof' } else { Join-Path $output "cpu-$slug.prof" }
    $memProfile = if ($package -eq './src/compute') { Join-Path $output 'mem.prof' } else { Join-Path $output "mem-$slug.prof" }
    $arguments = @('test', '-run=^$', '-bench', $Filter, '-benchtime', $Benchtime, '-count', "$Count", '-benchmem', '-cpuprofile', $cpuProfile, '-memprofile', $memProfile)
    if ($BuildTags -ne '') {
        $arguments += "-tags=$BuildTags"
    }
    $arguments += $package
    & go @arguments 2>&1 | Tee-Object -FilePath $rawPath -Append
    if ($LASTEXITCODE -ne 0) {
        throw "go test benchmark failed for $package with exit code $LASTEXITCODE"
    }
}

$culture = [System.Globalization.CultureInfo]::InvariantCulture
$samples = @{}
foreach ($line in Get-Content -LiteralPath $rawPath) {
    $nameMatch = [regex]::Match($line, '^(?<name>Benchmark\S+?)(?:-\d+)?\s+(?<iters>\d+)\s+\d+(?:\.\d+)?\s+ns/op')
    if (-not $nameMatch.Success) {
        continue
    }
    $name = $nameMatch.Groups['name'].Value
    if ($name -notmatch $NameFilter) {
        continue
    }
    $nsMatch = [regex]::Match($line, '(?<value>\d+(?:\.\d+)?)\s+ns/op')
    if (-not $nsMatch.Success) {
        continue
    }
    if (-not $samples.ContainsKey($name)) {
        $samples[$name] = @{
            Ns       = [System.Collections.Generic.List[double]]::new()
            Bytes    = [System.Collections.Generic.List[double]]::new()
            Allocs   = [System.Collections.Generic.List[double]]::new()
            PeakHeap = [System.Collections.Generic.List[double]]::new()
            Raw      = [System.Collections.Generic.List[object]]::new()
        }
    }
    $nsValue = [double]::Parse($nsMatch.Groups['value'].Value, $culture)
    $samples[$name].Ns.Add($nsValue)
    $bytesValue = $null
    $bytesMatch = [regex]::Match($line, '(?<value>\d+(?:\.\d+)?)\s+B/op')
    if ($bytesMatch.Success) {
        $bytesValue = [double]::Parse($bytesMatch.Groups['value'].Value, $culture)
        $samples[$name].Bytes.Add($bytesValue)
    }
    $allocsValue = $null
    $allocsMatch = [regex]::Match($line, '(?<value>\d+(?:\.\d+)?)\s+allocs/op')
    if ($allocsMatch.Success) {
        $allocsValue = [double]::Parse($allocsMatch.Groups['value'].Value, $culture)
        $samples[$name].Allocs.Add($allocsValue)
    }
    $peakMatch = [regex]::Match($line, '(?<value>\d+(?:\.\d+)?)\s+peak-heap-bytes')
    if ($peakMatch.Success) {
        $samples[$name].PeakHeap.Add([double]::Parse($peakMatch.Groups['value'].Value, $culture))
    }
    # Sampel mentah mempertahankan iterasi dan seluruh metrik kustom
    # (MB/s dari SetBytes, elem/s, FLOP/s, peak-heap-bytes, dst) yang selama
    # ini terbuang dari ringkasan; inilah bahan skema results.json.
    $afterNs = $line.Substring($nsMatch.Index + $nsMatch.Length)
    $metricMap = [ordered]@{}
    foreach ($metricMatch in [regex]::Matches($afterNs, '(?<value>\d+(?:\.\d+)?)\s+(?<unit>[A-Za-z][A-Za-z0-9_.\-]*(?:/[A-Za-z0-9_.\-]+)*)')) {
        $unit = $metricMatch.Groups['unit'].Value
        if ($unit -in @('B/op', 'allocs/op')) { continue }
        $metricMap[$unit] = [double]::Parse($metricMatch.Groups['value'].Value, $culture)
    }
    $samples[$name].Raw.Add([pscustomobject][ordered]@{
            iterations    = [int]$nameMatch.Groups['iters'].Value
            ns_per_op     = $nsValue
            bytes_per_op  = $bytesValue
            allocs_per_op = $allocsValue
            metrics       = [pscustomobject]$metricMap
        })
}
if ($samples.Count -eq 0) {
    throw "no benchmark samples matched name filter: $NameFilter"
}

function Get-Median {
    param([System.Collections.Generic.List[double]]$Values)
    if ($Values.Count -eq 0) {
        return 0.0
    }
    $sorted = @($Values | Sort-Object)
    $middle = [int][math]::Floor($sorted.Count / 2)
    if ($sorted.Count % 2 -eq 1) {
        return $sorted[$middle]
    }
    return ($sorted[$middle - 1] + $sorted[$middle]) / 2.0
}

function Get-CVPercent {
    param([System.Collections.Generic.List[double]]$Values)
    if ($Values.Count -lt 2) {
        return 0.0
    }
    $mean = ($Values | Measure-Object -Average).Average
    if ($mean -eq 0) {
        return 0.0
    }
    $sumSq = 0.0
    foreach ($v in $Values) {
        $d = $v - $mean
        $sumSq += $d * $d
    }
    $stddev = [math]::Sqrt($sumSq / $Values.Count)
    return ($stddev / [math]::Abs($mean)) * 100.0
}

function Format-Number {
    param([double]$Value)
    return $Value.ToString('0.##', [System.Globalization.CultureInfo]::InvariantCulture)
}

$summary = @(
    '# Reproducible performance baseline',
    '',
    '## Environment',
    '',
    '```text'
) + $environment + @(
    '```',
    '',
    '## Results',
    '',
    '| Benchmark | ns/op (median) | ns/op CV% | B/op (median) | allocs/op (median) | peak-heap-bytes (median) | Samples |',
    '|---|---:|---:|---:|---:|---:|---:|'
)
foreach ($name in ($samples.Keys | Sort-Object)) {
    $entry = $samples[$name]
    $peakText = if ($entry.PeakHeap.Count -gt 0) { Format-Number (Get-Median $entry.PeakHeap) } else { 'n/a' }
    $summary += '| {0} | {1} | {2} | {3} | {4} | {5} | {6} |' -f @(
        $name,
        (Format-Number (Get-Median $entry.Ns)),
        (Format-Number (Get-CVPercent $entry.Ns)),
        (Format-Number (Get-Median $entry.Bytes)),
        (Format-Number (Get-Median $entry.Allocs)),
        $peakText,
        $entry.Ns.Count
    )
}
$summary += @(
    '',
    'Raw output is in `benchmark.txt`; host metadata is in `environment.txt` and `machine.json`; machine-readable results are in `results.json` (schema `gotorch-benchmark/1`).'
)
$summaryPath = Join-Path $output 'summary.md'
Set-Content -LiteralPath $summaryPath -Value $summary -Encoding utf8

# Dokumen hasil machine-readable (skema gotorch-benchmark/1). Berkas ini
# adalah bentuk yang stabil untuk perbandingan historis dan regresi;
# summary.md tetap menjadi tampilan manusia dari data yang sama.
$environmentMap = [ordered]@{}
foreach ($entryLine in $environment) {
    $separatorIndex = $entryLine.IndexOf('=')
    if ($separatorIndex -gt 0) {
        $environmentMap[$entryLine.Substring(0, $separatorIndex)] = $entryLine.Substring($separatorIndex + 1)
    }
}

$resultRows = @()
foreach ($name in ($samples.Keys | Sort-Object)) {
    $entry = $samples[$name]
    $metricKeys = @()
    foreach ($rawSample in $entry.Raw) {
        foreach ($property in $rawSample.metrics.PSObject.Properties) {
            if ($property.Name -notin $metricKeys) { $metricKeys += $property.Name }
        }
    }
    $metricMedians = [ordered]@{}
    foreach ($metricKey in $metricKeys) {
        $metricValues = [System.Collections.Generic.List[double]]::new()
        foreach ($rawSample in $entry.Raw) {
            $metricProperty = $rawSample.metrics.PSObject.Properties[$metricKey]
            if ($null -ne $metricProperty) { $metricValues.Add([double]$metricProperty.Value) }
        }
        $metricMedians[$metricKey] = Get-Median -Values $metricValues
    }
    $resultRows += [pscustomobject][ordered]@{
        benchmark = $name
        samples   = [object[]]@($entry.Raw)
        median    = [pscustomobject][ordered]@{
            ns_per_op     = Get-Median -Values $entry.Ns
            bytes_per_op  = if ($entry.Bytes.Count -gt 0) { Get-Median -Values $entry.Bytes } else { $null }
            allocs_per_op = if ($entry.Allocs.Count -gt 0) { Get-Median -Values $entry.Allocs } else { $null }
            metrics       = [pscustomobject]$metricMedians
        }
        cv_percent = [pscustomobject][ordered]@{
            ns_per_op = Get-CVPercent -Values $entry.Ns
        }
    }
}

$resultsDocument = [pscustomobject][ordered]@{
    schema         = 'gotorch-benchmark/1'
    collected_utc  = $environmentMap['collected_utc']
    git_head       = $gitHead
    git_dirty      = ($gitDirty -eq 'true')
    environment    = [pscustomobject]$environmentMap
    config         = [pscustomobject][ordered]@{
        benchtime   = $Benchtime
        count       = $Count
        build_tags  = $BuildTags
        filter      = $Filter
        name_filter = $NameFilter
        packages    = [string[]]$packages
    }
    results        = [object[]]$resultRows
}
$resultsPath = Join-Path $output 'results.json'
Set-Content -LiteralPath $resultsPath -Value ($resultsDocument | ConvertTo-Json -Depth 8) -Encoding utf8

Write-Host "Baseline written to $summaryPath"
