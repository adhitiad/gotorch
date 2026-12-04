# Mengumpulkan baseline performa yang dapat direproduksi pada satu host.
param(
    [string]$OutputDir = (Join-Path (Get-Location) 'benchmarks/local'),
    [string]$Benchtime = '200ms',
    [ValidateRange(1, 20)][int]$Count = 3,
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

$environmentPath = Join-Path $output 'environment.txt'
Set-Content -LiteralPath $environmentPath -Value $environment -Encoding utf8

$packages = @(
    './src/compute',
    './src/memory',
    './src/scheduler',
    './src/tensor',
    './src/compiler',
    './src/data',
    './src/quantization'
)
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
    $nameMatch = [regex]::Match($line, '^(?<name>Benchmark\S+?)(?:-\d+)?\s+\d+\s+\d+(?:\.\d+)?\s+ns/op')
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
        }
    }
    $samples[$name].Ns.Add([double]::Parse($nsMatch.Groups['value'].Value, $culture))
    $bytesMatch = [regex]::Match($line, '(?<value>\d+(?:\.\d+)?)\s+B/op')
    if ($bytesMatch.Success) {
        $samples[$name].Bytes.Add([double]::Parse($bytesMatch.Groups['value'].Value, $culture))
    }
    $allocsMatch = [regex]::Match($line, '(?<value>\d+(?:\.\d+)?)\s+allocs/op')
    if ($allocsMatch.Success) {
        $samples[$name].Allocs.Add([double]::Parse($allocsMatch.Groups['value'].Value, $culture))
    }
    $peakMatch = [regex]::Match($line, '(?<value>\d+(?:\.\d+)?)\s+peak-heap-bytes')
    if ($peakMatch.Success) {
        $samples[$name].PeakHeap.Add([double]::Parse($peakMatch.Groups['value'].Value, $culture))
    }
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
    'Raw output is in `benchmark.txt`; host metadata is in `environment.txt`.'
)
$summaryPath = Join-Path $output 'summary.md'
Set-Content -LiteralPath $summaryPath -Value $summary -Encoding utf8

Write-Host "Baseline written to $summaryPath"
