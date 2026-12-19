# Menurunkan tabel perbandingan berpasangan dari artefak benchmark mentah.
# Skrip ini TIDAK menjalankan benchmark dan TIDAK mengisi sel yang kosong:
# hanya meringkas sampel yang sudah tersimpan, lalu menolak pairing yang
# strata lingkungannya tidak cocok.
param(
    [Parameter(Mandatory = $true)][string]$GoText,
    [Parameter(Mandatory = $true)][string]$ExternalJson,
    [string]$EnvironmentJson = '',
    # JSON objek { "nama-yang-dideklarasikan": "nama-benchmark-Go-aktual" }.
    # Alias hanya dipakai bila dideklarasikan operator; skrip tidak menebak rename.
    [string]$AliasJson = '',
    [string]$ExternalName = 'external',
    [string]$Output = '',
    [double]$MaxCVPercent = 20.0,
    [switch]$Strict
)

$ErrorActionPreference = 'Stop'

function Get-Stats {
    param($Samples)
    $values = @($Samples | ForEach-Object { [double]$_ })
    if ($values.Count -eq 0) { return $null }
    $sorted = @($values | Sort-Object)
    $n = $sorted.Count
    $mean = ($sorted | Measure-Object -Average).Average
    $variance = 0.0
    foreach ($value in $sorted) {
        $variance += [math]::Pow($value - $mean, 2)
    }
    $variance = $variance / $n
    $sd = [math]::Sqrt($variance)
    $cv = if ($mean -gt 0) { ($sd / $mean) * 100.0 } else { 0.0 }
    $median = if ($n % 2 -eq 1) {
        $sorted[[int][math]::Floor($n / 2)]
    } else {
        $mid = [int]($n / 2)
        ($sorted[$mid - 1] + $sorted[$mid]) / 2.0
    }
    $idx50 = [int][math]::Ceiling(0.50 * $n) - 1
    $idx95 = [int][math]::Ceiling(0.95 * $n) - 1
    [pscustomobject]@{
        N      = $n
        Median = $median
        P50    = $sorted[$idx50]
        P95    = $sorted[$idx95]
        Mean   = $mean
        CV     = $cv
    }
}

function Format-Number {
    param($Value, [string]$Pattern = 'N0')
    if ($null -eq $Value) { return 'n/a' }
    return ([double]$Value).ToString($Pattern, [System.Globalization.CultureInfo]::InvariantCulture)
}

function Read-GoSamples {
    param([string]$Path)
    $table = @{}
    foreach ($line in Get-Content -LiteralPath $Path) {
        if ($line -notmatch '^(?<name>Benchmark\S+)\s+\d+\s+(?<ns>[0-9.]+) ns/op') { continue }
        $name = $Matches['name']
        $value = [double]::Parse($Matches['ns'], [System.Globalization.CultureInfo]::InvariantCulture)
        if (-not $table.ContainsKey($name)) {
            $table[$name] = New-Object System.Collections.Generic.List[double]
        }
        $table[$name].Add($value)
    }
    if ($table.Count -eq 0) { throw "no benchmark samples parsed from $Path" }
    return $table
}

function Resolve-GoName {
    param([string]$Equivalent)
    if ([string]::IsNullOrWhiteSpace($Equivalent)) { return $null }
    # Anotasi dalam tanda kurung (mis. "(n=256: ...)") bukan bagian dari nama benchmark.
    return ($Equivalent.Trim() -split '\s+')[0]
}

$goSamples = Read-GoSamples -Path $GoText
$external = Get-Content -LiteralPath $ExternalJson -Raw | ConvertFrom-Json

$aliases = @{}
if ($AliasJson -ne '') {
    $aliasDoc = Get-Content -LiteralPath $AliasJson -Raw | ConvertFrom-Json
    foreach ($property in $aliasDoc.PSObject.Properties) {
        $aliases[$property.Name] = [string]$property.Value
    }
}

$strataStatus = 'not_checked'
$strataReason = 'EnvironmentJson tidak diberikan; strata thread tidak dapat divalidasi.'
if ($EnvironmentJson -ne '') {
    $envDoc = Get-Content -LiteralPath $EnvironmentJson -Raw | ConvertFrom-Json
    $goProcs = $envDoc.gomaxprocs_go
    $extThreads = $envDoc.threads_external
    if ($null -ne $goProcs -and $null -ne $extThreads) {
        if ([int]$goProcs -eq [int]$extThreads) {
            $strataStatus = 'matched'
            $strataReason = "GOMAXPROCS Go=$goProcs, thread eksternal=$extThreads."
        } else {
            $strataStatus = 'mismatch'
            $strataReason = "GOMAXPROCS Go=$goProcs tetapi thread eksternal=$extThreads; pairing ditolak."
        }
    }
}

$rows = New-Object System.Collections.Generic.List[object]
foreach ($result in @($external.results)) {
    $goName = Resolve-GoName -Equivalent $result.go_equivalent
    $aliasNote = ''
    if ($goName -and $aliases.ContainsKey($goName)) {
        $aliasNote = "alias $goName -> $($aliases[$goName])"
        $goName = $aliases[$goName]
    }
    $goStats = $null
    if ($goName -and $goSamples.ContainsKey($goName)) {
        $goStats = Get-Stats -Samples $goSamples[$goName]
    }

    $extStats = $null
    $extNote = ''
    if ($result.status -eq 'ok' -and $result.samples_ns_per_op) {
        $extStats = Get-Stats -Samples $result.samples_ns_per_op
    } elseif ($result.status -eq 'ok' -and $null -ne $result.median_ns_per_op) {
        # Tanpa sampel mentah, p95 tidak boleh diturunkan dari median.
        $extStats = [pscustomobject]@{
            N = 0; Median = [double]$result.median_ns_per_op; P50 = $null
            P95 = $null; Mean = $null; CV = [double]$result.cv_percent
        }
        $extNote = 'median tercatat, sampel mentah tidak tersedia'
    } elseif ($result.status -ne 'ok') {
        $extNote = "status=$($result.status)"
    }

    $verdict = 'not_run'
    $ratio = $null
    if ($strataStatus -eq 'mismatch') {
        $verdict = 'incomparable'
    } elseif ($null -ne $goStats -and $null -ne $extStats) {
        $ratio = $goStats.Median / $extStats.Median
        if ($goStats.CV -gt $MaxCVPercent -or $extStats.CV -gt $MaxCVPercent) {
            $verdict = 'partial'
        } elseif ($goStats.Median -le $extStats.Median) {
            $verdict = 'pass'
        } else {
            $verdict = 'behind'
        }
    } elseif ($null -eq $goStats) {
        $extNote = if ($goName) { "tidak ada sampel Go untuk $goName" } else { 'tidak ada padanan Go yang dideklarasikan' }
    }
    if ($aliasNote -ne '') {
        $extNote = if ($extNote -ne '') { "$aliasNote; $extNote" } else { $aliasNote }
    }

    $rows.Add([pscustomobject]@{
        Workload = $result.workload
        GoName   = $goName
        Go       = $goStats
        Ext      = $extStats
        Ratio    = $ratio
        Verdict  = $verdict
        Note     = $extNote
    })
}

$lines = New-Object System.Collections.Generic.List[string]
$lines.Add("# Paired benchmark report")
$lines.Add('')
$lines.Add("- Artefak Go: ``$GoText``")
$lines.Add("- Artefak ${ExternalName}: ``$ExternalJson`` (schema ``$($external.schema)``)")
if ($EnvironmentJson -ne '') { $lines.Add("- Lingkungan: ``$EnvironmentJson``") }
if ($AliasJson -ne '') { $lines.Add("- Alias Go: ``$AliasJson``") }
$lines.Add("- Strata: **$strataStatus** - $strataReason")
$lines.Add('- Pairing hanya memakai `go_equivalent` yang dideklarasikan harness eksternal; tidak ada penebakan nama.')
$lines.Add('- CV dihitung ulang dari sampel mentah: deviasi standar populasi / mean. p50/p95 memakai nearest-rank.')
$lines.Add("- Status: ``pass`` = median Go <= median eksternal dan CV kedua sisi <= $MaxCVPercent%; ``behind`` = selisih terukur; ``partial`` = CV terlalu berisik; ``not_run`` = salah satu sisi tidak punya sampel; ``incomparable`` = strata berbeda.")
$lines.Add('')
$lines.Add("| Workload | Go median ns | Go p95 | Go CV% | $ExternalName median ns | $ExternalName p95 | $ExternalName CV% | Go/ext | Status |")
$lines.Add('|---|---:|---:|---:|---:|---:|---:|---:|---|')

foreach ($row in $rows) {
    $goMedian = if ($row.Go) { Format-Number $row.Go.Median } else { 'n/a' }
    $goP95 = if ($row.Go) { Format-Number $row.Go.P95 } else { 'n/a' }
    $goCV = if ($row.Go) { Format-Number $row.Go.CV '0.00' } else { 'n/a' }
    $extMedian = if ($row.Ext) { Format-Number $row.Ext.Median } else { 'n/a' }
    $extP95 = if ($row.Ext) { Format-Number $row.Ext.P95 } else { 'n/a' }
    $extCV = if ($row.Ext) { Format-Number $row.Ext.CV '0.00' } else { 'n/a' }
    $ratio = if ($null -ne $row.Ratio) { Format-Number $row.Ratio '0.00' } else { 'n/a' }
    $status = $row.Verdict
    if ($row.Note -ne '') { $status = "$status ($($row.Note))" }
    $lines.Add("| $($row.Workload) | $goMedian | $goP95 | $goCV | $extMedian | $extP95 | $extCV | $ratio | $status |")
}

$lines.Add('')
$lines.Add('Tidak ada skor agregat atau peringkat lintas workload. Baris `not_run` dan `incomparable` tidak boleh diisi dengan estimasi.')

$report = $lines -join [Environment]::NewLine
if ($Output -ne '') {
    Set-Content -LiteralPath $Output -Value $report -Encoding utf8
} else {
    $report
}

if ($Strict -and $strataStatus -eq 'mismatch') {
    exit 2
}
if ($Strict -and ($rows | Where-Object { $_.Verdict -eq 'partial' })) {
    # CV tinggi berarti inkonklusif, bukan regresi keras; samakan dengan
    # kebijakan compare-benchmarks.ps1 (exit 3).
    exit 3
}
exit 0
