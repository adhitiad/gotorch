# Membandingkan dua baseline benchmark dan melaporkan regresi signifikan.
# Dua mode input:
#   summary.md (legacy): -Baseline <summary.md> -Current <summary.md>
#     -> ns/op saja, exit 2 bila regresi/CV breach (perilaku lama).
#   results.json (schema gotorch-benchmark/1): -BaselineJson <results.json> -CurrentJson <results.json>
#     -> ns/op + B/op + allocs/op, band varians CV, dan laporan JSON opsional.
#     Exit: 0 = pass, 3 = noisy/inconclusive (jangan gagalkan job), 2 = hard regression.
#     Hard regression mensyaratkan pengukuran terpercaya: CV kedua sisi
#     di bawah MaxCVPercent. Regresi pada pengukuran berisik adalah warning,
#     bukan kegagalan, agar gate tidak gagal tak terduga di host berisik.
param(
    [string]$Baseline = '',
    [string]$Current = '',
    [string]$BaselineJson = '',
    [string]$CurrentJson = '',
    [string]$ReportJson = '',
    [double]$ThresholdPercent = 10.0,
    [double]$AllocThresholdPercent = 10.0,
    [double]$MaxCVPercent = 20.0,
    [double]$NoisyCVPercent = 35.0
)

$ErrorActionPreference = 'Stop'

function Parse-Summary {
    param([string]$Path)
    $rows = @{}
    foreach ($line in Get-Content -LiteralPath $Path) {
        if ($line -notmatch '^\| (?<name>Benchmark\S+) \| (?<ns>[^|]+) \| (?<rest>.*) \|$') { continue }
        $name = $Matches['name'].Trim()
        $ns = 0.0
        if (-not [double]::TryParse($Matches['ns'].Trim(), [System.Globalization.NumberStyles]::Float, [System.Globalization.CultureInfo]::InvariantCulture, [ref]$ns)) { continue }
        $cv = $null
        $rest = $Matches['rest'].Split('|') | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne '' }
        # New format: ns CV% | B/op | allocs/op | Samples
        if ($rest.Count -ge 4) {
            $cvVal = 0.0
            if ([double]::TryParse($rest[0], [System.Globalization.NumberStyles]::Float, [System.Globalization.CultureInfo]::InvariantCulture, [ref]$cvVal)) {
                $cv = $cvVal
            }
        }
        $rows[$name] = [pscustomobject]@{ Ns = $ns; CV = $cv }
    }
    if ($rows.Count -eq 0) { throw "no benchmark rows parsed from $Path" }
    return $rows
}

function Get-ResultIndex {
    param([string]$Path)
    $doc = Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json
    if ($doc.schema -ne 'gotorch-benchmark/1') {
        throw "$Path is not a gotorch-benchmark/1 results document (schema=$($doc.schema))"
    }
    $index = @{}
    foreach ($entry in $doc.results) {
        $index[[string]$entry.benchmark] = $entry
    }
    if ($index.Count -eq 0) { throw "no benchmark results in $Path" }
    return @{ Index = $index; Doc = $doc }
}

function Test-JsonMode {
    $hasSummary = ($Baseline -ne '' -or $Current -ne '')
    $hasJson = ($BaselineJson -ne '' -or $CurrentJson -ne '')
    if ($hasSummary -and $hasJson) {
        throw "specify either summary mode (-Baseline/-Current) or JSON mode (-BaselineJson/-CurrentJson), not both"
    }
    if ($hasJson) {
        if ($BaselineJson -eq '' -or $CurrentJson -eq '') {
            throw "JSON mode requires both -BaselineJson and -CurrentJson"
        }
        return $true
    }
    if ($Baseline -eq '' -or $Current -eq '') {
        throw "summary mode requires both -Baseline and -Current (or use -BaselineJson/-CurrentJson)"
    }
    return $false
}

function Invoke-JsonCompare {
    $base = Get-ResultIndex -Path $BaselineJson
    $curr = Get-ResultIndex -Path $CurrentJson
    $entries = @()
    $hardCount = 0
    $warnCount = 0

    foreach ($name in ($base.Index.Keys | Sort-Object)) {
        $b = $base.Index[$name]
        if (-not $curr.Index.ContainsKey($name)) {
            $entries += [pscustomobject][ordered]@{
                benchmark = $name; kind = 'dropped-benchmark'; verdict = 'note'
                baseline_ns_per_op = [double]$b.median.ns_per_op; current_ns_per_op = $null
                percent_change = $null; baseline_cv_percent = [double]$b.cv_percent.ns_per_op
                current_cv_percent = $null; baseline_allocs_per_op = $b.median.allocs_per_op
                current_allocs_per_op = $null; percent_change_allocs = $null
                baseline_bytes_per_op = $b.median.bytes_per_op; current_bytes_per_op = $null
                percent_change_bytes = $null
            }
            continue
        }
        $c = $curr.Index[$name]
        $bNs = [double]$b.median.ns_per_op
        $cNs = [double]$c.median.ns_per_op
        $bCv = [double]$b.cv_percent.ns_per_op
        $cCv = [double]$c.cv_percent.ns_per_op
        $pct = if ($bNs -gt 0) { (($cNs - $bNs) / $bNs) * 100.0 } else { 0.0 }
        $trusted = ($bCv -le $MaxCVPercent) -and ($cCv -le $MaxCVPercent)
        $noisy = ($bCv -gt $NoisyCVPercent) -or ($cCv -gt $NoisyCVPercent)

        $kind = 'unchanged'
        $verdict = 'pass'
        if ($pct -ge $ThresholdPercent -and $noisy) {
            $kind = 'noisy-regression'; $verdict = 'warn'; $warnCount++
        } elseif ($pct -ge $ThresholdPercent -and $trusted) {
            $kind = 'regression'; $verdict = 'fail'; $hardCount++
        } elseif ($pct -ge $ThresholdPercent) {
            $kind = 'warning-regression'; $verdict = 'warn'; $warnCount++
        } elseif ($pct -le -$ThresholdPercent) {
            $kind = 'improvement'; $verdict = 'note'
        }

        $allocPct = $null
        $bytesPct = $null
        if ($null -ne $b.median.allocs_per_op -and $null -ne $c.median.allocs_per_op -and [double]$b.median.allocs_per_op -gt 0) {
            $allocPct = (([double]$c.median.allocs_per_op - [double]$b.median.allocs_per_op) / [double]$b.median.allocs_per_op) * 100.0
        }
        if ($null -ne $b.median.bytes_per_op -and $null -ne $c.median.bytes_per_op -and [double]$b.median.bytes_per_op -gt 0) {
            $bytesPct = (([double]$c.median.bytes_per_op - [double]$b.median.bytes_per_op) / [double]$b.median.bytes_per_op) * 100.0
        }
        # Allocation counts are code-driven and far more stable than wall
        # time, so allocation regressions gate hard regardless of CV.
        $allocKind = $null
        if ($null -ne $allocPct -and $allocPct -gt $AllocThresholdPercent -and [double]$c.median.allocs_per_op -gt [double]$b.median.allocs_per_op) {
            $allocKind = 'alloc-regression'
        } elseif ($null -ne $bytesPct -and $bytesPct -gt $AllocThresholdPercent) {
            $allocKind = 'alloc-bytes-regression'
        }
        if ($null -ne $allocKind) {
            if ($verdict -ne 'fail') { $hardCount++ }
            $kind = $allocKind
            $verdict = 'fail'
        }

        $entries += [pscustomobject][ordered]@{
            benchmark = $name; kind = $kind; verdict = $verdict
            baseline_ns_per_op = $bNs; current_ns_per_op = $cNs
            percent_change = [math]::Round($pct, 2)
            baseline_cv_percent = $bCv; current_cv_percent = $cCv
            baseline_allocs_per_op = $b.median.allocs_per_op
            current_allocs_per_op = $c.median.allocs_per_op
            percent_change_allocs = if ($null -ne $allocPct) { [math]::Round($allocPct, 2) } else { $null }
            baseline_bytes_per_op = $b.median.bytes_per_op
            current_bytes_per_op = $c.median.bytes_per_op
            percent_change_bytes = if ($null -ne $bytesPct) { [math]::Round($bytesPct, 2) } else { $null }
        }
    }
    foreach ($name in ($curr.Index.Keys | Sort-Object)) {
        if ($base.Index.ContainsKey($name)) { continue }
        $c = $curr.Index[$name]
        $entries += [pscustomobject][ordered]@{
            benchmark = $name; kind = 'new-benchmark'; verdict = 'note'
            baseline_ns_per_op = $null; current_ns_per_op = [double]$c.median.ns_per_op
            percent_change = $null; baseline_cv_percent = $null
            current_cv_percent = [double]$c.cv_percent.ns_per_op
            baseline_allocs_per_op = $null; current_allocs_per_op = $c.median.allocs_per_op
            percent_change_allocs = $null
            baseline_bytes_per_op = $null; current_bytes_per_op = $c.median.bytes_per_op
            percent_change_bytes = $null
        }
    }

    $verdict = if ($hardCount -gt 0) { 'fail' } elseif ($warnCount -gt 0) { 'noisy' } else { 'pass' }
    foreach ($group in @('regression', 'alloc-regression', 'alloc-bytes-regression', 'warning-regression', 'noisy-regression', 'improvement', 'new-benchmark', 'dropped-benchmark')) {
        $rows = @($entries | Where-Object { $_.kind -eq $group })
        if ($rows.Count -gt 0) {
            Write-Host "${group}:"
            $rows | Format-Table -AutoSize | Out-String | Write-Host
        }
    }
    if ($verdict -eq 'pass') {
        Write-Host "No hard regressions >= ${ThresholdPercent}% and no allocation regressions > ${AllocThresholdPercent}%."
    }

    if ($ReportJson -ne '') {
        $report = [pscustomobject][ordered]@{
            schema = 'gotorch-benchmark-compare/1'
            generated_utc = [DateTime]::UtcNow.ToString('o')
            baseline = [pscustomobject][ordered]@{
                source = $BaselineJson; git_head = $base.Doc.git_head
                collected_utc = $base.Doc.collected_utc
            }
            current = [pscustomobject][ordered]@{
                source = $CurrentJson; git_head = $curr.Doc.git_head
                collected_utc = $curr.Doc.collected_utc
            }
            thresholds = [pscustomobject][ordered]@{
                threshold_percent = $ThresholdPercent
                alloc_threshold_percent = $AllocThresholdPercent
                max_cv_percent_trusted = $MaxCVPercent
                noisy_cv_percent = $NoisyCVPercent
            }
            verdict = $verdict
            hard_regressions = $hardCount
            warnings = $warnCount
            entries = [object[]]$entries
        }
        Set-Content -LiteralPath $ReportJson -Value ($report | ConvertTo-Json -Depth 6) -Encoding utf8
    }

    if ($verdict -eq 'fail') { exit 2 }
    if ($verdict -eq 'noisy') { exit 3 }
    exit 0
}

if (Test-JsonMode) {
    Invoke-JsonCompare
}

# Summary mode preserves the legacy default (no CV gate unless the caller
# passes -MaxCVPercent explicitly); only JSON mode defaults to the band.
$summaryMaxCV = if ($PSBoundParameters.ContainsKey('MaxCVPercent')) { $MaxCVPercent } else { 0.0 }

$base = Parse-Summary -Path $Baseline
$curr = Parse-Summary -Path $Current
$regressions = @()
$improvements = @()
$highCV = @()
foreach ($name in ($base.Keys | Sort-Object)) {
    if (-not $curr.ContainsKey($name)) { continue }
    $b = $base[$name].Ns
    $c = $curr[$name].Ns
    if ($b -le 0) { continue }
    $pct = (($c - $b) / $b) * 100.0
    $row = [pscustomobject]@{ Benchmark = $name; BaselineNs = $b; CurrentNs = $c; Percent = [math]::Round($pct, 2); CurrentCV = $curr[$name].CV }
    if ($pct -ge $ThresholdPercent) { $regressions += $row }
    elseif ($pct -le -$ThresholdPercent) { $improvements += $row }
}

if ($summaryMaxCV -gt 0) {
    foreach ($name in ($curr.Keys | Sort-Object)) {
        $cv = $curr[$name].CV
        if ($null -ne $cv -and $cv -gt $summaryMaxCV) {
            $highCV += [pscustomobject]@{ Benchmark = $name; CVPercent = [math]::Round($cv, 2); MaxCVPercent = $summaryMaxCV }
        }
    }
}

if ($regressions.Count -gt 0) {
    Write-Host "Regressions (>= ${ThresholdPercent}%):"
    $regressions | Format-Table -AutoSize | Out-String | Write-Host
}
if ($improvements.Count -gt 0) {
    Write-Host "Improvements (<= -${ThresholdPercent}%):"
    $improvements | Format-Table -AutoSize | Out-String | Write-Host
}
if ($highCV.Count -gt 0) {
    Write-Host "High variance (CV% > ${MaxCVPercent}%):"
    $highCV | Format-Table -AutoSize | Out-String | Write-Host
}
if ($regressions.Count -eq 0 -and $improvements.Count -eq 0 -and $highCV.Count -eq 0) {
    Write-Host "No significant regressions >= ${ThresholdPercent}% and no CV% breaches."
}
if ($regressions.Count -gt 0 -or $highCV.Count -gt 0) { exit 2 }
exit 0
