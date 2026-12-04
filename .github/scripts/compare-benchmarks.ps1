# Membandingkan dua baseline benchmark summary.md dan melaporkan regresi signifikan.
param(
    [Parameter(Mandatory = $true)][string]$Baseline,
    [Parameter(Mandatory = $true)][string]$Current,
    [double]$ThresholdPercent = 10.0,
    [double]$MaxCVPercent = 0.0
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

if ($MaxCVPercent -gt 0) {
    foreach ($name in ($curr.Keys | Sort-Object)) {
        $cv = $curr[$name].CV
        if ($null -ne $cv -and $cv -gt $MaxCVPercent) {
            $highCV += [pscustomobject]@{ Benchmark = $name; CVPercent = [math]::Round($cv, 2); MaxCVPercent = $MaxCVPercent }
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
