# Verify Go formatting without exceeding native process argument limits.
param(
    [string]$Root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
)

$ErrorActionPreference = 'Stop'

$goFiles = @(Get-ChildItem -LiteralPath $Root -Recurse -File -Filter '*.go' |
    Where-Object { $_.FullName -notmatch '([\\/])\.git([\\/])' } |
    ForEach-Object { $_.FullName } |
    Sort-Object)

$unformatted = [System.Collections.Generic.List[string]]::new()

function Invoke-GofmtBatch {
    param(
        [string[]]$Files,
        [System.Collections.Generic.List[string]]$Unformatted
    )

    if ($Files.Count -eq 0) {
        return
    }

    $output = @(& gofmt -l @Files)
    if ($LASTEXITCODE -ne 0) {
        throw "gofmt failed for the batch starting at '$($Files[0])'."
    }

    foreach ($path in $output) {
        if (-not [string]::IsNullOrWhiteSpace([string]$path)) {
            $Unformatted.Add([string]$path)
        }
    }
}

# Windows CreateProcess has a finite command-line length. Bound both the
# argument count and the estimated path length for every gofmt invocation.
$maxBatchFiles = 32
$maxBatchPathCharacters = 12000
$batch = [System.Collections.Generic.List[string]]::new()
$batchPathCharacters = 0

foreach ($file in $goFiles) {
    $pathCost = $file.Length + 3
    if ($batch.Count -gt 0 -and (
        $batch.Count -ge $maxBatchFiles -or
        ($batchPathCharacters + $pathCost) -gt $maxBatchPathCharacters
    )) {
        Invoke-GofmtBatch -Files $batch.ToArray() -Unformatted $unformatted
        $batch.Clear()
        $batchPathCharacters = 0
    }

    $batch.Add($file)
    $batchPathCharacters += $pathCost
}

Invoke-GofmtBatch -Files $batch.ToArray() -Unformatted $unformatted

if ($unformatted.Count -gt 0) {
    Write-Host 'Go files need gofmt:'
    foreach ($file in $unformatted) {
        Write-Host $file
        & gofmt -d $file
        if ($LASTEXITCODE -ne 0) {
            throw "gofmt -d failed for '$file'."
        }
    }
    throw "$($unformatted.Count) Go files are not formatted."
}

Write-Host "Formatting check passed for $($goFiles.Count) Go files (bounded batches)."
