# Smoke test instalasi modul GoTorch dari tag rilis.
param(
    [Parameter(Mandatory = $true)][string]$Version,
    [string]$ModulePath = 'github.com/adhitiad/gotorch'
)

$ErrorActionPreference = 'Stop'

$version = $Version
if ($version -notmatch '^v\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?$') {
    throw "Version '$Version' bukan tag SemVer yang valid."
}

$tempDir = Join-Path ([System.IO.Path]::GetTempPath()) ('gotorch-smoke-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tempDir -Force | Out-Null

try {
    Push-Location $tempDir
    & go mod init example.com/gotorch-smoke
    if ($LASTEXITCODE -ne 0) { throw 'go mod init gagal.' }

    $env:GOPROXY = 'https://proxy.golang.org'
    $env:GOSUMDB = 'sum.golang.org'
    & go get "$ModulePath@$version"
    if ($LASTEXITCODE -ne 0) { throw "go get $ModulePath@$version gagal." }

    $main = @'
package main

import (
    "fmt"
    gotorch "github.com/adhitiad/gotorch"
)

func main() {
    fmt.Println(gotorch.Version)
}
'@
    [System.IO.File]::WriteAllText((Join-Path $tempDir 'main.go'), $main, (New-Object System.Text.UTF8Encoding($false)))

    $runOutput = & go run .
    if ($LASTEXITCODE -ne 0) { throw 'go run smoke test gagal.' }

    # Program smoke mencetak gotorch.Version; pastikan versi terpasang dari
    # proxy adalah persis tag yang diminta (tanpa awalan 'v'), bukan versi
    # lain yang terpilih diam-diam (audit TASK_26: smoke lama hanya
    # menjalankan program tanpa memeriksa outputnya).
    $expectedVersion = $version.Substring(1)
    $printedVersion = (($runOutput | Select-Object -Last 1) -as [string]).Trim()
    if ($printedVersion -ne $expectedVersion) {
        throw "Smoke test gagal: program mencetak '$printedVersion', diharapkan '$expectedVersion' dari $ModulePath@$version."
    }

    Write-Host "Smoke test modul $ModulePath@$version lulus."
}
finally {
    Pop-Location -ErrorAction SilentlyContinue
    if (Test-Path -LiteralPath $tempDir) {
        Remove-Item -LiteralPath $tempDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
