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

    & go run .
    if ($LASTEXITCODE -ne 0) { throw 'go run smoke test gagal.' }

    Write-Host "Smoke test modul $ModulePath@$version lulus."
}
finally {
    Pop-Location -ErrorAction SilentlyContinue
    if (Test-Path -LiteralPath $tempDir) {
        Remove-Item -LiteralPath $tempDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
