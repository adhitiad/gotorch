# Validator dokumentasi dan cakupan API GoTorch.
# Sengaja memakai PowerShell agar dapat dijalankan di Windows dan pada runner Ubuntu.
$ErrorActionPreference = 'Stop'

$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$problems = New-Object 'System.Collections.Generic.List[string]'

function Add-Problem {
    param([string]$Message)
    $problems.Add($Message)
}

function Get-RelativeRepositoryPath {
    param([string]$FullName)
    $relative = $FullName.Substring($root.Length).TrimStart([char[]]@('\', '/'))
    return $relative.Replace('\', '/')
}

function Test-ExcludedDirectory {
    param([string]$Path)
    return $Path -match '([\\/])\.git([\\/])' -or
           $Path -match '([\\/])\.codegraph([\\/])' -or
           $Path -match '([\\/])\.venv([\\/])' -or
           $Path -match '([\\/])node_modules([\\/])'
}

$textFiles = @(Get-ChildItem -LiteralPath $root -Recurse -File | Where-Object {
    $path = $_.FullName
    -not (Test-ExcludedDirectory -Path $path) -and
    $_.Extension -in @('.md', '.yml', '.yaml')
})

foreach ($file in $textFiles) {
    $relative = Get-RelativeRepositoryPath -FullName $file.FullName
    $lines = @(Get-Content -LiteralPath $file.FullName)
    for ($i = 0; $i -lt $lines.Count; $i++) {
        $line = $lines[$i]
        if ($line -match '^(<<<<<<< |=======|>>>>>>> )') {
            Add-Problem "${relative}:$($i + 1) berisi penanda konflik"
        }
        if ($line -match '[ \t]+$') {
            Add-Problem "${relative}:$($i + 1) memiliki spasi atau tab trailing"
        }
    }
}

$markdownFiles = @($textFiles | Where-Object { $_.Extension -eq '.md' })
foreach ($file in $markdownFiles) {
    $relative = Get-RelativeRepositoryPath -FullName $file.FullName
    $lines = @(Get-Content -LiteralPath $file.FullName)
    $baseDirectory = Split-Path -Parent $file.FullName
    $inFence = $false

    foreach ($line in $lines) {
        if ($line -match '^\s*(```|~~~)') {
            $inFence = -not $inFence
            continue
        }
        if ($inFence) {
            continue
        }

        $scanLine = $line -replace '`[^`]*', ''
        foreach ($match in [regex]::Matches($scanLine, '\]\(([^)]+)\)')) {
            $target = $match.Groups[1].Value.Trim()
            if ($target.StartsWith('<') -and $target.EndsWith('>')) {
                $target = $target.Substring(1, $target.Length - 2)
            }
            $target = ($target -split '\s+')[0]
            if ([string]::IsNullOrWhiteSpace($target) -or $target.StartsWith('#')) {
                continue
            }
            if ($target -match '^[a-zA-Z][a-zA-Z0-9+.-]*:') {
                continue
            }

            foreach ($separator in @('#', '?')) {
                $index = $target.IndexOf($separator)
                if ($index -ge 0) {
                    $target = $target.Substring(0, $index)
                }
            }
            if ([string]::IsNullOrWhiteSpace($target)) {
                continue
            }

            $decoded = [uri]::UnescapeDataString($target).Replace('\', '/')
            if ($decoded.StartsWith('/')) {
                $candidate = Join-Path $root $decoded.TrimStart('/')
            } else {
                $candidate = Join-Path $baseDirectory $decoded
            }
            if (-not (Test-Path -LiteralPath $candidate)) {
                Add-Problem "$relative memiliki tautan relatif rusak: $target"
            }
        }
    }
}

$srcRoot = Join-Path $root 'src'
$srcPackages = @(Get-ChildItem -LiteralPath $srcRoot -Directory | Where-Object {
    $goFiles = @(Get-ChildItem -LiteralPath $_.FullName -File -Filter '*.go' |
        Where-Object { $_.Name -notlike '*_test.go' })
    $goFiles.Count -gt 0
} | Sort-Object Name)

$cmdRoot = Join-Path $root 'cmd'
$cmdExecutables = @(Get-ChildItem -LiteralPath $cmdRoot -Directory | Where-Object {
    Test-Path -LiteralPath (Join-Path $_.FullName 'main.go')
} | Sort-Object Name)

$languages = @('id', 'en', 'jp', 'zh')
foreach ($language in $languages) {
    $usageDirectory = Join-Path $root "docs/public/usage/$language"
    foreach ($package in $srcPackages) {
        $page = Join-Path $usageDirectory "$($package.Name).md"
        if (-not (Test-Path -LiteralPath $page)) {
            Add-Problem "docs/public/usage/$language/$($package.Name).md tidak ada"
        }
    }
    foreach ($executable in $cmdExecutables) {
        $page = Join-Path $usageDirectory "cmd-$($executable.Name).md"
        if (-not (Test-Path -LiteralPath $page)) {
            Add-Problem "docs/public/usage/$language/cmd-$($executable.Name).md tidak ada"
        }
    }

    $indexPath = Join-Path $usageDirectory 'README.md'
    if (-not (Test-Path -LiteralPath $indexPath)) {
        Add-Problem "docs/public/usage/$language/README.md tidak ada"
        continue
    }
    $indexText = Get-Content -LiteralPath $indexPath -Raw
    if ($indexText -notmatch "\b$($srcPackages.Count)\b") {
        Add-Problem "docs/public/usage/$language/README.md belum menyebut jumlah $($srcPackages.Count) paket src"
    }
    foreach ($package in $srcPackages) {
        $pattern = '\]\(' + [regex]::Escape($package.Name) + '\.md\)'
        if ($indexText -notmatch $pattern) {
            Add-Problem "docs/public/usage/$language/README.md belum mencantumkan paket $($package.Name)"
        }
    }
    foreach ($executable in $cmdExecutables) {
        $pattern = '\]\(cmd-' + [regex]::Escape($executable.Name) + '\.md\)'
        if ($indexText -notmatch $pattern) {
            Add-Problem "docs/public/usage/$language/README.md belum mencantumkan executable $($executable.Name)"
        }
    }
}

foreach ($package in $srcPackages) {
    $goFiles = @(Get-ChildItem -LiteralPath $package.FullName -File -Filter '*.go' |
        Where-Object { $_.Name -notlike '*_test.go' })
    $pattern = '^// Package ' + [regex]::Escape($package.Name) + '\b'
    $hasPackageComment = $false
    foreach ($goFile in $goFiles) {
        $head = @(Get-Content -LiteralPath $goFile.FullName -TotalCount 20)
        if ($head -match $pattern) {
            $hasPackageComment = $true
            break
        }
    }
    if (-not $hasPackageComment) {
        Add-Problem "src/$($package.Name) tidak memiliki komentar // Package $($package.Name)"
    }
}

$internalRoot = Join-Path $root 'docs/internal'
$agentSetupPath = Join-Path $internalRoot 'process/AGENT_SETUP.md'
$agentSetupText = ''
if (Test-Path -LiteralPath $agentSetupPath) {
    $agentSetupText = Get-Content -LiteralPath $agentSetupPath -Raw
    if ($agentSetupText -match 'directory contains six skills') {
        Add-Problem 'docs/internal/process/AGENT_SETUP.md masih menyebut enam skill tanpa foster'
    }
}

$skillRoot = Join-Path $root '.agents/skills'
$skillNames = @()
foreach ($skillDirectory in Get-ChildItem -LiteralPath $skillRoot -Directory) {
    $skillFile = Join-Path $skillDirectory.FullName 'SKILL.md'
    if (-not (Test-Path -LiteralPath $skillFile)) {
        Add-Problem "$($skillDirectory.Name)/SKILL.md tidak ada"
        continue
    }
    $skillText = Get-Content -LiteralPath $skillFile -Raw
    if ($skillText -match '(?m)^name:\s*(\S+)\s*$') {
        $skillNames += $matches[1]
    } else {
        Add-Problem "$($skillDirectory.Name)/SKILL.md tidak memiliki field name"
    }
}
foreach ($skillName in $skillNames) {
    if ($agentSetupText -and $agentSetupText -notmatch [regex]::Escape($skillName)) {
        Add-Problem "docs/internal/process/AGENT_SETUP.md belum mencantumkan skill $skillName"
    }
}

function Test-PhaseStatus {
    param(
        [string]$Prefix,
        [string]$TaskText,
        [string]$StatusLine
    )
    $implemented = @([regex]::Matches($TaskText, '(?m)^- \[x\] `' + $Prefix + '-(\d{3})`') |
        ForEach-Object { $Prefix + '-' + $_.Groups[1].Value })
    $open = @([regex]::Matches($TaskText, '(?m)^- \[ \] `' + $Prefix + '-(\d{3})`') |
        ForEach-Object { $Prefix + '-' + $_.Groups[1].Value })
    $knownIds = @($implemented + $open)
    foreach ($id in $knownIds) {
        if ($StatusLine -notmatch [regex]::Escape($id)) {
            Add-Problem "docs/internal/planning/TASK.md baris Current status belum mencantumkan $id"
        }
    }
    $statusIds = @([regex]::Matches($StatusLine, $Prefix + '-\d{3}') |
        ForEach-Object { $_.Value } | Select-Object -Unique)
    foreach ($id in $statusIds) {
        if ($id -notin $knownIds) {
            Add-Problem "docs/internal/planning/TASK.md baris Current status menyebut $id yang tidak ada di checklist"
        }
    }
    $implementedVerb = if ($implemented.Count -eq 1) { 'is' } else { 'are' }
    if ($open.Count -eq 0) {
        $expectedStatus = ($implemented -join '/') + " $implementedVerb implemented and none remain open."
    } else {
        $openVerb = if ($open.Count -eq 1) { 'remains' } else { 'remain' }
        if ($implemented.Count -eq 0) {
            $expectedStatus = ($open -join '/') + " $openVerb open."
        } else {
            $expectedStatus = ($implemented -join '/') + " $implementedVerb implemented and " +
                              ($open -join '/') + ' ' + $openVerb + ' open.'
        }
    }
    if ($StatusLine -notlike "*$expectedStatus*") {
        Add-Problem "docs/internal/planning/TASK.md baris Current status tidak cocok dengan checklist: $expectedStatus"
    }
    return $knownIds
}

$taskPath = Join-Path $internalRoot 'planning/TASK.md'
$p12Ids = @()
$p13Ids = @()
$p14Ids = @()
$p15Ids = @()
$p16Ids = @()
$p17Ids = @()
if (Test-Path -LiteralPath $taskPath) {
    $taskText = Get-Content -LiteralPath $taskPath -Raw
    $statusLine = @($taskText -split "`r?`n" |
        Where-Object { $_ -match '^\s*- \*\*Current status:\*\*' } |
        Select-Object -First 1)
    if ($statusLine.Count -eq 0) {
        Add-Problem 'docs/internal/planning/TASK.md tidak memiliki baris Current status'
    } else {
        $p12Ids = @(Test-PhaseStatus 'P12' $taskText $statusLine[0])
        $p13Ids = @(Test-PhaseStatus 'P13' $taskText $statusLine[0])
        $p14Ids = @(Test-PhaseStatus 'P14' $taskText $statusLine[0])
        $p15Ids = @(Test-PhaseStatus 'P15' $taskText $statusLine[0])
        $p16Ids = @(Test-PhaseStatus 'P16' $taskText $statusLine[0])
        $p17Ids = @(Test-PhaseStatus 'P17' $taskText $statusLine[0])
    }

    $fileMapRelative = 'docs/internal/process/FILE_MAP.md'
    $fileMapPath = Join-Path $root $fileMapRelative
    if (Test-Path -LiteralPath $fileMapPath) {
        $fileMapText = Get-Content -LiteralPath $fileMapPath -Raw
        $phaseIds = @{
            'P12' = $p12Ids
            'P13' = $p13Ids
            'P14' = $p14Ids
            'P15' = $p15Ids
            'P16' = $p16Ids
            'P17' = $p17Ids
        }
        foreach ($prefix in @('P12', 'P13', 'P14', 'P15', 'P16', 'P17')) {
            $knownIds = $phaseIds[$prefix]
            foreach ($id in $knownIds) {
                if ($fileMapText -notmatch [regex]::Escape($id)) {
                    Add-Problem "$fileMapRelative belum mencantumkan $id"
                }
            }
            $mentionedIds = @([regex]::Matches($fileMapText, $prefix + '-\d{3}') |
                ForEach-Object { $_.Value } | Select-Object -Unique)
            foreach ($id in $mentionedIds) {
                if ($id -notin $knownIds) {
                    Add-Problem "$fileMapRelative menyebut $id yang tidak ada di checklist"
                }
            }
        }
    }
}

foreach ($directory in @('docs/public/api', 'docs/public/guides', 'docs/public/adr', 'docs/public/usage')) {
    if (-not (Test-Path -LiteralPath (Join-Path $root $directory))) {
        Add-Problem "$directory tidak ada"
    }
}
if (Test-Path -LiteralPath $internalRoot) {
    foreach ($directory in @('docs/internal/planning', 'docs/internal/process', 'docs/internal/audit')) {
        if (-not (Test-Path -LiteralPath (Join-Path $root $directory))) {
            Add-Problem "$directory tidak ada"
        }
    }
    if (-not (Test-Path -LiteralPath (Join-Path $root 'docs/internal/README.md'))) {
        Add-Problem 'docs/internal/README.md tidak ada'
    }
}
foreach ($requiredFile in @(
        'docs/public/README.md',
        'docs/public/guides/API_STABILITY.md',
        'docs/public/guides/SECURITY_REVIEW.md',
        'docs/public/guides/STRESS_TESTING.md',
        'docs/public/guides/PERFORMANCE_BASELINES.md',
        'docs/public/guides/RELEASE_ENGINEERING.md',
        'docs/public/guides/KNOWN_LIMITATIONS.md',
        'docs/public/guides/SUPPORT_POLICY.md',
        'docs/public/guides/MIGRATION.md',
        'docs/public/guides/DEPENDENCIES.md',
        'docs/public/guides/SUPPLY_CHAIN.md',
        'docs/public/guides/ARCHITECTURE_REVIEW.md',
        'docs/public/adr/0009-versioning-and-api-compatibility.md',
        'docs/public/adr/0010-dependency-license-and-supply-chain-policy.md')) {
    if (-not (Test-Path -LiteralPath (Join-Path $root $requiredFile))) {
        Add-Problem "$requiredFile tidak ada"
    }
}

$policyPath = Join-Path $root 'docs/public/guides/API_STABILITY.md'
if (Test-Path -LiteralPath $policyPath) {
    $policyText = Get-Content -LiteralPath $policyPath -Raw
    foreach ($phrase in @('Semantic Versioning', 'v1.0.0', '/vN', 'backward compatibility', 'Experimental', 'Deprecated', 'migration')) {
        if ($policyText -notmatch [regex]::Escape($phrase)) {
            Add-Problem "docs/public/guides/API_STABILITY.md tidak menjelaskan $phrase"
        }
    }
}

$publicFiles = @(Get-ChildItem -LiteralPath (Join-Path $root 'docs/public') -Recurse -File -Filter '*.md')
$publicFiles += Get-ChildItem -LiteralPath (Join-Path $root 'community') -Recurse -File -Filter '*.md'
$publicFiles += Get-Item -LiteralPath (Join-Path $root 'README.md')
$publicFiles += Get-Item -LiteralPath (Join-Path $root 'CONTRIBUTING.md')
$publicFiles += Get-Item -LiteralPath (Join-Path $root 'CHANGELOG.md')
foreach ($file in $publicFiles) {
    $relative = Get-RelativeRepositoryPath -FullName $file.FullName
    $lines = @(Get-Content -LiteralPath $file.FullName)
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i] -match '\bP(?!50\b|95\b|99\b)\d{1,2}(?:-\d{3})?\b|(?i:\bphases?\b|\bfases?\b)|フェーズ|阶段') {
            Add-Problem "${relative}:$($i + 1) memuat penanda perencanaan pada dokumen publik"
        }
    }
}

if ($problems.Count -gt 0) {
    [Console]::Error.WriteLine("Validasi dokumentasi gagal: $($problems.Count) masalah ditemukan.")
    foreach ($problem in $problems) {
        [Console]::Error.WriteLine(" - $problem")
    }
    exit 1
}

Write-Host 'Validasi dokumentasi dan cakupan API lulus.'
