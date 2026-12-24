# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [ValidatePattern('^(?:[0-9]+\+)?[A-Za-z0-9][A-Za-z0-9-]*@users\.noreply\.github\.com$')]
    [string]$NoreplyAddress,
    [switch]$Commit,
    [DateTimeOffset]$CommitTime = [DateTimeOffset]::UtcNow
)

$ErrorActionPreference = 'Stop'

function Invoke-Git {
    & git @args
    if ($LASTEXITCODE -ne 0) { throw "Git failed (exit $LASTEXITCODE)." }
}

$releaseRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Push-Location -LiteralPath $releaseRoot
try {
    $overrides = Get-ChildItem Env: | Where-Object {
        $_.Name -match '^(GIT_(AUTHOR|COMMITTER)_(NAME|EMAIL|DATE)|EMAIL|GIT_(DIR|WORK_TREE|COMMON_DIR|INDEX_FILE|CONFIG|CONFIG_COUNT|CONFIG_PARAMETERS|TEMPLATE_DIR))$'
    }
    if ($overrides) { throw 'Clear Git identity and repository environment overrides first.' }

    $empty = New-Item -ItemType Directory -Path (Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString()))
    try {
        if (-not (Test-Path -LiteralPath '.git')) {
            Invoke-Git init --initial-branch=main "--template=$($empty.FullName)"
        }
        if ((Resolve-Path -LiteralPath (Invoke-Git rev-parse --show-toplevel)).Path -ne $releaseRoot) {
            throw 'Git is not attached to this release directory.'
        }
        if (Invoke-Git remote) { throw 'Start with a repository without remotes.' }
        if (Invoke-Git for-each-ref --format='%(refname)') { throw 'The repository already has Git history.' }
        Invoke-Git config --local user.name 'Ted Black'
        Invoke-Git config --local user.email $NoreplyAddress
        Invoke-Git config --local user.useConfigOnly true
        Invoke-Git config --local commit.gpgSign false
        if (-not $Commit) { return }

        $files = @(Get-Content -LiteralPath (Join-Path $PSScriptRoot 'release-files.txt') -Encoding utf8)
        $offsetDate = $CommitTime.ToOffset([TimeSpan]::FromHours(-8)).ToString('yyyy-MM-ddTHH:mm:sszzz').Replace('-08:00', '-0800')
        $env:GIT_AUTHOR_DATE = $offsetDate
        $env:GIT_COMMITTER_DATE = $offsetDate
        try {
            $identity = [regex]::Escape("Ted Black <$NoreplyAddress>")
            foreach ($role in @('GIT_AUTHOR_IDENT', 'GIT_COMMITTER_IDENT')) {
                if ((Invoke-Git var $role) -notmatch "^$identity \d+ -0800$") {
                    throw "Unexpected effective identity or timezone for $role."
                }
            }
            foreach ($file in $files) {
                if ($file -notmatch '^[a-zA-Z0-9._/-]+$' -or $file.StartsWith('/') -or
                    $file.Split('/') -contains '..' -or -not (Test-Path -LiteralPath $file -PathType Leaf) -or
                    (Get-Item -Force -LiteralPath $file).Attributes.HasFlag([IO.FileAttributes]::ReparsePoint)) {
                    throw "Invalid release path: $file"
                }
                foreach ($parent in @((Get-Item -LiteralPath $file).Directory)) {
                    while ($parent -and $parent.FullName -ne $releaseRoot) {
                        if ($parent.Attributes.HasFlag([IO.FileAttributes]::ReparsePoint)) {
                            throw "Release path crosses a reparse point: $file"
                        }
                        $parent = $parent.Parent
                    }
                }
            }
            if (Invoke-Git ls-files) { throw 'Start with an empty index.' }
            $gitOptions = @('-c', "core.hooksPath=$($empty.FullName)", '-c', 'core.autocrlf=false')
            Invoke-Git @gitOptions --literal-pathspecs add -- @files
            $staged = @(Invoke-Git -c core.quotePath=false ls-files)
            if (Compare-Object ($files | Sort-Object) ($staged | Sort-Object)) {
                throw 'The index differs from the release allowlist.'
            }
            Invoke-Git @gitOptions commit --no-gpg-sign --no-verify -m 'Release EEG-Harness 0.1.0'
        } finally {
            Remove-Item Env:GIT_AUTHOR_DATE,Env:GIT_COMMITTER_DATE -ErrorAction SilentlyContinue
        }
        Invoke-Git log -1 --format=fuller
    } finally {
        Remove-Item -LiteralPath $empty.FullName
    }
} finally {
    Pop-Location
}
