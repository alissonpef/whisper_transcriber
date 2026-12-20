<#
.SYNOPSIS
    [W] Uninstalls whisper_transcriber on Windows (autostart, process, and optionally user data).

.DESCRIPTION
    1. disables autostart (`wt autostart disable`: removes HKCU\...\Run\whisper-transcriber);
    2. stops the running app (only processes whose executable is inside this project's .venv);
    3. prompts item by item to remove history, config.toml + glossary, Piper voices, logs,
       and Whisper models from the Hugging Face cache.
    Nothing is removed without confirmation unless -Yes is passed.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\uninstall.ps1
    powershell -ExecutionPolicy Bypass -File scripts\uninstall.ps1 -Yes   # remove everything without prompting
#>
[CmdletBinding()]
param(
    [switch]$Yes
)

$ErrorActionPreference = 'Continue'
$ProjectDir = Split-Path -Parent $PSScriptRoot
$VenvScripts = Join-Path $ProjectDir '.venv\Scripts'

function Confirm-Removal {
    param([string]$Question)
    if ($Yes) { return $true }
    $answer = Read-Host "$Question [y/N]"
    return $answer -match '^(s|sim|y|yes)$'
}

function Remove-Folder {
    param([string]$Path, [string]$Label)
    if (-not $Path -or -not (Test-Path -LiteralPath $Path)) { return }
    if (Confirm-Removal "Remove $Label ($Path)?") {
        Remove-Item -LiteralPath $Path -Recurse -Force -ErrorAction SilentlyContinue
        Write-Host "removed: $Label" -ForegroundColor Green
    }
}

function Remove-File {
    param([string]$Path, [string]$Label)
    if (-not $Path -or -not (Test-Path -LiteralPath $Path)) { return }
    if (Confirm-Removal "Remove $Label ($Path)?") {
        Remove-Item -LiteralPath $Path -Force -ErrorAction SilentlyContinue
        Write-Host "removed: $Label" -ForegroundColor Green
    }
}

# Resolve paths before stopping anything (the app must still exist to report them).
$paths = $null
if (Get-Command uv -ErrorAction SilentlyContinue) {
    Push-Location $ProjectDir
    try {
        $json = uv run wt config path --json
        if ($LASTEXITCODE -eq 0 -and $json) { $paths = $json | ConvertFrom-Json }
    }
    finally { Pop-Location }
}

Write-Host '==> autostart' -ForegroundColor Cyan
if (Get-Command uv -ErrorAction SilentlyContinue) {
    Push-Location $ProjectDir
    try { uv run wt autostart disable } finally { Pop-Location }
}
else {
    Remove-ItemProperty -Path 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run' `
        -Name 'whisper-transcriber' -ErrorAction SilentlyContinue
}

Write-Host '==> stopping app' -ForegroundColor Cyan
$ours = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
    Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($VenvScripts, [StringComparison]::OrdinalIgnoreCase) }
foreach ($proc in $ours) {
    Stop-Process -Id $proc.ProcessId -Force -ErrorAction SilentlyContinue
    Write-Host "stopped: $($proc.Name) ($($proc.ProcessId))"
}

if ($paths) {
    Write-Host '==> user data (each item is optional)' -ForegroundColor Cyan
    Remove-File $paths.history 'dictation and question history'
    Remove-File $paths.config 'config.toml'
    Remove-File $paths.glossary 'glossary (hotwords.txt)'
    Remove-Folder $paths.voices 'Piper voices'
    Remove-Folder $paths.log 'logs'
}
else {
    Write-Host 'uv not found: user data kept (see `wt config path` in a terminal with uv).' -ForegroundColor Yellow
}

$hf = Join-Path $env:USERPROFILE '.cache\huggingface\hub'
if (Test-Path -LiteralPath $hf) {
    Get-ChildItem -LiteralPath $hf -Directory -Filter 'models--Systran--faster-whisper-*' |
        ForEach-Object { Remove-Folder $_.FullName "Whisper model $($_.Name)" }
}

Write-Host ''
Write-Host 'Done. The project folder (code and .venv) was not deleted: remove it manually if desired.' -ForegroundColor Green
