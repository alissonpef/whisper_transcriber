<#
.SYNOPSIS
    [W] Desinstala o whisper_transcriber no Windows (autostart, processo e, se você quiser, dados).

.DESCRIPTION
    1. desliga o autostart (`wt autostart disable`: remove HKCU\...\Run\whisper-transcriber);
    2. encerra o app em execução (só processos cujo executável está na .venv deste projeto);
    3. pergunta, item a item, se remove: histórico, config.toml + glossário, vozes do Piper, logs
       e os modelos Whisper do cache do Hugging Face.
    Nada é removido sem confirmação, a não ser que você passe -Yes.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\uninstall.ps1
    powershell -ExecutionPolicy Bypass -File scripts\uninstall.ps1 -Yes   # remove tudo sem perguntar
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

# Caminhos antes de desligar qualquer coisa (o app precisa existir para respondê-los).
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
