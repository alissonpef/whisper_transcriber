<#
.SYNOPSIS
    [W] Instalação do whisper-transcriber no Windows 11 (usuário comum, sem UAC).

.DESCRIPTION
    1. confere o uv;
    2. uv sync --locked --inexact (dependências do pyproject.toml + uv.lock; não remove extras já instalados);
    3. opcional: -LlamaCuda instala a wheel CUDA 12.4 do llama-cpp-python (reescrita na GPU);
    4. opcional: -SkipModel pula o download do modelo Whisper;
    5. roda `wt doctor` (mostra backends, GPU, DLLs CUDA e atalho).

    O autostart (HKCU\...\Run) é opcional: `wt autostart enable` (e `disable`/`status`).

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\install.ps1
    powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -LlamaCuda
#>
[CmdletBinding()]
param(
    [switch]$LlamaCuda,
    [switch]$SkipModel
)

# 'Continue': no PowerShell 5.1 o stderr de um executável nativo vira erro quando a saída é
# redirecionada; o sucesso de cada passo é medido pelo $LASTEXITCODE.
$ErrorActionPreference = 'Continue'
$ProjectDir = Split-Path -Parent $PSScriptRoot

function Invoke-Step {
    param([string]$Title, [scriptblock]$Action)
    Write-Host "==> $Title" -ForegroundColor Cyan
    & $Action
    if ($LASTEXITCODE -ne 0) {
        throw "failed: $Title (exit code $LASTEXITCODE)"
    }
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host 'uv is required and was not found.' -ForegroundColor Yellow
    Write-Host 'Install with:  powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"'
    Write-Host 'Then open a new terminal and run this script again.'
    exit 1
}

Push-Location $ProjectDir
try {
    Invoke-Step 'uv sync' { uv sync --locked --inexact }

    if ($LlamaCuda) {
        Invoke-Step 'llama-cpp-python (CUDA 12.4)' {
            uv pip install 'llama-cpp-python>=0.3.34,<0.4' --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
        }
    }

    if (-not $SkipModel) {
        $code = @'
from faster_whisper.utils import download_model
from whisper_transcriber.config import load_config

model = load_config().stt.model
download_model(model)
print(f"Whisper model '{model}' ready")
'@
        Write-Host '==> Whisper model' -ForegroundColor Cyan
        # via stdin: o PowerShell 5.1 remove aspas duplas de argumentos de executáveis nativos
        $code | uv run python -
        if ($LASTEXITCODE -ne 0) {
            Write-Host 'Failed to download model now; the app will download it on first use.' -ForegroundColor Yellow
        }
    }

    Invoke-Step 'wt doctor' { uv run wt doctor }

    Write-Host ''
    Write-Host 'Ready. Start with:  uv run wt run   (default hotkey Ctrl+Shift+Space)' -ForegroundColor Green
    Write-Host 'NVIDIA GPU: if doctor reports cublas64_12.dll missing, install CUDA Toolkit 12.x'
    Write-Host 'or place the DLLs in a folder and list it in stt.cuda_dll_dirs (wt config path shows config.toml).'
}
finally {
    Pop-Location
}
