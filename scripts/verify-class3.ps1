param([switch]$Serve, [switch]$Reproduce)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

function Check([string]$step) {
    if ($LASTEXITCODE -ne 0) { throw "$step failed: exit $LASTEXITCODE" }
}

$python = Join-Path (Get-Location).Path ".venv-rl\Scripts\python.exe"
if (-not (Test-Path $python)) {
    python -m venv .venv-rl
    Check "Create environment"
    & $python -m pip install -r requirements-rl.txt
    Check "Install dependencies"
    & $python -m pip install -e . --no-deps
    Check "Install package"
}
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:MPLBACKEND = "Agg"
& $python -m pytest -m "not slow"
Check "Tests"
& $python -m docqa check-questions
Check "Dataset validation"

if ($Reproduce) {
    $out = Join-Path (Get-Location).Path ("reports/reproductions/" + (Get-Date -Format "yyyyMMdd-HHmmss-fff"))
    New-Item -ItemType Directory -Path $out | Out-Null
    $original = Join-Path $out "rl"
    $table = Join-Path $original "reward-table.json"
    & $python -m pip freeze | Set-Content -Encoding UTF8 (Join-Path $out "environment.txt")
    Check "Environment snapshot"
    & $python -m docqa.rl_evaluate --out $original
    Check "Original evaluation"
    & $python -m docqa.rl_mitigation --table $table --out (Join-Path $out "rl-mitigation")
    Check "Mitigation"
    & $python -m docqa.rl_context_experiment --table $table --out (Join-Path $out "rl-context")
    Check "Context experiment"
    & $python -m docqa.rl_quality_experiment --out (Join-Path $out "rl-quality")
    Check "Quality experiment"
    Write-Host "New evidence: $out"
}
Write-Host "Recorded submission reports are unchanged."
if ($Serve) {
    $required = @(
        "reports/rl/summary.json",
        "reports/rl/checkpoints.json",
        "reports/rl-context/summary.json",
        "reports/rl-context/checkpoints.json",
        "reports/rl-quality/summary.json"
    )
    foreach ($path in $required) {
        if (-not (Test-Path $path -PathType Leaf)) { throw "Missing recorded demo artifact: $path. Retrieve the complete submission branch." }
    }
    $env:DOCQA_CONFIG = "configs/rl-offline.json"
    & $python -m uvicorn server.app:app --host 127.0.0.1 --port 8000
    Check "Server"
}
