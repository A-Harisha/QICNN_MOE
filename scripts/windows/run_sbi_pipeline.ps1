# Cross-dataset generalisation pipeline.
#
# Stage 1 (configs/sbi_baseline.yaml) is launched separately and must finish
# first: both MoE arms train on a FROZEN copy of its backbone, so they cannot
# start until it exists.
#
# Stages 2 and 3 differ in exactly one config field (model.variant), which is
# what keeps the quantum-vs-classical comparison controlled. Stage 3 is the
# parameter-matched control, not an afterthought -- without it a quantum result
# means nothing, which is the whole lesson of the current revision.
#
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\windows\run_sbi_pipeline.ps1

# All paths below are relative to the repository root.
Set-Location (Join-Path $PSScriptRoot "..\..")

$ErrorActionPreference = "Stop"
$python = ".venv\Scripts\python.exe"
$baseline = "checkpoints\sbi_baseline\sbi_baseline_best.pt"

if (-not (Test-Path $baseline)) {
    throw "Stage 1 checkpoint missing: $baseline. Run configs/sbi_baseline.yaml first."
}

Write-Host "=== Stage 2/3: quantum MoE on the self-blended trunk ==="
& $python src\train_sequence.py `
    --baseline-checkpoint $baseline `
    --quantum-config configs\sbi_quantum_moe.yaml
if ($LASTEXITCODE -ne 0) { throw "Quantum MoE training failed ($LASTEXITCODE)" }

Write-Host "=== Stage 3/3: parameter-matched classical MoE control ==="
& $python src\train_sequence.py `
    --baseline-checkpoint $baseline `
    --quantum-config configs\sbi_classical_moe.yaml
if ($LASTEXITCODE -ne 0) { throw "Classical MoE training failed ($LASTEXITCODE)" }

Write-Host "=== Provenance registry ==="
& $python src\identify_model.py --all --json | Out-File -Encoding utf8 results\checkpoint_registry.json

Write-Host ""
Write-Host "All three arms trained. Next: scripts\windows\run_sbi_eval.ps1"
