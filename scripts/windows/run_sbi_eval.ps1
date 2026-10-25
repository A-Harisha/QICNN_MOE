# Evaluate the self-blended arms against the pre-SBI checkpoints on both
# cross-dataset protocols, then run the post-processing sweep over the results.
#
# IMPORTANT: the two protocols are run SEQUENTIALLY. Running them concurrently
# spawns 2 x num_workers dataloader processes and has already exhausted host RAM
# once, surfacing as a confusing albumentations LUT crash inside a worker rather
# than as an out-of-memory error.
#
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\windows\run_sbi_eval.ps1 [-Tta hflip]

param(
    [ValidateSet("none", "hflip")] [string]$Tta = "hflip",
    [string]$DenseRoot = "data\celebdf_v3_dense_test"
)

# All paths below are relative to the repository root.
Set-Location (Join-Path $PSScriptRoot "..\..")

$ErrorActionPreference = "Stop"
$python = ".venv\Scripts\python.exe"
$suffix = if ($Tta -eq "none") { "" } else { "_tta" }

$models = @(
    "--model", "baseline",          "configs\baseline.yaml",         "checkpoints\baseline\baseline_best.pt",
    "--model", "quantum_moe",       "configs\spatial_frequency_tuned.yaml", "checkpoints\spatial_frequency_4expert_tuned\qicnn_4expert_tuned_best.pt",
    "--model", "classical_moe",     "configs\classical_moe_tuned.yaml",     "checkpoints\classical_moe_4expert_tuned\classical_moe_4expert_tuned_best.pt",
    "--model", "sbi_baseline",      "configs\sbi_baseline.yaml",     "checkpoints\sbi_baseline\sbi_baseline_best.pt"
)
if (Test-Path "checkpoints\sbi_quantum_moe\sbi_qicnn_4expert_best.pt") {
    $models += @("--model", "sbi_quantum_moe", "configs\sbi_quantum_moe.yaml",
                 "checkpoints\sbi_quantum_moe\sbi_qicnn_4expert_best.pt")
}
if (Test-Path "checkpoints\sbi_classical_moe\sbi_classical_moe_4expert_best.pt") {
    $models += @("--model", "sbi_classical_moe", "configs\sbi_classical_moe.yaml",
                 "checkpoints\sbi_classical_moe\sbi_classical_moe_4expert_best.pt")
}

Write-Host "=== Protocol A: FF++ unseen (DeepFakeDetection + FaceShifter) ==="
& $python src\evaluate_generalization.py @models `
    --dataset-root data\ffpp_unseen_aligned `
    --tta $Tta `
    --output "results\sbi_protocolA$suffix"
if ($LASTEXITCODE -ne 0) { throw "Protocol A failed ($LASTEXITCODE)" }

# Prefer the dense re-extraction: the original Celeb-DF preprocessing kept only
# 4 frames per video against FF++-unseen's 20, so its video scores carried far
# more sampling noise and the two protocols were not comparable.
$celebRoot = if (Test-Path (Join-Path $DenseRoot "manifest.csv")) { $DenseRoot }
             else { Write-Warning "Dense Celeb-DF extraction not found; falling back to the 4-frame set"
                    "data\celebdf_v3_aligned" }

Write-Host "=== Protocol B: Celeb-DF-v2 (root: $celebRoot) ==="
& $python src\evaluate_generalization.py @models `
    --dataset-root $celebRoot `
    --methods "Celeb-real" "FaceSwap/Celeb-DF-v2" "YouTube-real" `
    --tta $Tta `
    --output "results\sbi_protocolB$suffix"
if ($LASTEXITCODE -ne 0) { throw "Protocol B failed ($LASTEXITCODE)" }

Write-Host "=== Post-processing sweep (aggregation / ensemble / calibration) ==="
& $python src\postprocess_scores.py `
    --predictions "protocolA_ffpp_unseen" "results\sbi_protocolA$suffix\predictions.csv" `
    --predictions "protocolB_celebdfv2"  "results\sbi_protocolB$suffix\predictions.csv" `
    --output "results\sbi_postprocess$suffix"

Write-Host ""
Write-Host "Done. Reports under results\sbi_protocolA$suffix, results\sbi_protocolB$suffix, results\sbi_postprocess$suffix"
