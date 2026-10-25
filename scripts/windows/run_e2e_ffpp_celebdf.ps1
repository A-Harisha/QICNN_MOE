# Joint FF++ + Celeb-DF end-to-end runs: quantum arm, then the matched
# classical control. Both initialize from the same baseline trunk the frozen
# joint run started from, so the only deliberate difference is the unfreezing.
#
#   .\scripts\windows\run_e2e_ffpp_celebdf.ps1
#
# Follow progress with:
#   Get-Content logs\spatial_frequency_ffpp_celebdf_e2e\qicnn_4expert_ffpp_celebdf_e2e.log -Wait -Tail 20

# All paths below are relative to the repository root.
Set-Location (Join-Path $PSScriptRoot "..\..")

$python   = ".\.venv\Scripts\python.exe"
$baseline = "checkpoints\baseline_ffpp_celebdf\baseline_ffpp_celebdf_best.pt"

$runs = @(
    @{ Name = "spatial_frequency_ffpp_celebdf_e2e"; Config = "configs\spatial_frequency_ffpp_celebdf_e2e.yaml" },
    @{ Name = "classical_moe_ffpp_celebdf_e2e";     Config = "configs\classical_moe_ffpp_celebdf_e2e.yaml" }
)

foreach ($run in $runs) {
    $logDir = Join-Path "logs" $run.Name
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null

    Write-Output "=== $(Get-Date -Format o) starting $($run.Name) ==="
    & $python src\train_sequence.py `
        --baseline-checkpoint $baseline `
        --quantum-config $run.Config `
        *>&1 | Out-File -FilePath (Join-Path $logDir "launcher.log") -Encoding utf8

    if ($LASTEXITCODE -ne 0) {
        Write-Output "=== $(Get-Date -Format o) $($run.Name) FAILED (exit $LASTEXITCODE); stopping ==="
        exit $LASTEXITCODE
    }
    Write-Output "=== $(Get-Date -Format o) finished $($run.Name) ==="
}

Write-Output "=== $(Get-Date -Format o) both runs complete ==="
