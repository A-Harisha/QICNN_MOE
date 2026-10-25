# Paired multi-seed replication for manuscript Sec. VI: seeds 43, 44, 45 against
# the reported seed-42 pair, quantum and classical arms, both from the same
# baseline trunk.
#
#   .\scripts\windows\run_seed_replication.ps1
#
# Runs seed-by-seed rather than arm-by-arm, so an interruption always leaves a
# COMPLETE quantum/classical pair behind rather than an unmatched arm. A run
# whose *_best.pt already exists is skipped, so the script is resumable: rerun
# the same command after an interruption and it continues where it stopped.
#
# Stopping rule is epochs 12 / patience 6, fixed in the six seed configs and
# justified in their headers. Do not edit it in one arm only.
#
# Budget at the throughput logged for the seed-42 e2e runs (quantum 6,430 s and
# classical 3,240 s per epoch): up to 21.4 h + 10.8 h = 32.2 h per paired seed,
# so up to ~97 h for all three if no run stops before the cap.
#
# Follow progress with:
#   Get-Content logs\spatial_frequency_ffpp_celebdf_e2e_seed43\*.log -Wait -Tail 20

# All paths below are relative to the repository root.
Set-Location (Join-Path $PSScriptRoot "..\..")

# NOTE: deliberately NOT $ErrorActionPreference="Stop". In PowerShell 5.1 a native
# executable writing to stderr raises NativeCommandError, so "Stop" aborts the
# script on the first Python warning and discards the launcher log. Failures are
# detected by $LASTEXITCODE below, which is the reliable signal for a native exe.
$ErrorActionPreference = "Continue"

$python   = ".\.venv\Scripts\python.exe"
$baseline = "checkpoints\baseline_ffpp_celebdf\baseline_ffpp_celebdf_best.pt"

if (-not (Test-Path $python))   { Write-Error "Interpreter not found: $python"; exit 1 }
if (-not (Test-Path $baseline)) { Write-Error "Baseline trunk not found: $baseline"; exit 1 }

$runs = @()
foreach ($seed in 43, 44, 45) {
    $runs += @{
        Name   = "spatial_frequency_ffpp_celebdf_e2e_seed$seed"
        Config = "configs\spatial_frequency_ffpp_celebdf_e2e_seed$seed.yaml"
        Best   = "checkpoints\spatial_frequency_ffpp_celebdf_e2e_seed$seed\qicnn_4expert_ffpp_celebdf_e2e_seed${seed}_best.pt"
    }
    $runs += @{
        Name   = "classical_moe_ffpp_celebdf_e2e_seed$seed"
        Config = "configs\classical_moe_ffpp_celebdf_e2e_seed$seed.yaml"
        Best   = "checkpoints\classical_moe_ffpp_celebdf_e2e_seed$seed\classical_moe_4expert_ffpp_celebdf_e2e_seed${seed}_best.pt"
    }
}

foreach ($run in $runs) {
    if (Test-Path $run.Best) {
        Write-Output "=== $(Get-Date -Format o) skipping $($run.Name) (best checkpoint present) ==="
        continue
    }

    $logDir = Join-Path "logs" $run.Name
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null

    Write-Output "=== $(Get-Date -Format o) starting $($run.Name) ==="
    & $python src\train_sequence.py `
        --baseline-checkpoint $baseline `
        --quantum-config $run.Config `
        *>&1 | Out-File -FilePath (Join-Path $logDir "launcher.log") -Encoding utf8

    if ($LASTEXITCODE -ne 0) {
        Write-Output "=== $(Get-Date -Format o) $($run.Name) FAILED (exit $LASTEXITCODE); stopping ==="
        Write-Output "--- last 40 lines of $(Join-Path $logDir 'launcher.log') ---"
        Get-Content (Join-Path $logDir "launcher.log") -Tail 40 -ErrorAction SilentlyContinue
        exit $LASTEXITCODE
    }
    Write-Output "=== $(Get-Date -Format o) finished $($run.Name) ==="
}

Write-Output "=== $(Get-Date -Format o) all seed runs complete ==="
Write-Output "Next: check the cap with .\.venv\Scripts\python.exe scripts\check_seed_stopping.py"
