# Seed 44 extension: reruns BOTH arms at epochs 20 / patience 8, the budget the
# reported seed-42 pair used, because the 12/6 cap bound on both arms while they
# were still improving. Pre-registered in the seed-44 config headers.
#
#   .\scripts\windows\run_seed44_extension.ps1            # waits for the main sweep, then runs
#   .\scripts\windows\run_seed44_extension.ps1 -NoWait    # runs immediately
#
# WAITS for the main sweep (logs\seed_replication\runner.pid) to exit first, so
# the two jobs never contend for the GPU. Resumable and idempotent the same way
# the main runner is: a run whose *_best.pt exists is skipped.
#
# Budget at the measured pace of this sweep (quantum 1.78 h/epoch, classical
# 0.90 h/epoch): up to 35.6 h + 18.0 h = ~54 h if neither arm stops early.
#
# The truncated 12-epoch seed-44 run is left untouched under *_seed44; this
# writes to *_seed44_ext, so both budgets survive on disk for reporting.

param([switch]$NoWait)

# All paths below are relative to the repository root.
Set-Location (Join-Path $PSScriptRoot "..\..")

# Not "Stop": a native exe writing to stderr raises NativeCommandError in PS 5.1
# and would abort the script on the first Python warning. $LASTEXITCODE is the
# reliable failure signal for a native exe.
$ErrorActionPreference = "Continue"

$python   = ".\.venv\Scripts\python.exe"
$baseline = "checkpoints\baseline_ffpp_celebdf\baseline_ffpp_celebdf_best.pt"

if (-not (Test-Path $python))   { Write-Error "Interpreter not found: $python"; exit 1 }
if (-not (Test-Path $baseline)) { Write-Error "Baseline trunk not found: $baseline"; exit 1 }

if (-not $NoWait) {
    $pidFile = "logs\seed_replication\runner.pid"
    if (Test-Path $pidFile) {
        $mainPid = [int](Get-Content $pidFile)
        $main = Get-Process -Id $mainPid -ErrorAction SilentlyContinue
        if ($main) {
            Write-Output "=== $(Get-Date -Format o) waiting for main sweep (PID $mainPid) to finish ==="
            while (Get-Process -Id $mainPid -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 120 }
            Write-Output "=== $(Get-Date -Format o) main sweep exited; continuing ==="
        } else {
            Write-Output "=== $(Get-Date -Format o) main sweep (PID $mainPid) already finished ==="
        }
    }
}

# Report, but do not gate on, seed 45: the extension is independent of it.
foreach ($c in @(
    @{ N = "seed45 quantum";   P = "checkpoints\spatial_frequency_ffpp_celebdf_e2e_seed45\qicnn_4expert_ffpp_celebdf_e2e_seed45_best.pt" },
    @{ N = "seed45 classical"; P = "checkpoints\classical_moe_ffpp_celebdf_e2e_seed45\classical_moe_4expert_ffpp_celebdf_e2e_seed45_best.pt" })) {
    if (Test-Path $c.P) { Write-Output "  $($c.N): complete" } else { Write-Output "  $($c.N): NO checkpoint - check the main sweep" }
}

$runs = @(
    @{ Name   = "spatial_frequency_ffpp_celebdf_e2e_seed44_ext"
       Config = "configs\spatial_frequency_ffpp_celebdf_e2e_seed44_ext.yaml"
       Best   = "checkpoints\spatial_frequency_ffpp_celebdf_e2e_seed44_ext\qicnn_4expert_ffpp_celebdf_e2e_seed44_ext_best.pt" },
    @{ Name   = "classical_moe_ffpp_celebdf_e2e_seed44_ext"
       Config = "configs\classical_moe_ffpp_celebdf_e2e_seed44_ext.yaml"
       Best   = "checkpoints\classical_moe_ffpp_celebdf_e2e_seed44_ext\classical_moe_4expert_ffpp_celebdf_e2e_seed44_ext_best.pt" }
)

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

Write-Output "=== $(Get-Date -Format o) seed 44 extension complete ==="
