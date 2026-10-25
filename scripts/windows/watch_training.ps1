<#
.SYNOPSIS
    Live per-epoch status for the QICNN training runs.

.DESCRIPTION
    Redraws a table of every completed epoch with validation metrics, epoch
    duration, the backbone gradient norm from the diagnostics line, and an ETA
    derived from observed epoch times. Picks the most recently written run log
    automatically, so it follows the sequence from the quantum arm into the
    classical control without needing to be restarted.

.PARAMETER Log
    Specific log file to watch. Defaults to the most recently written run log.

.PARAMETER Refresh
    Seconds between redraws. Default 60; epochs land roughly every 100 minutes,
    so polling faster mainly costs screen flicker.

.PARAMETER Once
    Print a single snapshot and exit instead of looping.

.EXAMPLE
    .\scripts\windows\watch_training.ps1
    .\scripts\windows\watch_training.ps1 -Refresh 30
    .\scripts\windows\watch_training.ps1 -Once
#>
[CmdletBinding()]
param(
    [string]$Log,
    [int]$Refresh = 60,
    [switch]$Once
)

$ErrorActionPreference = "Stop"

if ($PSScriptRoot) { $root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path } else { $root = (Get-Location).Path }

function Get-ActiveLog {
    param([string]$Explicit)

    if ($Explicit) {
        if (-not (Test-Path $Explicit)) { throw "Log not found: $Explicit" }
        return (Resolve-Path $Explicit).Path
    }
    $candidates = Get-ChildItem -Path (Join-Path $root "logs") -Recurse -Filter "*.log" -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -notlike "launcher*" -and $_.Name -notlike "sequence*" -and $_.Length -gt 0 }
    if (-not $candidates) { return $null }
    return ($candidates | Sort-Object LastWriteTime | Select-Object -Last 1).FullName
}

function Read-Epochs {
    param([string]$Path)

    # Epoch 0 has no train_loss and no duration; later epochs carry both.
    $pattern = 'Epoch (\d+)/(\d+) \|(?: train_loss=([0-9.]+) \|)? val_loss=([0-9.]+) \| auc=([0-9.]+) \| f1=([0-9.]+) \| acc=([0-9.]+)(?: \| ([0-9.]+)s)?'
    $rows = New-Object System.Collections.ArrayList
    $backbone = $null
    $started = $null
    $restarts = 0

    # Read shared so an active writer never blocks us.
    $stream = [System.IO.File]::Open($Path, [System.IO.FileMode]::Open,
        [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
    try {
        $reader = New-Object System.IO.StreamReader($stream)
        while ($null -ne ($line = $reader.ReadLine())) {
            if ($line -match "Starting training on") {
                $restarts++
                if ($line -match '^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})') { $started = $matches[1] }
            }
            if ($line -match "'grad_norm/backbone': ([0-9.eE+-]+)") { $backbone = [double]$matches[1] }
            if ($line -match $pattern) {
                $duration = $null
                if ($matches[8]) { $duration = [double]$matches[8] }
                $trainLoss = $null
                if ($matches[3]) { $trainLoss = [double]$matches[3] }
                [void]$rows.Add([pscustomobject]@{
                    Epoch     = [int]$matches[1]
                    Total     = [int]$matches[2]
                    TrainLoss = $trainLoss
                    ValLoss   = [double]$matches[4]
                    AUC       = [double]$matches[5]
                    F1        = [double]$matches[6]
                    Acc       = [double]$matches[7]
                    Seconds   = $duration
                    Backbone  = $backbone
                })
                $backbone = $null
            }
        }
    } finally {
        $stream.Dispose()
    }
    return [pscustomobject]@{ Rows = $rows; Started = $started; Restarts = $restarts }
}

function Show-Status {
    param([string]$Path)

    $parsed = Read-Epochs -Path $Path
    $rows = $parsed.Rows
    $runName = Split-Path (Split-Path $Path -Parent) -Leaf

    Write-Output "=============================================================================="
    Write-Output ("  RUN   {0}" -f $runName)
    Write-Output ("  LOG   {0}" -f $Path)
    Write-Output ("  NOW   {0}    last write {1}" -f (Get-Date -Format "HH:mm:ss"),
        (Get-Item $Path).LastWriteTime.ToString("HH:mm:ss"))
    Write-Output "=============================================================================="

    if (-not $rows -or $rows.Count -eq 0) {
        Write-Output ""
        Write-Output "  No epoch lines yet - still in startup or epoch-0 validation."
        Write-Output ""
    } else {
        $best = ($rows | Sort-Object AUC -Descending | Select-Object -First 1)
        $table = $rows | Select-Object `
            @{N = 'Ep'; E = { $_.Epoch }},
            @{N = 'train'; E = { if ($null -eq $_.TrainLoss) { '-' } else { '{0:N4}' -f $_.TrainLoss } }},
            @{N = 'val'; E = { '{0:N4}' -f $_.ValLoss }},
            @{N = 'AUC'; E = { '{0:N4}' -f $_.AUC }},
            @{N = 'F1'; E = { '{0:N4}' -f $_.F1 }},
            @{N = 'acc'; E = { '{0:N4}' -f $_.Acc }},
            @{N = 'min'; E = { if ($null -eq $_.Seconds) { '-' } else { '{0:N1}' -f ($_.Seconds / 60) } }},
            @{N = 'bb_grad'; E = { if ($null -eq $_.Backbone) { '-' } else { '{0:G4}' -f $_.Backbone } }},
            @{N = 'best'; E = { if ($_.AUC -eq $best.AUC) { '<<' } else { '' } }}
        Write-Output ($table | Format-Table -AutoSize | Out-String).TrimEnd()
        Write-Output ""

        $last = $rows[$rows.Count - 1]
        $timed = $rows | Where-Object { $null -ne $_.Seconds }
        Write-Output ("  best AUC     {0:N4} at epoch {1}" -f $best.AUC, $best.Epoch)

        # Early stopping fires after 8 epochs without improvement.
        $sinceBest = $last.Epoch - $best.Epoch
        Write-Output ("  since best   {0} epoch(s)   (early stopping at 8)" -f $sinceBest)

        if ($timed) {
            $avg = ($timed | Measure-Object Seconds -Average).Average
            $remaining = $last.Total - $last.Epoch
            $eta = (Get-Date).AddSeconds($avg * $remaining)
            Write-Output ("  avg epoch    {0:N1} min" -f ($avg / 60))
            Write-Output ("  progress     epoch {0}/{1}" -f $last.Epoch, $last.Total)
            Write-Output ("  ETA (20 ep)  {0:N1} h  ->  {1:yyyy-MM-dd HH:mm}" -f (($avg * $remaining) / 3600), $eta)
        }

        # backbone grad norm was pinned at exactly 0.0 in every frozen run
        $withGrad = $rows | Where-Object { $null -ne $_.Backbone }
        if ($withGrad) {
            $latest = ($withGrad | Select-Object -Last 1).Backbone
            if ($latest -gt 0) {
                Write-Output ("  backbone     TRAINING (grad norm {0:G4})" -f $latest)
            } else {
                Write-Output "  backbone     FROZEN (grad norm 0.0)"
            }
        }
        if ($parsed.Restarts -gt 1) {
            Write-Output ("  note         log contains {0} training starts (resumed run)" -f $parsed.Restarts)
        }
    }

    # Liveness: an alive process with a stale log is the failure mode to catch.
    $python = Get-Process python -ErrorAction SilentlyContinue
    if ($python) {
        $ws = ($python | Measure-Object WorkingSet64 -Sum).Sum / 1GB
        $priv = ($python | Measure-Object PrivateMemorySize64 -Sum).Sum / 1GB
        Write-Output ("  processes    {0} python   working set {1:N1} GB   private {2:N1} GB" -f @($python).Count, $ws, $priv)
    } else {
        Write-Output "  processes    NO PYTHON RUNNING - run finished or died"
    }

    $os = Get-CimInstance Win32_OperatingSystem
    $committed = ($os.TotalVirtualMemorySize - $os.FreeVirtualMemory) * 1KB / 1GB
    $limit = $os.TotalVirtualMemorySize * 1KB / 1GB
    Write-Output ("  host mem     committed {0:N1} / {1:N1} GB   free RAM {2:N1} GB" -f $committed, $limit, ($os.FreePhysicalMemory * 1KB / 1GB))

    try {
        $smi = & nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>$null
        if ($smi) {
            $parts = $smi -split ','
            Write-Output ("  gpu          {0}% util   {1:N0} / {2:N0} MiB" -f $parts[0].Trim(), [double]$parts[1], [double]$parts[2])
        }
    } catch { }
    Write-Output ""
}

$resolved = Get-ActiveLog -Explicit $Log
if (-not $resolved) { throw "No run log found under $(Join-Path $root 'logs')." }

if ($Once) {
    Show-Status -Path $resolved
    return
}

Write-Output "Watching for epoch updates. Ctrl+C to stop (training is detached and keeps running)."
while ($true) {
    # Re-resolve each pass so the view follows the sequence into the control run.
    if (-not $Log) {
        $latest = Get-ActiveLog
        if ($latest) { $resolved = $latest }
    }
    Clear-Host
    Show-Status -Path $resolved
    Write-Output ("  refreshing every {0}s - Ctrl+C to stop" -f $Refresh)
    Start-Sleep -Seconds $Refresh
}
