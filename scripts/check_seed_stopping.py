r"""Check the pre-registered cap condition for the Sec. VI seed replication.

The seed configs cap training at 12 epochs with patience 6. That cap was chosen
because, replayed against the seed-42 traces, it still selects the checkpoints
the manuscript reports. It is only safe for a NEW seed if that seed's peak also
falls clear of the cap. This script reads the six run logs and reports, per run,
the best epoch, the epoch training stopped at, and whether the cap bound.

A run trips the escape hatch when its best epoch is the cap epoch (12) with
fewer than three non-improving epochs behind it: the run was still improving
when the budget ran out. Per the config headers, such a seed is rerun at
epochs 20 / patience 8 in BOTH arms, never one.

    .venv\Scripts\python.exe scripts\check_seed_stopping.py
"""

import re
import sys
from pathlib import Path

CAP = 12
RUNNER = r"scripts\windows\run_seed_replication.ps1"
PATIENCE = 6
MIN_DELTA = 2e-4
WARMUP = 3

EPOCH_RE = re.compile(r"Epoch (\d+)/\d+ \|.*?auc=([0-9.]+)")

RUNS = [
    (seed, arm, Path("logs") / f"{stem}_seed{seed}" / f"{prefix}_seed{seed}.log")
    for seed in (43, 44, 45)
    for arm, stem, prefix in (
        ("quantum", "spatial_frequency_ffpp_celebdf_e2e", "qicnn_4expert_ffpp_celebdf_e2e"),
        ("classical", "classical_moe_ffpp_celebdf_e2e", "classical_moe_4expert_ffpp_celebdf_e2e"),
    )
]


def trace(log: Path):
    if not log.exists():
        return None
    return [(int(e), float(a)) for e, a in EPOCH_RE.findall(log.read_text(encoding="utf-8", errors="replace"))]


def summarise(pairs):
    """Replay the trainer's rule to recover best epoch and trailing no-improve count."""
    best, best_ep, no_improve = -1e9, None, 0
    for epoch, auc in pairs:
        if auc > best + MIN_DELTA:
            best, best_ep, no_improve = auc, epoch, 0
        elif epoch > WARMUP:
            no_improve += 1
        else:
            no_improve = 0
    return best_ep, best, no_improve, pairs[-1][0]


def main() -> int:
    tripped, missing, never_improved = [], [], []
    print(f"{'seed':>5} {'arm':>10} {'best ep':>8} {'best auc':>9} {'stopped':>8} {'cap bound':>10}")
    for seed, arm, log in RUNS:
        pairs = trace(log)
        if not pairs:
            missing.append(f"seed {seed} {arm}")
            print(f"{seed:>5} {arm:>10} {'-':>8} {'-':>9} {'-':>8} {'no log':>10}")
            continue
        best_ep, best_auc, no_improve, last = summarise(pairs)
        finished = last >= CAP or no_improve >= PATIENCE
        if best_ep == 0 and finished:
            never_improved.append(f"seed {seed} {arm}")
        bound = best_ep == CAP and no_improve < 3
        if bound:
            tripped.append((seed, arm))
        stopped_early = no_improve >= PATIENCE
        note = "YES" if bound else ("no (rule)" if stopped_early else "no")
        print(f"{seed:>5} {arm:>10} {best_ep:>8} {best_auc:>9.4f} {last:>8} {note:>10}")

    print()
    if missing:
        print("Incomplete: " + ", ".join(missing) + " - rerun " + RUNNER)
    if never_improved:
        print("NEVER IMPROVED ON EPOCH 0: " + ", ".join(never_improved))
        print("Best checkpoint is the pre-training validation, so training moved")
        print("nothing in that arm. Report it; do not silently pool it as a trained run.")
    if tripped:
        seeds = sorted({s for s, _ in tripped})
        print("ESCAPE HATCH TRIPPED for seed(s): " + ", ".join(str(s) for s in seeds))
        print("The cap bound while the run was still improving. Rerun BOTH arms of")
        print("each listed seed at epochs 20 / patience 8 and report the extension.")
        for s in seeds:
            ext = Path("checkpoints") / f"spatial_frequency_ffpp_celebdf_e2e_seed{s}_ext"
            if ext.exists():
                done = any(ext.glob("*_best.pt"))
                state = "complete" if done else "in progress"
                print(f"  seed {s}: extension run at 20/8 already {state} "
                      f"(see *_seed{s}_ext); judge that run, not this truncated one.")
        return 1
    if not missing:
        print("Cap clear in all six runs: every peak sits inside the budget.")
        print("Seeds 43-45 are poolable with the reported seed-42 pair.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
