"""Score the paired multi-seed replication on the Protocol C evaluation set.

Training for seeds 42-45 is already complete; this script only runs inference,
so it costs minutes rather than the ~32 h per paired seed that training did.

WHY THE FRAME SET IS TAKEN FROM DISK RATHER THAN REBUILT
--------------------------------------------------------
The seed-42 Protocol C run (`results/protocolC_epochmatched`) was produced by an
ad-hoc invocation that no script in this repository reproduces: the 518 videos
carry a four-frame budget (2,072 rows) whose selection is not recoverable from
`evaluate_generalization.py`. Rebuilding the frame set by re-deriving that budget
would risk scoring a *different* 2,072 frames and silently destroying
comparability with the seed already reported in the manuscript.

So the frame list is read back from the seed-42 predictions file and reused
verbatim. Every seed is then scored on exactly the rows seed 42 was scored on,
which is the property the pre-registration in the seed configs depends on.

WHICH CHECKPOINT
----------------
Default is `*_best.pt` for both arms. The stopping rule fixed in the seed configs
(epochs 12, patience 6) selects the best-validation checkpoint, and every seed has
one. Epoch-10 matching is NOT available across the board: the seed-45 classical arm
early-stopped at epoch 9 and has no epoch-10 checkpoint.

Note that `results/attribution_protocolC/report.json` in the manuscript is
epoch-matched at epoch 10, whereas seed 42's *_best.pt are quantum epoch 11 and
classical epoch 6. The two framings are not interchangeable, which is why seed 42
is re-scored here under the same rule as the other seeds rather than having its
published number pooled in directly.

Usage
-----
    python scripts/score_seed_replication.py                  # seeds 42 43 44 45
    python scripts/score_seed_replication.py --seeds 43 44 45 # subset
    python scripts/score_seed_replication.py --dry-run        # resolve paths only
"""

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from evaluate_generalization import build_eval_dataset, predict_dataset  # noqa: E402
from utils.config import load_config  # noqa: E402

REFERENCE_RUN = REPO / "results" / "protocolC_epochmatched" / "predictions.csv"
DATASET_ROOT = REPO / "data" / "celebdf_v3_aligned"
MANIFEST = "manifest.csv"

# Seed 42 is the run already reported; its directories carry no seed suffix.
def _arm_paths(seed: int, arm: str, checkpoint: str) -> tuple[Path, Path]:
    suffix = "" if seed == 42 else f"_seed{seed}"
    if arm == "q":
        run = f"spatial_frequency_ffpp_celebdf_e2e{suffix}"
        stem = f"qicnn_4expert_ffpp_celebdf_e2e{suffix}"
        cfg = f"spatial_frequency_ffpp_celebdf_e2e{suffix}.yaml"
    else:
        run = f"classical_moe_ffpp_celebdf_e2e{suffix}"
        stem = f"classical_moe_4expert_ffpp_celebdf_e2e{suffix}"
        cfg = f"classical_moe_ffpp_celebdf_e2e{suffix}.yaml"
    return (
        REPO / "configs" / cfg,
        REPO / "checkpoints" / run / f"{stem}_{checkpoint}.pt",
    )


def _read_reference_rows() -> list[dict]:
    if not REFERENCE_RUN.exists():
        raise SystemExit(f"Reference run not found: {REFERENCE_RUN}")
    with REFERENCE_RUN.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"Reference run is empty: {REFERENCE_RUN}")
    return rows


def _manifest_test_rows() -> list[dict]:
    path = DATASET_ROOT / MANIFEST
    if not path.exists():
        raise SystemExit(f"Manifest not found: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return [r for r in csv.DictReader(handle) if r.get("split") == "test"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45])
    parser.add_argument("--checkpoint", default="best", choices=("best", "epoch10"))
    parser.add_argument("--output-root", default=str(REPO / "results"))
    parser.add_argument("--dry-run", action="store_true",
                        help="resolve and validate paths without loading models")
    args = parser.parse_args()

    reference = _read_reference_rows()
    wanted = [r["image_path"] for r in reference]
    wanted_set = set(wanted)
    if len(wanted_set) != len(wanted):
        raise SystemExit("Reference run contains duplicate image_path values")

    rows = _manifest_test_rows()
    index_of = {r["image_path"]: i for i, r in enumerate(rows)}
    missing = [p for p in wanted if p not in index_of]
    if missing:
        raise SystemExit(
            f"{len(missing)} reference frames absent from {DATASET_ROOT / MANIFEST}; "
            f"first: {missing[0]}"
        )
    keep = [index_of[p] for p in wanted]

    print(f"reference run : {REFERENCE_RUN}")
    print(f"dataset root  : {DATASET_ROOT}")
    print(f"manifest test : {len(rows)} rows -> scoring {len(keep)} frames")
    print(f"videos        : {len({r['source_video'] for r in reference})}")
    print(f"checkpoint    : *_{args.checkpoint}.pt\n")

    # Validate every path before loading anything, so a typo fails in seconds.
    plan = {}
    for seed in args.seeds:
        for arm in ("q", "c"):
            cfg, ckpt = _arm_paths(seed, arm, args.checkpoint)
            for p in (cfg, ckpt):
                if not p.exists():
                    raise SystemExit(f"seed {seed} arm {arm}: missing {p}")
            plan[(seed, arm)] = (cfg, ckpt)
            print(f"  seed {seed} {arm}: {ckpt.relative_to(REPO)}")
    print()

    if args.dry_run:
        print("dry run: paths resolved, nothing scored.")
        return

    image_size = load_config(str(plan[(args.seeds[0], "q")][0])).get(
        "model", {}
    ).get("image_size", 224)

    for seed in args.seeds:
        out_dir = Path(args.output_root) / f"protocolC_seed{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        probs, meta = {}, {}
        for arm in ("q", "c"):
            cfg, ckpt = plan[(seed, arm)]
            dataset = build_eval_dataset(
                str(DATASET_ROOT), MANIFEST, image_size, rows, keep
            )
            name = f"{arm}_seed{seed}"
            probs[name] = predict_dataset(str(cfg), str(ckpt), dataset)
            meta[name] = {
                "checkpoint": str(ckpt.relative_to(REPO)).replace("\\", "/"),
                "config": str(cfg.relative_to(REPO)).replace("\\", "/"),
            }

        fieldnames = list(reference[0].keys())
        fieldnames = [f for f in fieldnames if not f.startswith("prob_fake_")]
        fieldnames += [f"prob_fake_{n}" for n in probs]
        with (out_dir / "predictions.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for i, src in enumerate(reference):
                row = {k: src[k] for k in fieldnames if k in src}
                for n, values in probs.items():
                    row[f"prob_fake_{n}"] = f"{values[i]:.8f}"
                writer.writerow(row)

        (out_dir / "scoring_provenance.json").write_text(
            json.dumps(
                {
                    "seed": seed,
                    "checkpoint_selection": args.checkpoint,
                    "frames": len(keep),
                    "frame_set_source": str(
                        REFERENCE_RUN.relative_to(REPO)
                    ).replace("\\", "/"),
                    "models": meta,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"wrote {out_dir / 'predictions.csv'}")

    print("\nNow run the paired bootstrap for each seed:\n")
    for seed in args.seeds:
        print(
            f"  python src/evaluate_attribution.py"
            f" --run results/protocolC_seed{seed}"
            f" --candidate q_seed{seed}"
            f" --reference c_seed{seed}"
            f" --output results/attribution_protocolC_seed{seed}"
        )


if __name__ == "__main__":
    main()
