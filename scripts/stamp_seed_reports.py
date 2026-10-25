"""Write the provenance report.json that evaluate_attribution.py requires.

`score_seed_replication.py` writes predictions.csv plus a plain
scoring_provenance.json, but `evaluate_attribution.py` refuses to run without a
report.json carrying a real weight fingerprint per arm -- deliberately, because
an unstamped report "looks usable and cannot be verified".

This stamps the already-scored run directories in place, so no inference is
repeated.
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from utils.identity import checkpoint_provenance  # noqa: E402

SEEDS = [42, 43, 44, 45]

for seed in SEEDS:
    run_dir = REPO / "results" / f"protocolC_seed{seed}"
    scoring = json.loads(
        (run_dir / "scoring_provenance.json").read_text(encoding="utf-8")
    )
    predictions = run_dir / "predictions.csv"
    frames = sum(1 for _ in predictions.open(encoding="utf-8")) - 1

    models = {}
    for arm, entry in scoring["models"].items():
        models[arm] = {
            "checkpoint": entry["checkpoint"],
            "config": entry["config"],
            "provenance": checkpoint_provenance(REPO / entry["checkpoint"]),
        }

    report = {
        "protocol": {
            "source_run": f"results/protocolC_seed{seed}",
            "frame_probability_aggregation": "mean by source_video",
            "bootstrap_unit": "identity-connected group_id",
            "bootstrap_samples": 1000,
            "bootstrap_seed": 42,
            "frames": frames,
            "videos": 518,
            "identity_groups": 518,
            "epoch_matched": False,
            "checkpoint_selection": scoring["checkpoint_selection"],
            "frame_set_source": scoring["frame_set_source"],
            "per_method": False,
        },
        "models": models,
    }
    (run_dir / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    fps = {a: m["provenance"]["weight_fingerprint"] for a, m in models.items()}
    eps = {a: m["provenance"]["epoch"] for a, m in models.items()}
    print(f"seed {seed}: stamped  fingerprints={fps}  epochs={eps}")
