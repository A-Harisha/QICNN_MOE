"""Paired quantum-vs-classical attribution tests on an existing protocol run.

Section V-B of the manuscript asserts an attribution null -- that the variational
circuit is indistinguishable from a parameter-matched classical map. Establishing
that requires a PAIRED bootstrap between the two arms. Until this script existed
only the in-domain run carried one; the transfer protocols carried each arm
against the frozen baseline and the quantum-vs-classical statement was made by
subtracting those two deltas. Point estimates do subtract; confidence intervals
do not, so the intervals had no run behind them.

This script reads a completed protocol run -- its predictions.csv and its
report.json -- and computes the missing paired comparison with the same
estimator, resample count and seed used everywhere else. It evaluates no
checkpoints of its own: both arms' scores already exist in the source CSV, so
their provenance is INHERITED from the source report and the run refuses to
proceed if either arm is unstamped.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from evaluate_study import aggregate_predictions, paired_group_bootstrap_auc
from utils.identity import ProvenanceError

BOOTSTRAP_SEED = 42


def _load_predictions(run_dir: Path):
    path = run_dir / "predictions.csv"
    if not path.exists():
        raise ProvenanceError(f"{path} does not exist; nothing to compare")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ProvenanceError(f"{path} is empty")
    columns = {
        key[len("prob_fake_"):]: np.asarray([float(row[key]) for row in rows])
        for key in rows[0]
        if key.startswith("prob_fake_")
    }
    return {
        "labels": np.asarray([int(row["label"]) for row in rows]),
        "groups": np.asarray([row["group_id"] for row in rows]),
        "units": np.asarray([row["source_video"] for row in rows]),
        "methods": np.asarray([row["method"] for row in rows]),
        "probabilities": columns,
    }


def _inherited_provenance(run_dir: Path, arms):
    """Carry the source run's fingerprints forward, or refuse to run.

    The two arms are byte-identical in parameter structure, so a weight
    fingerprint cannot by itself say which arm is quantum -- only the config
    recorded at training time can. Both are carried so the distinction stays
    auditable rather than implicit.
    """
    report_path = run_dir / "report.json"
    if not report_path.exists():
        raise ProvenanceError(
            f"{report_path} is missing, so the arms cannot be traced to "
            f"checkpoints. Re-run the protocol evaluation first."
        )
    source = json.loads(report_path.read_text(encoding="utf-8"))
    models = source.get("models") or {}
    inherited = {}
    for arm in arms:
        entry = models.get(arm) or {}
        provenance = entry.get("provenance") or {}
        if not provenance.get("weight_fingerprint"):
            raise ProvenanceError(
                f"model {arm!r} in {report_path} carries no weight fingerprint; "
                f"an untraceable arm cannot support a published comparison"
            )
        inherited[arm] = {
            "checkpoint": entry.get("checkpoint"),
            "config": entry.get("config"),
            "provenance": provenance,
            "provenance_inherited_from": str(report_path).replace("\\", "/"),
        }
    return inherited


def _compare(labels, candidate, reference, groups, methods, samples, per_method):
    """Paired bootstrap overall, and per manipulation when asked.

    A per-method comparison restricts to that manipulation plus the real class,
    matching how `_per_method_metrics` in evaluate_study slices its metrics, so
    the two are read on the same subsets.
    """
    result = {
        "overall": paired_group_bootstrap_auc(
            labels, candidate, reference, groups, samples, BOOTSTRAP_SEED
        )
    }
    if not per_method:
        return result["overall"]
    methods = np.asarray(methods)
    for method in sorted(set(methods.tolist()) - {"original"}):
        mask = (methods == "original") | (methods == method)
        if len(np.unique(labels[mask])) < 2:
            continue
        result[method] = paired_group_bootstrap_auc(
            labels[mask], candidate[mask], reference[mask],
            groups[mask], samples, BOOTSTRAP_SEED,
        )
    return result


def run_attribution(
    run_dir, candidate, reference, output_dir, bootstrap_samples=1000, per_method=False
):
    run_dir = Path(run_dir)
    data = _load_predictions(run_dir)
    probabilities = data["probabilities"]
    for arm in (candidate, reference):
        if arm not in probabilities:
            raise ProvenanceError(
                f"column prob_fake_{arm} not present in {run_dir/'predictions.csv'}; "
                f"available: {sorted(probabilities)}"
            )
    models = _inherited_provenance(run_dir, (candidate, reference))

    candidate_epoch = models[candidate]["provenance"].get("epoch")
    reference_epoch = models[reference]["provenance"].get("epoch")

    frame = _compare(
        data["labels"], probabilities[candidate], probabilities[reference],
        data["groups"], data["methods"], bootstrap_samples, per_method,
    )
    video_labels, video_candidate, video_methods, video_groups = aggregate_predictions(
        data["labels"], probabilities[candidate],
        data["units"], data["methods"], data["groups"],
    )
    _, video_reference, _, _ = aggregate_predictions(
        data["labels"], probabilities[reference],
        data["units"], data["methods"], data["groups"],
    )
    video = _compare(
        video_labels, video_candidate, video_reference,
        video_groups, video_methods, bootstrap_samples, per_method,
    )

    key = f"{candidate}_vs_{reference}"
    report = {
        "protocol": {
            "source_run": str(run_dir).replace("\\", "/"),
            "frame_probability_aggregation": "mean by source_video",
            "bootstrap_unit": "identity-connected group_id",
            "bootstrap_samples": bootstrap_samples,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "frames": int(len(data["labels"])),
            "videos": int(len(video_labels)),
            "identity_groups": int(len(np.unique(data["groups"]))),
            "epoch_matched": candidate_epoch == reference_epoch,
            "candidate_epoch": candidate_epoch,
            "reference_epoch": reference_epoch,
            "per_method": per_method,
        },
        "models": models,
        "comparisons": {"frame_level": {key: frame}, "video_level": {key: video}},
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="completed protocol run directory")
    parser.add_argument("--candidate", required=True, help="candidate arm column suffix")
    parser.add_argument("--reference", required=True, help="reference arm column suffix")
    parser.add_argument("--output", required=True, help="directory for the report")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument(
        "--per-method",
        action="store_true",
        help="also break the comparison down by manipulation method",
    )
    args = parser.parse_args()

    report = run_attribution(
        args.run, args.candidate, args.reference, args.output,
        args.bootstrap_samples, args.per_method,
    )
    key = f"{args.candidate}_vs_{args.reference}"
    if not report["protocol"]["epoch_matched"]:
        print(
            f"WARNING: arms are not epoch-matched "
            f"(candidate epoch {report['protocol']['candidate_epoch']}, "
            f"reference epoch {report['protocol']['reference_epoch']})"
        )
    for level in ("frame_level", "video_level"):
        payload = report["comparisons"][level][key]
        entries = payload if args.per_method else {"overall": payload}
        for method, value in entries.items():
            verdict = (
                "contains zero"
                if value["ci_95_low"] <= 0.0 <= value["ci_95_high"]
                else "excludes zero"
            )
            print(
                f"{level:<12} {method:<16} delta={value['auc_delta']:+.5f}  "
                f"CI[{value['ci_95_low']:+.5f}, {value['ci_95_high']:+.5f}]  "
                f"P={value['probability_candidate_superior']:.3f}  {verdict}"
            )


if __name__ == "__main__":
    main()
