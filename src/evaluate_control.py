"""Evaluate a matched classical control against audited study predictions."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from evaluate_study import (
    _per_method_metrics,
    aggregate_predictions,
    paired_group_bootstrap_auc,
    predict,
)
from utils.identity import ProvenanceError, checkpoint_provenance


def _inherited_provenance(reference_predictions_path):
    """Provenance of the models whose scores arrive via the reference CSV.

    The control evaluates only its own checkpoint; baseline and quantum scores
    are read from a prior run. Those two are just as capable of coming from a
    superseded checkpoint, so their fingerprints are carried over from the run
    that produced them and the report refuses to be written without them.
    """
    report_path = Path(reference_predictions_path).with_name("report.json")
    if not report_path.exists():
        raise ProvenanceError(
            f"Reference predictions {reference_predictions_path!r} have no "
            f"sibling report.json, so the baseline and quantum scores cannot "
            f"be traced to checkpoints. Re-run the study evaluation first."
        )
    reference_report = json.loads(report_path.read_text(encoding="utf-8"))
    inherited = {}
    for source_name, target_name in (
        ("baseline", "baseline"),
        ("spatial_frequency_qicnn", "quantum_spatial_frequency"),
    ):
        entry = (reference_report.get("models", {}).get(source_name) or {})
        provenance = entry.get("provenance") or {}
        if not provenance.get("weight_fingerprint"):
            raise ProvenanceError(
                f"Reference run {report_path!s} carries no fingerprint for "
                f"{source_name!r}. It predates provenance stamping and must be "
                f"re-run before its numbers are used."
            )
        inherited[target_name] = dict(provenance, inherited_from=str(report_path))
    return inherited


def _comparison_by_method(
    labels,
    candidate_probabilities,
    reference_probabilities,
    groups,
    methods,
    bootstrap_samples,
):
    methods = np.asarray(methods)
    masks = {"overall": np.ones(len(labels), dtype=bool)}
    for method in sorted(set(methods) - {"original"}):
        masks[method] = (methods == "original") | (methods == method)
    return {
        name: paired_group_bootstrap_auc(
            np.asarray(labels)[mask],
            np.asarray(candidate_probabilities)[mask],
            np.asarray(reference_probabilities)[mask],
            np.asarray(groups)[mask],
            samples=bootstrap_samples,
        )
        for name, mask in masks.items()
    }


def run_control_evaluation(
    control_config,
    control_checkpoint,
    reference_predictions_path,
    output_dir,
    cache_path=None,
    bootstrap_samples=1000,
):
    reference_predictions_path = Path(reference_predictions_path)
    with reference_predictions_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError("Reference prediction file is empty")

    required_columns = {
        "label",
        "method",
        "group_id",
        "source_video",
        "prob_fake_baseline",
        "prob_fake_spatial_frequency_qicnn",
    }
    missing = required_columns - set(rows[0])
    if missing:
        raise ValueError(f"Reference predictions are missing columns: {sorted(missing)}")

    expected_labels = np.asarray([int(row["label"]) for row in rows])
    methods = np.asarray([row["method"] for row in rows])
    groups = np.asarray([row["group_id"] for row in rows])
    source_videos = np.asarray([row["source_video"] for row in rows])
    probabilities = {
        "baseline": np.asarray([float(row["prob_fake_baseline"]) for row in rows]),
        "quantum_spatial_frequency": np.asarray([
            float(row["prob_fake_spatial_frequency_qicnn"]) for row in rows
        ]),
    }
    labels, probabilities["classical_moe"] = predict(
        control_config, control_checkpoint, cache_path
    )
    if not np.array_equal(labels, expected_labels):
        raise RuntimeError("Label order mismatch while evaluating classical_moe")

    video_labels = None
    video_methods = None
    video_groups = None
    video_probabilities = {}
    for name, model_probabilities in probabilities.items():
        aggregated = aggregate_predictions(
            expected_labels,
            model_probabilities,
            source_videos,
            methods,
            groups,
        )
        current_labels, video_probabilities[name], current_methods, current_groups = aggregated
        if video_labels is None:
            video_labels = current_labels
            video_methods = current_methods
            video_groups = current_groups
        elif not (
            np.array_equal(current_labels, video_labels)
            and np.array_equal(current_methods, video_methods)
            and np.array_equal(current_groups, video_groups)
        ):
            raise RuntimeError(f"Video aggregation order mismatch for {name}")

    provenance_by_model = _inherited_provenance(reference_predictions_path)
    provenance_by_model["classical_moe"] = dict(
        checkpoint_provenance(control_checkpoint),
        checkpoint=str(control_checkpoint),
        config=str(control_config),
    )
    missing = set(probabilities) - set(provenance_by_model)
    if missing:
        raise ProvenanceError(f"No provenance for models: {sorted(missing)}")

    report = {
        "protocol": {
            "frame_probability_aggregation": "mean by source_video",
            "bootstrap_unit": "identity-connected group_id",
            "bootstrap_samples": int(bootstrap_samples),
            "reference_predictions": str(reference_predictions_path),
        },
        "models": {
            name: {
                "provenance": provenance_by_model[name],
                "frame_level": _per_method_metrics(
                    expected_labels, model_probabilities, methods
                ),
                "video_level": _per_method_metrics(
                    video_labels, video_probabilities[name], video_methods
                ),
            }
            for name, model_probabilities in probabilities.items()
        },
        "comparisons": {"frame_level": {}, "video_level": {}},
    }
    for reference in ("baseline", "quantum_spatial_frequency"):
        comparison_name = f"classical_moe_vs_{reference}"
        report["comparisons"]["frame_level"][comparison_name] = _comparison_by_method(
            expected_labels,
            probabilities["classical_moe"],
            probabilities[reference],
            groups,
            methods,
            bootstrap_samples,
        )
        report["comparisons"]["video_level"][comparison_name] = _comparison_by_method(
            video_labels,
            video_probabilities["classical_moe"],
            video_probabilities[reference],
            video_groups,
            video_methods,
            bootstrap_samples,
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_rows = []
    for index, row in enumerate(rows):
        output = dict(row)
        output["prob_fake_classical_moe"] = f"{probabilities['classical_moe'][index]:.8f}"
        output_rows.append(output)
    with (output_dir / "predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=True), encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate the matched classical MoE control")
    parser.add_argument("--control-config", default="configs/classical_moe_tuned.yaml")
    parser.add_argument(
        "--control-checkpoint",
        default="checkpoints/classical_moe_4expert_tuned/classical_moe_4expert_tuned_best.pt",
    )
    parser.add_argument(
        "--reference-predictions",
        default="results/phase1_4expert_tuned_audit/predictions.csv",
    )
    parser.add_argument("--output", default="results/classical_moe_4expert_tuned_audit")
    parser.add_argument("--cache", default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    args = parser.parse_args()
    report = run_control_evaluation(
        args.control_config,
        args.control_checkpoint,
        args.reference_predictions,
        args.output,
        args.cache,
        args.bootstrap_samples,
    )
    print(json.dumps(report, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()