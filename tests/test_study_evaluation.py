import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from evaluate_study import aggregate_predictions, binary_metrics, paired_group_bootstrap_auc
from evaluate_control import run_control_evaluation


def test_binary_metrics_perfect_predictions():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.01, 0.1, 0.9, 0.99])
    metrics = binary_metrics(labels, probabilities)
    assert metrics["auc_roc"] == pytest.approx(1.0)
    assert metrics["average_precision"] == pytest.approx(1.0)
    assert metrics["balanced_accuracy"] == pytest.approx(1.0)
    assert metrics["eer"] == pytest.approx(0.0)
    assert metrics["tpr_at_1pct_fpr"] == pytest.approx(1.0)


def test_group_bootstrap_identical_predictions_has_zero_delta():
    labels = np.array([0, 1, 0, 1, 0, 1])
    probabilities = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7])
    groups = np.array(["a", "a", "b", "b", "c", "c"])
    result = paired_group_bootstrap_auc(
        labels, probabilities, probabilities, groups, samples=100, seed=7
    )
    assert result["auc_delta"] == pytest.approx(0.0)
    assert result["ci_95_low"] == pytest.approx(0.0)
    assert result["ci_95_high"] == pytest.approx(0.0)


def test_aggregate_predictions_averages_frames_by_source_video():
    result = aggregate_predictions(
        labels=np.array([0, 0, 1, 1]),
        probabilities=np.array([0.1, 0.3, 0.7, 0.9]),
        units=np.array(["real/001.mp4", "real/001.mp4", "fake/001.mp4", "fake/001.mp4"]),
        methods=np.array(["original", "original", "Deepfakes", "Deepfakes"]),
        groups=np.array(["identity-1"] * 4),
    )
    labels, probabilities, methods, groups = result
    assert labels.tolist() == [0, 1]
    assert probabilities.tolist() == pytest.approx([0.2, 0.8])
    assert methods.tolist() == ["original", "Deepfakes"]
    assert groups.tolist() == ["identity-1", "identity-1"]


def test_aggregate_predictions_rejects_inconsistent_unit_metadata():
    with pytest.raises(ValueError, match="Inconsistent metadata"):
        aggregate_predictions(
            labels=np.array([0, 1]),
            probabilities=np.array([0.1, 0.9]),
            units=np.array(["same.mp4", "same.mp4"]),
            methods=np.array(["original", "Deepfakes"]),
            groups=np.array(["identity-1", "identity-1"]),
        )


def test_control_evaluation_compares_against_saved_references(tmp_path, monkeypatch):
    labels = np.array([0, 1, 0, 1])
    methods = ["original", "Deepfakes", "original", "Deepfakes"]
    groups = ["identity-1", "identity-1", "identity-2", "identity-2"]
    reference_path = tmp_path / "reference.csv"
    with reference_path.open("w", encoding="utf-8", newline="") as handle:
        import csv

        writer = csv.DictWriter(handle, fieldnames=[
            "label", "method", "group_id", "source_video",
            "prob_fake_baseline", "prob_fake_spatial_frequency_qicnn",
        ])
        writer.writeheader()
        for index, label in enumerate(labels):
            writer.writerow({
                "label": label,
                "method": methods[index],
                "group_id": groups[index],
                "source_video": f"video-{index}",
                "prob_fake_baseline": [0.4, 0.6, 0.3, 0.7][index],
                "prob_fake_spatial_frequency_qicnn": [0.2, 0.8, 0.1, 0.9][index],
            })

    # The control evaluator inherits the baseline and quantum fingerprints from
    # the run that produced the reference scores, and refuses to write a report
    # without them. The fixture therefore needs the sibling report, not just the
    # predictions CSV.
    (tmp_path / "report.json").write_text(
        json.dumps({
            "models": {
                "baseline": {
                    "checkpoint": "checkpoints/baseline/baseline_best.pt",
                    "provenance": {"weight_fingerprint": "0" * 16, "epoch": 21},
                },
                "spatial_frequency_qicnn": {
                    "checkpoint": "checkpoints/quantum/qicnn_best.pt",
                    "provenance": {"weight_fingerprint": "1" * 16, "epoch": 10},
                },
            }
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "evaluate_control.predict",
        lambda *_: (labels, np.array([0.1, 0.9, 0.05, 0.95])),
    )
    # The control's own checkpoint is fingerprinted before the report is
    # written, and no checkpoint exists here. Stubbing it keeps the test on the
    # comparison logic while leaving the fail-closed path itself covered by
    # test_control_evaluation_refuses_unstamped_reference below.
    monkeypatch.setattr(
        "evaluate_control.checkpoint_provenance",
        lambda path: {"weight_fingerprint": "2" * 16, "epoch": 7},
    )
    output_dir = tmp_path / "output"
    report = run_control_evaluation(
        "control.yaml", "control.pt", reference_path, output_dir,
        bootstrap_samples=20,
    )

    assert set(report["models"]) == {
        "baseline", "quantum_spatial_frequency", "classical_moe",
    }
    assert "classical_moe_vs_quantum_spatial_frequency" in (
        report["comparisons"]["video_level"]
    )
    assert (output_dir / "report.json").exists()
    assert "prob_fake_classical_moe" in (output_dir / "predictions.csv").read_text()


def test_control_evaluation_refuses_unstamped_reference(tmp_path):
    """An untraceable reference must stop the run, not annotate the report.

    This is the fail-closed guarantee introduced after a superseded checkpoint
    reached a submitted table: the control reads baseline and quantum scores
    from a prior run, so those two arms are exactly as capable of being
    untraceable as the one it evaluates itself.
    """
    from evaluate_control import _inherited_provenance
    from utils.identity import ProvenanceError

    reference_path = tmp_path / "reference.csv"
    reference_path.write_text("label,method\n0,original\n", encoding="utf-8")

    # No sibling report.json at all.
    with pytest.raises(ProvenanceError, match="no sibling report.json"):
        _inherited_provenance(reference_path)

    # Present, but one arm carries no fingerprint: equally untraceable.
    (tmp_path / "report.json").write_text(
        json.dumps({
            "models": {
                "baseline": {"provenance": {"weight_fingerprint": "0" * 16}},
                "spatial_frequency_qicnn": {"provenance": {}},
            }
        }),
        encoding="utf-8",
    )
    with pytest.raises(ProvenanceError, match="carries no fingerprint"):
        _inherited_provenance(reference_path)
