"""Tests for the paired quantum-vs-classical attribution evaluator.

This module produces numbers that appear in the manuscript, so the properties
worth pinning are: it refuses to run on an untraceable source, it reports
whether the two arms are epoch-matched rather than assuming it, and its paired
bootstrap is the same estimator used everywhere else.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from evaluate_attribution import _inherited_provenance, run_attribution
from evaluate_study import paired_group_bootstrap_auc
from utils.identity import ProvenanceError

COLUMNS = [
    "image_path", "label", "split", "method", "video_id", "group_id",
    "frame_index", "source_video", "face_score",
    "prob_fake_quantum", "prob_fake_classical",
]


def _write_run(directory, *, stamped=True, quantum_epoch=10, classical_epoch=10):
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    rng = np.random.default_rng(0)
    # 8 source videos of 4 frames each; a video carries one label throughout,
    # and each identity group pairs one real video with one fake one so every
    # bootstrap resample can contain both classes.
    for index in range(32):
        video = index // 4
        label = video % 2
        rows.append({
            "image_path": f"frames/{index}.jpg",
            "label": label,
            "split": "test",
            "method": "Deepfakes" if label else "original",
            "video_id": f"v{video}",
            "group_id": f"identity-{video // 2}",
            "frame_index": index,
            "source_video": f"v{video}.mp4",
            "face_score": 0.99,
            "prob_fake_quantum": float(np.clip(label * 0.6 + rng.normal(0.2, 0.1), 0, 1)),
            "prob_fake_classical": float(np.clip(label * 0.6 + rng.normal(0.2, 0.1), 0, 1)),
        })
    with (directory / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    def provenance(epoch):
        return {"weight_fingerprint": f"{epoch:016x}", "epoch": epoch} if stamped else {}

    (directory / "report.json").write_text(
        json.dumps({"models": {
            "quantum": {"checkpoint": "q.pt", "provenance": provenance(quantum_epoch)},
            "classical": {"checkpoint": "c.pt", "provenance": provenance(classical_epoch)},
        }}),
        encoding="utf-8",
    )
    return rows


def test_refuses_a_source_run_with_no_report(tmp_path):
    run = tmp_path / "run"
    _write_run(run)
    (run / "report.json").unlink()
    with pytest.raises(ProvenanceError, match="is missing"):
        _inherited_provenance(run, ("quantum", "classical"))


def test_refuses_an_unstamped_arm(tmp_path):
    run = tmp_path / "run"
    _write_run(run, stamped=False)
    with pytest.raises(ProvenanceError, match="no weight fingerprint"):
        _inherited_provenance(run, ("quantum", "classical"))


def test_refuses_a_column_that_is_not_present(tmp_path):
    run = tmp_path / "run"
    _write_run(run)
    with pytest.raises(ProvenanceError, match="prob_fake_missing"):
        run_attribution(run, "missing", "classical", tmp_path / "out")


def test_records_whether_the_arms_are_epoch_matched(tmp_path):
    matched = tmp_path / "matched"
    _write_run(matched, quantum_epoch=10, classical_epoch=10)
    report = run_attribution(matched, "quantum", "classical", tmp_path / "out_a", 50)
    assert report["protocol"]["epoch_matched"] is True

    skewed = tmp_path / "skewed"
    _write_run(skewed, quantum_epoch=10, classical_epoch=7)
    report = run_attribution(skewed, "quantum", "classical", tmp_path / "out_b", 50)
    assert report["protocol"]["epoch_matched"] is False
    assert report["protocol"]["candidate_epoch"] == 10
    assert report["protocol"]["reference_epoch"] == 7


def test_frame_level_delta_matches_the_shared_estimator(tmp_path):
    run = tmp_path / "run"
    rows = _write_run(run)
    report = run_attribution(run, "quantum", "classical", tmp_path / "out", 200)

    labels = np.array([int(r["label"]) for r in rows])
    groups = np.array([r["group_id"] for r in rows])
    expected = paired_group_bootstrap_auc(
        labels,
        np.array([r["prob_fake_quantum"] for r in rows]),
        np.array([r["prob_fake_classical"] for r in rows]),
        groups, 200, 42,
    )
    actual = report["comparisons"]["frame_level"]["quantum_vs_classical"]
    assert actual["auc_delta"] == pytest.approx(expected["auc_delta"])
    assert actual["ci_95_low"] == pytest.approx(expected["ci_95_low"])
    assert actual["ci_95_high"] == pytest.approx(expected["ci_95_high"])


def test_identical_arms_produce_a_zero_delta(tmp_path):
    """The null the manuscript reports must be reachable, not just asserted."""
    run = tmp_path / "run"
    _write_run(run)
    report = run_attribution(run, "quantum", "quantum", tmp_path / "out", 50)
    for level in ("frame_level", "video_level"):
        value = report["comparisons"][level]["quantum_vs_quantum"]
        assert value["auc_delta"] == pytest.approx(0.0)
        assert value["ci_95_low"] == pytest.approx(0.0)
        assert value["ci_95_high"] == pytest.approx(0.0)


def test_per_method_breakdown_is_opt_in(tmp_path):
    run = tmp_path / "run"
    _write_run(run)
    plain = run_attribution(run, "quantum", "classical", tmp_path / "a", 50)
    assert "auc_delta" in plain["comparisons"]["video_level"]["quantum_vs_classical"]

    split = run_attribution(run, "quantum", "classical", tmp_path / "b", 50, per_method=True)
    entry = split["comparisons"]["video_level"]["quantum_vs_classical"]
    assert set(entry) == {"overall", "Deepfakes"}
