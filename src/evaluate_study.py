"""Evaluate Phase 1 checkpoints on the untouched FF++ test split."""

import argparse
import csv
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from data.dataset import DeepfakeDataset
from data.feature_cache import FeatureCacheDataset
from train import build_model
from utils.config import load_config
from utils.identity import checkpoint_provenance
from utils.reproducibility import seed_everything


def expected_calibration_error(labels, probabilities, bins: int = 15) -> float:
    predictions = probabilities >= 0.5
    confidences = np.maximum(probabilities, 1.0 - probabilities)
    correctness = predictions == labels
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (confidences > lower) & (confidences <= upper)
        if mask.any():
            error += mask.mean() * abs(correctness[mask].mean() - confidences[mask].mean())
    return float(error)


def binary_metrics(labels, probabilities, threshold: float = 0.5) -> dict:
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    if len(np.unique(labels)) > 1:
        auc = float(roc_auc_score(labels, probabilities))
        average_precision = float(average_precision_score(labels, probabilities))
        fpr, tpr, _ = roc_curve(labels, probabilities)
        fnr = 1.0 - tpr
        index = int(np.nanargmin(np.abs(fnr - fpr)))
        eer = float((fnr[index] + fpr[index]) / 2.0)
        valid_fpr = tpr[fpr <= 0.01]
        tpr_at_1pct = float(valid_fpr.max()) if len(valid_fpr) else 0.0
    else:
        auc = average_precision = eer = tpr_at_1pct = float("nan")
    return {
        "samples": int(len(labels)),
        "real": int((labels == 0).sum()),
        "fake": int((labels == 1).sum()),
        "auc_roc": auc,
        "average_precision": average_precision,
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "eer": eer,
        "tpr_at_1pct_fpr": tpr_at_1pct,
        "ece_15bin": expected_calibration_error(labels, probabilities),
    }


def paired_group_bootstrap_auc(
    labels,
    candidate_probabilities,
    reference_probabilities,
    groups,
    samples: int = 1000,
    seed: int = 42,
) -> dict:
    labels = np.asarray(labels)
    candidate_probabilities = np.asarray(candidate_probabilities)
    reference_probabilities = np.asarray(reference_probabilities)
    groups = np.asarray(groups)
    unique_groups = np.unique(groups)
    group_indices = {group: np.flatnonzero(groups == group) for group in unique_groups}
    random = np.random.default_rng(seed)
    deltas = []
    for _ in range(samples):
        sampled_groups = random.choice(unique_groups, size=len(unique_groups), replace=True)
        indices = np.concatenate([group_indices[group] for group in sampled_groups])
        sampled_labels = labels[indices]
        if len(np.unique(sampled_labels)) < 2:
            continue
        candidate_auc = roc_auc_score(sampled_labels, candidate_probabilities[indices])
        reference_auc = roc_auc_score(sampled_labels, reference_probabilities[indices])
        deltas.append(candidate_auc - reference_auc)
    if not deltas:
        raise RuntimeError("No valid bootstrap samples contained both classes")
    values = np.asarray(deltas)
    observed = roc_auc_score(labels, candidate_probabilities) - roc_auc_score(
        labels, reference_probabilities
    )
    return {
        "auc_delta": float(observed),
        "ci_95_low": float(np.quantile(values, 0.025)),
        "ci_95_high": float(np.quantile(values, 0.975)),
        "probability_candidate_superior": float((values > 0).mean()),
        "valid_bootstrap_samples": int(len(values)),
    }


def _move_inputs(inputs, device):
    if isinstance(inputs, dict):
        return {
            name: value.to(
                device,
                dtype=torch.float32 if value.is_floating_point() else value.dtype,
                non_blocking=True,
            )
            for name, value in inputs.items()
        }
    return inputs.to(device, non_blocking=True)


def predict(config_path, checkpoint_path, cache_path=None):
    config = load_config(str(config_path))
    seed_everything(config.get("data", {}).get("seed", 42))
    model = build_model(config)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    if cache_path:
        dataset = FeatureCacheDataset(Path(cache_path) / "test.pt")
        batch_size = 256
        workers = 0
    else:
        dataset_config = config["data"]["datasets"][0]
        dataset = DeepfakeDataset(
            dataset_config["path"],
            split="test",
            image_size=config["model"].get("image_size", 224),
            augmentation=False,
            manifest=dataset_config.get("manifest"),
        )
        batch_size = config.get("training", {}).get("batch_size", 32)
        workers = config.get("data", {}).get("num_workers", 8)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )
    labels = []
    probabilities = []
    mixed_precision = bool(config.get("training", {}).get("mixed_precision", True))
    with torch.inference_mode():
        for inputs, batch_labels in tqdm(loader, desc=Path(checkpoint_path).stem):
            inputs = _move_inputs(inputs, device)
            with torch.autocast(
                device.type,
                enabled=device.type == "cuda" and mixed_precision,
            ):
                if isinstance(inputs, dict):
                    logits = model.forward_from_features(**inputs)
                else:
                    logits = model(inputs)
            probabilities.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy())
            labels.append(batch_labels.numpy())
    result = np.concatenate(labels), np.concatenate(probabilities)
    del model, loader, dataset
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def _per_method_metrics(labels, probabilities, methods):
    result = {"overall": binary_metrics(labels, probabilities)}
    methods = np.asarray(methods)
    for method in sorted(set(methods) - {"original"}):
        mask = (methods == "original") | (methods == method)
        result[method] = binary_metrics(labels[mask], probabilities[mask])
    return result


def aggregate_predictions(labels, probabilities, units, methods, groups):
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    units = np.asarray(units)
    methods = np.asarray(methods)
    groups = np.asarray(groups)
    if not (
        len(labels) == len(probabilities) == len(units) == len(methods) == len(groups)
    ):
        raise ValueError("Prediction metadata arrays must have equal lengths")

    aggregated = []
    for unit in dict.fromkeys(units.tolist()):
        indices = np.flatnonzero(units == unit)
        unit_labels = np.unique(labels[indices])
        unit_methods = np.unique(methods[indices])
        unit_groups = np.unique(groups[indices])
        if len(unit_labels) != 1 or len(unit_methods) != 1 or len(unit_groups) != 1:
            raise ValueError(f"Inconsistent metadata for aggregation unit: {unit}")
        aggregated.append((
            unit_labels[0],
            probabilities[indices].mean(),
            unit_methods[0],
            unit_groups[0],
        ))
    return tuple(np.asarray(values) for values in zip(*aggregated))


def run_evaluation(
    baseline_config,
    baseline_checkpoint,
    global_config,
    global_checkpoint,
    spatial_config,
    spatial_checkpoint,
    cache_path,
    output_dir,
    bootstrap_samples=1000,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = Path(cache_path) / "test_metadata.csv"
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as handle:
        metadata = list(csv.DictReader(handle))
    expected_labels = np.asarray([int(row["label"]) for row in metadata])
    methods = np.asarray([row["method"] for row in metadata])
    groups = np.asarray([row["group_id"] for row in metadata])
    source_videos = np.asarray([row["source_video"] for row in metadata])

    spatial_uses_cache = bool(
        load_config(str(spatial_config)).get("data", {}).get("feature_cache")
    )
    specifications = {
        "baseline": (baseline_config, baseline_checkpoint, None),
        "global_qicnn": (global_config, global_checkpoint, None),
        "spatial_frequency_qicnn": (
            spatial_config,
            spatial_checkpoint,
            cache_path if spatial_uses_cache else None,
        ),
    }
    predictions = {}
    video_predictions = {}
    report = {
        "protocol": {
            "frame_probability_aggregation": "mean by source_video",
            "bootstrap_unit": "identity-connected group_id",
            "bootstrap_samples": int(bootstrap_samples),
        },
        "models": {},
        "comparisons": {"frame_level": {}, "video_level": {}},
    }
    for name, (config, checkpoint, model_cache) in specifications.items():
        labels, probabilities = predict(config, checkpoint, model_cache)
        if not np.array_equal(labels, expected_labels):
            raise RuntimeError(f"Label order mismatch while evaluating {name}")
        predictions[name] = probabilities
        video_labels, video_probabilities, video_methods, video_groups = aggregate_predictions(
            labels, probabilities, source_videos, methods, groups
        )
        video_predictions[name] = video_probabilities
        report["models"][name] = {
            "checkpoint": str(checkpoint),
            "config": str(config),
            # Fail-closed: an unstamped report cannot be traced to weights and
            # must never reach a manuscript table.
            "provenance": checkpoint_provenance(checkpoint),
            "frame_level": _per_method_metrics(labels, probabilities, methods),
            "video_level": _per_method_metrics(
                video_labels, video_probabilities, video_methods
            ),
        }

    reference = predictions["baseline"]
    for name in ("global_qicnn", "spatial_frequency_qicnn"):
        report["comparisons"]["frame_level"][f"{name}_vs_baseline"] = paired_group_bootstrap_auc(
            expected_labels,
            predictions[name],
            reference,
            groups,
            samples=bootstrap_samples,
        )
    report["comparisons"]["frame_level"]["spatial_frequency_vs_global"] = paired_group_bootstrap_auc(
        expected_labels,
        predictions["spatial_frequency_qicnn"],
        predictions["global_qicnn"],
        groups,
        samples=bootstrap_samples,
    )
    video_reference = video_predictions["baseline"]
    for name in ("global_qicnn", "spatial_frequency_qicnn"):
        report["comparisons"]["video_level"][f"{name}_vs_baseline"] = paired_group_bootstrap_auc(
            video_labels,
            video_predictions[name],
            video_reference,
            video_groups,
            samples=bootstrap_samples,
        )
    report["comparisons"]["video_level"]["spatial_frequency_vs_global"] = paired_group_bootstrap_auc(
        video_labels,
        video_predictions["spatial_frequency_qicnn"],
        video_predictions["global_qicnn"],
        video_groups,
        samples=bootstrap_samples,
    )

    with (output_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = list(metadata[0].keys()) + [f"prob_fake_{name}" for name in predictions]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, row in enumerate(metadata):
            output = dict(row)
            for name, probabilities in predictions.items():
                output[f"prob_fake_{name}"] = f"{probabilities[index]:.8f}"
            writer.writerow(output)
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=True), encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate Phase 1 FF++ study")
    parser.add_argument("--baseline-config", default="configs/baseline.yaml")
    parser.add_argument("--baseline-checkpoint", default="checkpoints/baseline/baseline_best.pt")
    parser.add_argument("--global-config", default="configs/quantum_tuned.yaml")
    parser.add_argument("--global-checkpoint", default="checkpoints/quantum_tuned/qicnn_tuned_best.pt")
    parser.add_argument("--spatial-config", default="configs/spatial_frequency_tuned.yaml")
    parser.add_argument(
        "--spatial-checkpoint",
        # Was checkpoints/spatial_frequency/qicnn_spatial_frequency_best.pt, a
        # superseded TWO-expert model (72 circuit params/expert, 40 observables).
        # That default produced the defective Protocol A row.
        default="checkpoints/spatial_frequency_4expert_tuned/qicnn_4expert_tuned_best.pt",
    )
    parser.add_argument("--cache", default="data/cache_resnet18_detail")
    parser.add_argument("--output", default="results/phase1")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    args = parser.parse_args()
    report = run_evaluation(
        args.baseline_config,
        args.baseline_checkpoint,
        args.global_config,
        args.global_checkpoint,
        args.spatial_config,
        args.spatial_checkpoint,
        args.cache,
        args.output,
        args.bootstrap_samples,
    )
    print(json.dumps(report, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
