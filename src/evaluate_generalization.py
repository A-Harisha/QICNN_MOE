"""Evaluate joint FF++/Celeb-DF checkpoints on unseen manipulation methods.

The joint models were trained on the four FF++ core methods and every
Celeb-DF-v3 generator. FaceShifter and DeepFakeDetection were never
preprocessed into that training manifest, so they provide a held-out
generalisation target without downloading a new corpus.

FaceShifter reuses the FF++ source identities, so any video whose identity
appeared in the FF++ train or val split is dropped before scoring; otherwise
the result measures memorisation rather than generalisation. DeepFakeDetection
uses separate paid actors and is disjoint from FF++ by construction.

Usage:
    python src/evaluate_generalization.py \
        --model baseline configs/baseline_ffpp_celebdf.yaml \
            checkpoints/baseline_ffpp_celebdf/baseline_ffpp_celebdf_best.pt \
        --model spatial_frequency_qicnn configs/spatial_frequency_ffpp_celebdf.yaml \
            checkpoints/spatial_frequency_ffpp_celebdf/qicnn_4expert_ffpp_celebdf_best.pt
"""

import argparse
import csv
import gc
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from data.dataset import DeepfakeDataset
from evaluate_study import (
    _move_inputs,
    aggregate_predictions,
    binary_metrics,
    paired_group_bootstrap_auc,
)
from train import build_model
from utils.config import load_config
from utils.identity import describe_checkpoint
from utils.reproducibility import seed_everything

_PAIR_PATTERN = re.compile(r"^(\d{3})_(\d{3})$")
_ORIGINAL_PATTERN = re.compile(r"^\d{3}$")


def _identities(video_id: str) -> tuple[str, ...]:
    """FF++ identities referenced by a video id, empty for external actors."""
    match = _PAIR_PATTERN.fullmatch(video_id)
    if match:
        return match.groups()
    if _ORIGINAL_PATTERN.fullmatch(video_id):
        return (video_id,)
    return ()


def per_fake_method_metrics(labels, probabilities, methods) -> dict:
    """Score every fake generator against the shared pool of real frames.

    ``evaluate_study._per_method_metrics`` assumes the real class is the FF++
    method named "original". Celeb-DF labels its reals "Celeb-real" and
    "YouTube-real", so the real pool is taken from the label instead.
    """
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    methods = np.asarray(methods)
    real = labels == 0
    result = {"overall": binary_metrics(labels, probabilities)}
    for method in sorted(set(methods[labels == 1].tolist())):
        mask = real | (methods == method)
        result[method] = binary_metrics(labels[mask], probabilities[mask])
    return result


def trained_identities(video_manifest_path) -> set[str]:
    """Identities the joint model saw during training or validation."""
    seen: set[str] = set()
    with Path(video_manifest_path).open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["split"] in ("train", "val"):
                seen.update(_identities(row["video_id"]))
    if not seen:
        raise RuntimeError(f"No train/val identities found in {video_manifest_path}")
    return seen


def load_eval_rows(dataset_root, manifest_name, seen: set[str], methods=None):
    """Manifest rows for the held-out evaluation, in dataset iteration order.

    ``methods`` restricts scoring to a subset of manipulation methods, which
    isolates a single generator (for example Celeb-DF-v2 inside the wider v3
    collection) without rebuilding the manifest.
    """
    manifest_path = Path(dataset_root) / manifest_name
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == "test"]
    if not rows:
        raise RuntimeError(f"No test rows in {manifest_path}")
    if methods:
        unknown = set(methods) - {row["method"] for row in rows}
        if unknown:
            raise ValueError(f"Methods absent from the test split: {sorted(unknown)}")
    keep = [
        index
        for index, row in enumerate(rows)
        if not (seen & set(_identities(row["video_id"])))
        and (not methods or row["method"] in methods)
    ]
    if not keep:
        raise RuntimeError("Every evaluation video overlaps the training identities")
    return rows, keep


def build_eval_dataset(dataset_root, manifest_name, image_size, rows, keep):
    dataset = DeepfakeDataset(
        dataset_root,
        split="test",
        image_size=image_size,
        augmentation=False,
        manifest=manifest_name,
    )
    if len(dataset.samples) != len(rows):
        raise RuntimeError(
            f"Manifest rows ({len(rows)}) do not align with dataset samples "
            f"({len(dataset.samples)}); refusing to filter by index"
        )
    dataset.samples = [dataset.samples[index] for index in keep]
    dataset.labels = [label for _, label in dataset.samples]
    expected = [int(rows[index]["label"]) for index in keep]
    if dataset.labels != expected:
        raise RuntimeError("Filtered labels do not match the manifest order")
    return dataset


def predict_dataset(config_path, checkpoint_path, dataset, tta: str = "none") -> np.ndarray:
    config = load_config(str(config_path))
    seed_everything(config.get("data", {}).get("seed", 42))
    model = build_model(config)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    workers = config.get("data", {}).get("num_workers", 8)
    loader = DataLoader(
        dataset,
        batch_size=config.get("training", {}).get("batch_size", 32),
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )
    mixed_precision = bool(config.get("training", {}).get("mixed_precision", True))
    if tta not in ("none", "hflip"):
        raise ValueError(f"Unsupported TTA mode: {tta!r}")
    probabilities = []
    with torch.inference_mode():
        for inputs, _ in tqdm(loader, desc=Path(checkpoint_path).stem):
            inputs = _move_inputs(inputs, device)
            views = [inputs]
            if tta == "hflip":
                # Horizontal mirroring is the only label-preserving view here:
                # face manipulation artefacts are not orientation-specific, and
                # crops/rescales would move the blend boundary off the frame.
                views.append(torch.flip(inputs, dims=[-1]))
            view_probabilities = []
            for view in views:
                with torch.autocast(
                    device.type, enabled=device.type == "cuda" and mixed_precision
                ):
                    logits = model(view)
                view_probabilities.append(torch.softmax(logits.float(), dim=1)[:, 1])
            probabilities.append(
                torch.stack(view_probabilities).mean(dim=0).cpu().numpy()
            )

    del model, loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(probabilities)


def run_generalization_evaluation(
    models,
    dataset_root,
    manifest_name,
    train_video_manifest,
    output_dir,
    reference,
    bootstrap_samples=1000,
    methods_filter=None,
    tta="none",
):
    seen = trained_identities(train_video_manifest)
    rows, keep = load_eval_rows(dataset_root, manifest_name, seen, methods_filter)
    metadata = [rows[index] for index in keep]

    labels = np.asarray([int(row["label"]) for row in metadata])
    methods = np.asarray([row["method"] for row in metadata])
    groups = np.asarray([row["group_id"] for row in metadata])
    source_videos = np.asarray([row["source_video"] for row in metadata])

    image_size = load_config(str(models[0][1]))["model"].get("image_size", 224)
    dataset = build_eval_dataset(dataset_root, manifest_name, image_size, rows, keep)

    dropped_identity = sum(
        1 for row in rows if seen & set(_identities(row["video_id"]))
    )
    dropped_method = sum(
        1
        for row in rows
        if methods_filter
        and row["method"] not in methods_filter
        and not (seen & set(_identities(row["video_id"])))
    )
    report = {
        "protocol": {
            "held_out_reason": "methods absent from the joint training manifest",
            "identity_filter": (
                "videos sharing an FF++ identity with the training or validation "
                "split are excluded"
            ),
            "frame_probability_aggregation": "mean by source_video",
            "test_time_augmentation": tta,
            "bootstrap_unit": "identity-connected group_id",
            "bootstrap_samples": int(bootstrap_samples),
            "train_video_manifest": str(train_video_manifest),
            "dataset_root": str(dataset_root),
            "methods_filter": sorted(methods_filter) if methods_filter else None,
        },
        "eval_set": {
            "manifest_test_frames": len(rows),
            "frames_dropped_identity_overlap": dropped_identity,
            "frames_dropped_method_filter": dropped_method,
            "frames_scored": len(keep),
            "videos_scored": int(len(set(source_videos.tolist()))),
            "real_frames": int((labels == 0).sum()),
            "fake_frames": int((labels == 1).sum()),
            "frames_by_method": {
                method: int((methods == method).sum())
                for method in sorted(set(methods.tolist()))
            },
        },
        "models": {},
        "comparisons": {"frame_level": {}, "video_level": {}},
    }

    predictions = {}
    video_predictions = {}
    video_labels = video_methods = video_groups = None
    for name, config_path, checkpoint_path in models:
        probabilities = predict_dataset(config_path, checkpoint_path, dataset, tta=tta)
        predictions[name] = probabilities
        (
            video_labels,
            video_probabilities,
            video_methods,
            video_groups,
        ) = aggregate_predictions(labels, probabilities, source_videos, methods, groups)
        video_predictions[name] = video_probabilities
        # Fingerprint the weights that produced these numbers, so a table in the
        # manuscript can always be traced back to an exact checkpoint.
        try:
            description = describe_checkpoint(checkpoint_path)
            provenance = {
                "weight_fingerprint": description["weight_fingerprint"],
                "architecture_fingerprint": description["architecture_fingerprint"],
                "epoch": description["epoch"],
                "best_val_auc": description["best_val_auc"],
                "identity": description.get("identity"),
                "inferred": description.get("inferred"),
            }
        except Exception as error:
            provenance = {"error": repr(error)}
        report["models"][name] = {
            "checkpoint": str(checkpoint_path),
            "config": str(config_path),
            "provenance": provenance,
            "frame_level": per_fake_method_metrics(labels, probabilities, methods),
            "video_level": per_fake_method_metrics(
                video_labels, video_probabilities, video_methods
            ),
        }

    if reference in predictions and len(predictions) > 1:
        for name in predictions:
            if name == reference:
                continue
            report["comparisons"]["frame_level"][f"{name}_vs_{reference}"] = (
                paired_group_bootstrap_auc(
                    labels,
                    predictions[name],
                    predictions[reference],
                    groups,
                    samples=bootstrap_samples,
                )
            )
            report["comparisons"]["video_level"][f"{name}_vs_{reference}"] = (
                paired_group_bootstrap_auc(
                    video_labels,
                    video_predictions[name],
                    video_predictions[reference],
                    video_groups,
                    samples=bootstrap_samples,
                )
            )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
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
    parser = argparse.ArgumentParser(
        description="Evaluate checkpoints on unseen manipulation methods"
    )
    parser.add_argument(
        "--model",
        action="append",
        nargs=3,
        metavar=("NAME", "CONFIG", "CHECKPOINT"),
        required=True,
        help="repeatable: display name, config path, checkpoint path",
    )
    parser.add_argument("--dataset-root", default="data/ffpp_unseen_aligned")
    parser.add_argument("--manifest", default="manifest.csv")
    parser.add_argument(
        "--train-video-manifest", default="data/ffpp_c23_aligned/video_manifest.csv"
    )
    parser.add_argument("--output", default="results/generalization_unseen_ffpp")
    parser.add_argument("--reference", default="baseline")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument(
        "--methods",
        nargs="+",
        help="restrict scoring to these manifest methods (reals included)",
    )
    parser.add_argument(
        "--tta",
        choices=("none", "hflip"),
        default="none",
        help="average predictions over test-time views (doubles inference cost)",
    )
    args = parser.parse_args()

    report = run_generalization_evaluation(
        args.model,
        args.dataset_root,
        args.manifest,
        args.train_video_manifest,
        args.output,
        args.reference,
        args.bootstrap_samples,
        set(args.methods) if args.methods else None,
        tta=args.tta,
    )
    print(json.dumps(report, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
