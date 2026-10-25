"""Cache frozen spatial-frequency backbone descriptors."""

import argparse
import csv
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.dataset import DeepfakeDataset
from train import build_model
from train_sequence import load_shared_weights
from utils.config import load_config
from utils.reproducibility import seed_everything


def cache_split(model, dataset, split: str, output_dir: Path, batch_size: int, workers: int):
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )
    global_features = []
    tokens = []
    labels = []
    with torch.inference_mode():
        for images, batch_labels in tqdm(loader, desc=f"Caching {split}"):
            images = images.cuda(non_blocking=True)
            with torch.autocast("cuda"):
                batch_global, batch_tokens = model.extract_backbone_features(images)
            global_features.append(batch_global.cpu().half())
            tokens.append(batch_tokens.cpu().half())
            labels.append(batch_labels.cpu())
    torch.save(
        {
            "global_features": torch.cat(global_features),
            "tokens": torch.cat(tokens),
            "labels": torch.cat(labels),
        },
        output_dir / f"{split}.pt",
    )

    manifest_path = dataset.root / "manifest.csv"
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == split]
    with (output_dir / f"{split}_metadata.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Cache frozen QICNN backbone descriptors")
    parser.add_argument("--config", default="configs/spatial_frequency.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/baseline/baseline_best.pt")
    parser.add_argument("--output", default="data/cache_resnet18_detail")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to build the feature cache")
    config = load_config(args.config)
    seed_everything(config.get("data", {}).get("seed", 42))
    model = build_model(config).cuda().eval()
    load_shared_weights(model, args.checkpoint)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_config = config["data"]["datasets"][0]
    for split in args.splits:
        dataset = DeepfakeDataset(
            dataset_config["path"],
            split=split,
            image_size=config["model"].get("image_size", 224),
            augmentation=False,
            manifest=dataset_config.get("manifest"),
        )
        cache_split(model, dataset, split, output_dir, args.batch_size, args.workers)


if __name__ == "__main__":
    main()
