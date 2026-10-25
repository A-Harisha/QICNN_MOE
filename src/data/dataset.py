"""
Dataset and dataloader utilities for deepfake detection.

Expected directory layout per dataset root:
    root/
      real/   *.jpg ...
      fake/   *.jpg ...

Frames extracted from the same source video must share a filename prefix
(everything before the last underscore, e.g. "042_0137.jpg" -> "042").
Splits are assigned per source group via a stable hash so frames of one
video never leak across train/val/test.
"""

import csv
import hashlib
import random
from pathlib import Path
from typing import List, Sequence, Tuple, Union

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _jpeg_compression(p: float):
    # albumentations renamed the quality arguments across major versions
    try:
        return A.ImageCompression(quality_range=(30, 90), p=p)
    except TypeError:
        return A.ImageCompression(quality_lower=30, quality_upper=90, p=p)


def get_train_transforms(image_size: int = 224, augmentation: bool = True) -> A.Compose:
    if augmentation:
        ops = [
            A.RandomResizedCrop(
                size=(image_size, image_size),
                scale=(0.85, 1.0),
                ratio=(0.95, 1.05),
                area_for_downscale="image",
                p=0.5,
            ),
            A.HorizontalFlip(p=0.5),
            _jpeg_compression(p=0.3),
            A.Downscale(
                scale_range=(0.5, 0.9),
                interpolation_pair={"downscale": cv2.INTER_AREA, "upscale": cv2.INTER_LINEAR},
                p=0.25,
            ),
            A.GaussianBlur(blur_limit=(3, 7), p=0.2),
            A.GaussNoise(std_range=(0.01, 0.05), p=0.2),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.3),
        ]
    else:
        ops = [A.Resize(image_size, image_size)]
    ops += [A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]
    return A.Compose(ops)


def get_val_transforms(image_size: int = 224) -> A.Compose:
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def _group_key(path: Path) -> str:
    stem = path.stem
    return stem.rsplit("_", 1)[0] if "_" in stem else stem


def _split_of(key: str, splits: Sequence[float]) -> str:
    frac = int(hashlib.md5(key.encode()).hexdigest(), 16) % 10_000 / 10_000
    train, val = splits[0], splits[1]
    if frac < train:
        return "train"
    if frac < train + val:
        return "val"
    return "test"


class DeepfakeDataset(Dataset):
    """Binary real/fake image dataset with leakage-safe hash splits."""

    def __init__(
        self,
        root: Union[str, Path],
        split: str = "train",
        image_size: int = 224,
        splits: Sequence[float] = (0.7, 0.15, 0.15),
        augmentation: bool = True,
        transform: A.Compose = None,
        manifest: Union[str, Path] = None,
    ):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"Dataset root does not exist: {self.root}")
        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split: {split}")

        samples: List[Tuple[Path, int]] = []
        methods: List[str] = []
        if manifest is not None:
            manifest_path = Path(manifest)
            if not manifest_path.is_absolute():
                manifest_path = self.root / manifest_path
            if not manifest_path.exists():
                raise FileNotFoundError(f"Frame manifest does not exist: {manifest_path}")
            with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    if row["split"] != split:
                        continue
                    image_path = Path(row["image_path"])
                    if not image_path.is_absolute():
                        image_path = manifest_path.parent / image_path
                    samples.append((image_path, int(row["label"])))
                    methods.append(row.get("method", ""))
        else:
            for label, sub in ((0, "real"), (1, "fake")):
                folder = self.root / sub
                if not folder.exists():
                    raise FileNotFoundError(f"Expected class folder missing: {folder}")
                for p in sorted(folder.rglob("*")):
                    if p.suffix.lower() in _EXTENSIONS and _split_of(f"{sub}/{_group_key(p)}", splits) == split:
                        samples.append((p, label))
                        methods.append(sub)
        if not samples:
            raise RuntimeError(f"No images found for split '{split}' under {self.root}")

        self.split = split
        self.samples = samples
        self.labels = [label for _, label in samples]
        # Generator identity per frame; drives the method-balanced sampler so no
        # single manipulation dominates a batch and gets memorised.
        self.methods = methods
        if transform is not None:
            self.transform = transform
        elif split == "train":
            self.transform = get_train_transforms(image_size, augmentation)
        else:
            self.transform = get_val_transforms(image_size)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Cannot read image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        tensor = self.transform(image=img)["image"]
        return tensor, torch.tensor(label, dtype=torch.long)


class SelfBlendDataset(Dataset):
    """Pseudo-fakes manufactured from real frames alone.

    Every real frame yields exactly two samples -- the untouched frame (label 0)
    and a self-blended copy of it (label 1) -- so the dataset is balanced by
    construction and needs no class re-weighting. Because no generator output is
    ever read, nothing here can teach the network a generator-specific
    fingerprint; the only learnable cue is the blending boundary.

    Train split only. Validation and test must keep real fakes, otherwise the
    reported metric stops measuring the task we actually care about.
    """

    def __init__(
        self,
        root: Union[str, Path],
        split: str = "train",
        image_size: int = 224,
        splits: Sequence[float] = (0.7, 0.15, 0.15),
        augmentation: bool = True,
        manifest: Union[str, Path] = None,
        blender: "SelfBlender" = None,
        tag: str = None,
    ):
        from data.self_blend import SelfBlender  # local: keeps cv2 cost off import

        base = DeepfakeDataset(
            root, split=split, image_size=image_size, splits=splits,
            augmentation=augmentation, manifest=manifest,
        )
        self.real_samples = [path for path, label in base.samples if label == 0]
        if not self.real_samples:
            raise RuntimeError(f"No real frames for split '{split}' under {root}")
        self.split = split
        self.blender = blender if blender is not None else SelfBlender()
        self.transform = get_train_transforms(image_size, augmentation)
        # Interleaved so a contiguous slice of indices is still class-balanced.
        self.labels = [index % 2 for index in range(2 * len(self.real_samples))]
        # Tagged per source corpus. Pooling every corpus under one "self_blend"
        # label would let the larger one dominate purely by frame count (FF++
        # has 5.8x Celeb-DF's real frames), which is exactly the imbalance that
        # made the first run learn an FF++-specific blending signature.
        self.tag = tag or Path(root).name
        blend_method = f"self_blend:{self.tag}"
        real_method = f"real:{self.tag}"
        self.methods = [
            blend_method if index % 2 else real_method
            for index in range(2 * len(self.real_samples))
        ]

    def __len__(self) -> int:
        return 2 * len(self.real_samples)

    def __getitem__(self, idx: int):
        path = self.real_samples[idx // 2]
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Cannot read image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        label = idx % 2
        if label == 1:
            rng = np.random.default_rng((torch.initial_seed() + idx) % (2 ** 32))
            img = self.blender(img, rng)
        tensor = self.transform(image=img)["image"]
        return tensor, torch.tensor(label, dtype=torch.long)


def _seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_dataloader(
    datasets: Union[Dataset, Sequence[Dataset]],
    batch_size: int = 32,
    num_workers: int = 4,
    balanced: bool = True,
    balance_datasets: bool = False,
    balance_methods: bool = False,
    method_weights: dict = None,
    samples_per_epoch: int = None,
    pin_memory: bool = True,
    shuffle: bool = False,
    seed: int = 42,
) -> DataLoader:
    if isinstance(datasets, Dataset):
        datasets = [datasets]
    labels: List[int] = []
    for ds in datasets:
        labels.extend(ds.labels)
    dataset = ConcatDataset(datasets) if len(datasets) > 1 else datasets[0]

    generator = torch.Generator().manual_seed(seed)
    sampler = None
    if balanced:
        if balance_methods:
            # Equalise every (class, generator) cell rather than only the class.
            # Without this, FF++ contributes four fake methods against a single
            # real pool and the network can score well by memorising the four
            # generator fingerprints -- exactly the failure mode that does not
            # survive a cross-dataset transfer.
            cells: List[Tuple[int, str]] = []
            for ds in datasets:
                ds_methods = getattr(ds, "methods", None) or [""] * len(ds.labels)
                cells.extend(zip(ds.labels, ds_methods))
            counts: dict = {}
            for cell in cells:
                counts[cell] = counts.get(cell, 0) + 1
            methods_per_class: dict = {}
            for label, method in counts:
                methods_per_class[label] = methods_per_class.get(label, 0) + 1
            n_classes = len(methods_per_class)
            weights = [
                1.0 / (n_classes * methods_per_class[label] * counts[(label, method)])
                for label, method in cells
            ]
            if method_weights:
                # Deliberate re-weighting on top of the equalised cells, e.g. to
                # give self-blended pseudo-fakes half of the fake class mass
                # instead of the 1/k an equal split would hand them.
                weights = [
                    weight * float(method_weights.get(method, 1.0))
                    for weight, (_, method) in zip(weights, cells)
                ]
                # Re-normalise within each class, so boosting one generator
                # redistributes mass among its own class rather than tilting the
                # real/fake ratio as a side effect.
                class_mass: dict = {}
                for weight, (label, _) in zip(weights, cells):
                    class_mass[label] = class_mass.get(label, 0.0) + weight
                weights = [
                    weight / (n_classes * class_mass[label])
                    for weight, (label, _) in zip(weights, cells)
                ]
        elif balance_datasets:
            weights = []
            for ds in datasets:
                counts = np.bincount(ds.labels, minlength=2).astype(np.float64)
                present_classes = np.count_nonzero(counts)
                weights.extend(
                    1.0 / (present_classes * counts[label]) for label in ds.labels
                )
        else:
            counts = np.bincount(labels, minlength=2).astype(np.float64)
            weights = [1.0 / counts[label] for label in labels]
        num_samples = samples_per_epoch if samples_per_epoch is not None else len(labels)
        if num_samples <= 0:
            raise ValueError("samples_per_epoch must be positive")
        sampler = WeightedRandomSampler(
            weights, num_samples=num_samples, replacement=True, generator=generator
        )
        shuffle = False

    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_seed_worker,
        generator=generator,
        persistent_workers=num_workers > 0,
    )
