"""Leakage-safe manifest construction and auditing for FaceForensics++."""

import csv
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence

CORE_METHODS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
VIDEO_FIELDS = (
    "source_video",
    "label",
    "method",
    "video_id",
    "group_id",
    "split",
    "frame_count",
)
FRAME_FIELDS = (
    "image_path",
    "label",
    "split",
    "method",
    "video_id",
    "group_id",
    "frame_index",
    "source_video",
    "face_score",
)
_PAIR_PATTERN = re.compile(r"^(\d{3})_(\d{3})$")
_ORIGINAL_PATTERN = re.compile(r"^\d{3}$")


class _DisjointSet:
    def __init__(self):
        self.parent = {}

    def add(self, item: str):
        self.parent.setdefault(item, item)

    def find(self, item: str) -> str:
        self.add(item)
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left: str, right: str):
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root

    def components(self):
        result = defaultdict(list)
        for item in self.parent:
            result[self.find(item)].append(item)
        return [sorted(items) for items in result.values()]


def _validate_splits(splits: Sequence[float]):
    if len(splits) != 3 or any(value < 0 for value in splits):
        raise ValueError("splits must be three non-negative values")
    if abs(sum(splits) - 1.0) > 1e-6:
        raise ValueError("splits must sum to 1.0")


def _metadata_frame_counts(root: Path) -> dict[str, int]:
    metadata = root / "csv" / "FF++_Metadata.csv"
    if not metadata.exists():
        return {}
    with metadata.open("r", encoding="utf-8-sig", newline="") as handle:
        return {
            Path(row["File Path"]).as_posix(): int(row["Frame Count"])
            for row in csv.DictReader(handle)
        }


def _external_group(method: str, video_id: str) -> str:
    pair = video_id.split("__", 1)[0]
    identities = pair.split("_")
    if len(identities) >= 2:
        pair = "-".join(sorted(identities[:2]))
    return f"{method}:{pair}"


def _assign_group_splits(group_ids: Iterable[str], splits: Sequence[float], seed: int):
    groups = sorted(set(group_ids))
    random.Random(seed).shuffle(groups)
    train_end = round(len(groups) * splits[0])
    val_end = train_end + round(len(groups) * splits[1])
    return {
        group: "train" if index < train_end else "val" if index < val_end else "test"
        for index, group in enumerate(groups)
    }


def build_video_manifest(
    source_root,
    methods: Sequence[str] = CORE_METHODS,
    splits: Sequence[float] = (0.7, 0.15, 0.15),
    seed: int = 42,
) -> list[dict[str, str]]:
    """Build video rows while keeping every connected source identity in one split."""
    root = Path(source_root)
    _validate_splits(splits)
    original_dir = root / "original"
    if not original_dir.exists():
        raise FileNotFoundError(f"Missing originals directory: {original_dir}")
    for method in methods:
        if not (root / method).exists():
            raise FileNotFoundError(f"Missing manipulation directory: {root / method}")

    originals = sorted(original_dir.glob("*.mp4"))
    manipulation_files = {
        method: sorted((root / method).glob("*.mp4")) for method in methods
    }
    if not originals:
        raise RuntimeError(f"No original MP4 files found under {original_dir}")

    identities = _DisjointSet()
    for path in originals:
        if _ORIGINAL_PATTERN.fullmatch(path.stem):
            identities.add(path.stem)
    for files in manipulation_files.values():
        for path in files:
            match = _PAIR_PATTERN.fullmatch(path.stem)
            if match:
                identities.union(match.group(1), match.group(2))

    identity_groups = {}
    for component in identities.components():
        group_id = "core:" + "-".join(component)
        for identity in component:
            identity_groups[identity] = group_id

    frame_counts = _metadata_frame_counts(root)
    rows = []
    for path in originals:
        if path.stem not in identity_groups:
            raise ValueError(f"Original filename is not a three-digit identity: {path.name}")
        relative = path.relative_to(root).as_posix()
        rows.append({
            "source_video": relative,
            "label": "0",
            "method": "original",
            "video_id": path.stem,
            "group_id": identity_groups[path.stem],
            "frame_count": str(frame_counts.get(relative, 0)),
        })

    for method, files in manipulation_files.items():
        for path in files:
            relative = path.relative_to(root).as_posix()
            match = _PAIR_PATTERN.fullmatch(path.stem)
            if match:
                left_group = identity_groups[match.group(1)]
                right_group = identity_groups[match.group(2)]
                if left_group != right_group:
                    raise RuntimeError(f"Paired identities were not unioned: {path.name}")
                group_id = left_group
            else:
                group_id = _external_group(method, path.stem)
            rows.append({
                "source_video": relative,
                "label": "1",
                "method": method,
                "video_id": path.stem,
                "group_id": group_id,
                "frame_count": str(frame_counts.get(relative, 0)),
            })

    group_splits = _assign_group_splits(
        (row["group_id"] for row in rows), splits=splits, seed=seed
    )
    for row in rows:
        row["split"] = group_splits[row["group_id"]]
    rows.sort(key=lambda row: (row["method"], row["video_id"]))
    return [{field: row[field] for field in VIDEO_FIELDS} for row in rows]


def write_manifest(path, rows: Sequence[dict], fieldnames: Sequence[str]):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    for attempt in range(8):
        try:
            temporary.replace(destination)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.05 * (2 ** attempt))


def read_manifest(path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def audit_frame_manifest(
    manifest_path,
    require_images: bool = True,
    check_identity_leakage: bool = True,
) -> dict:
    path = Path(manifest_path)
    rows = read_manifest(path)
    group_splits = defaultdict(set)
    identity_splits = defaultdict(set)
    image_counts = Counter()
    split_counts = Counter()
    method_counts = Counter()
    missing_images = []

    for row in rows:
        group_splits[row["group_id"]].add(row["split"])
        match = _PAIR_PATTERN.fullmatch(row["video_id"])
        identities = match.groups() if match else (row["video_id"],)
        if check_identity_leakage and row["method"] != "DeepFakeDetection":
            for identity in identities:
                identity_splits[identity].add(row["split"])
        image_counts[row["image_path"]] += 1
        split_counts[row["split"]] += 1
        method_counts[f'{row["split"]}/{row["method"]}'] += 1
        image_path = Path(row["image_path"])
        if not image_path.is_absolute():
            image_path = path.parent / image_path
        if require_images and not image_path.exists():
            missing_images.append(row["image_path"])

    leaked_groups = sorted(group for group, values in group_splits.items() if len(values) > 1)
    leaked_identities = sorted(
        identity for identity, values in identity_splits.items() if len(values) > 1
    )
    duplicate_images = sorted(image for image, count in image_counts.items() if count > 1)
    valid = bool(rows) and not (
        leaked_groups or leaked_identities or duplicate_images or missing_images
    )
    return {
        "valid": valid,
        "rows": len(rows),
        "split_counts": dict(sorted(split_counts.items())),
        "method_counts": dict(sorted(method_counts.items())),
        "leaked_groups": leaked_groups,
        "leaked_identities": leaked_identities,
        "duplicate_images": duplicate_images,
        "missing_images": missing_images,
    }


def write_audit(path, report: dict):
    Path(path).write_text(json.dumps(report, indent=2), encoding="utf-8")
