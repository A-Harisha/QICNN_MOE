"""Manifest construction for Celeb-DF-v3 videos."""

import random
from collections import defaultdict
from pathlib import Path

from data.ffpp_manifest import VIDEO_FIELDS


def _label_and_method(relative_path: Path) -> tuple[str, str]:
    parts = relative_path.parts
    if parts[0] == "Celeb-synthesis":
        if len(parts) < 3:
            raise ValueError(f"Unexpected Celeb-DF synthesis path: {relative_path}")
        return "1", Path(*parts[1:-1]).as_posix()
    if parts[0] in {"Celeb-real", "YouTube-real"}:
        return "0", parts[0]
    raise ValueError(f"Unexpected Celeb-DF video path: {relative_path}")


def _read_test_list(root: Path, test_list: Path) -> dict[str, str]:
    if not test_list.exists():
        raise FileNotFoundError(f"Celeb-DF test list does not exist: {test_list}")
    entries = {}
    for line_number, line in enumerate(test_list.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or parts[0] not in {"0", "1"}:
            raise ValueError(f"Invalid Celeb-DF test-list row {line_number}: {line!r}")
        relative = Path(parts[1].replace("\\", "/")).as_posix()
        if relative in entries:
            raise ValueError(f"Duplicate Celeb-DF test-list video: {relative}")
        entries[relative] = "0" if parts[0] == "1" else "1"

    missing = sorted(relative for relative in entries if not (root / relative).exists())
    if missing:
        preview = ", ".join(missing[:5])
        raise FileNotFoundError(
            f"{len(missing)} Celeb-DF test-list videos are missing under {root}: {preview}"
        )
    return entries


def build_video_manifest(
    source_root,
    validation_fraction: float = 0.15,
    seed: int = 42,
    test_list: str = "List_of_testing_videos.txt",
) -> list[dict[str, str]]:
    """Build a deterministic manifest while retaining Celeb-DF's official test split."""
    root = Path(source_root)
    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in [0, 1)")
    required_dirs = (root / "Celeb-real", root / "YouTube-real", root / "Celeb-synthesis")
    missing_dirs = [str(path) for path in required_dirs if not path.exists()]
    if missing_dirs:
        raise FileNotFoundError(f"Missing Celeb-DF directories: {missing_dirs}")

    test_entries = _read_test_list(root, root / test_list)
    rows = []
    discovered = set()
    for directory in required_dirs:
        for video_path in sorted(directory.rglob("*.mp4")):
            relative = video_path.relative_to(root)
            relative_key = relative.as_posix()
            label, method = _label_and_method(relative)
            expected_label = test_entries.get(relative_key)
            if expected_label is not None and expected_label != label:
                raise ValueError(
                    f"Celeb-DF test-list label disagrees with directory for {relative_key}"
                )
            discovered.add(relative_key)
            rows.append({
                "source_video": relative_key,
                "label": label,
                "method": method,
                "video_id": video_path.stem,
                "group_id": f"celebdf:{relative_key}",
                "split": "test" if expected_label is not None else "",
                "frame_count": "0",
            })

    unlisted = sorted(set(test_entries) - discovered)
    if unlisted:
        preview = ", ".join(unlisted[:5])
        raise FileNotFoundError(
            f"{len(unlisted)} Celeb-DF test-list videos are missing from discovery: {preview}"
        )
    if not rows:
        raise RuntimeError(f"No Celeb-DF MP4 files found under {root}")

    strata = defaultdict(list)
    for row in rows:
        if row["split"] != "test":
            strata[(row["label"], row["method"])].append(row)
    for stratum, stratum_rows in sorted(strata.items()):
        random.Random(f"{seed}:{stratum[0]}:{stratum[1]}").shuffle(stratum_rows)
        validation_count = round(len(stratum_rows) * validation_fraction)
        for index, row in enumerate(stratum_rows):
            row["split"] = "val" if index < validation_count else "train"

    rows.sort(key=lambda row: (row["method"], row["video_id"], row["source_video"]))
    return [{field: row[field] for field in VIDEO_FIELDS} for row in rows]