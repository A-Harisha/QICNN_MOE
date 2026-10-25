"""Re-extract the Celeb-DF test split at higher frame density.

Why
---
Celeb-DF was preprocessed at 4 frames per video; FF++-unseen at 20. Protocol B
therefore scores each video by averaging just 4 frame probabilities, so a large
share of its video-level variance is sampling noise rather than model error --
and the two protocols are not comparable on equal terms. The frame budget is an
extraction-time constant, not a property of the data, so this is fixable without
touching the model.

Only the *test* split is densified, and only for the generators actually scored.
Training frames are left alone: at 54k source videos the training set is already
frame-rich in aggregate, and re-extracting it would cost hours for no expected
gain.

The video manifest is read from the existing aligned directory rather than
rebuilt from the source tree, which guarantees the split assignment is byte-for-
byte the one the models were trained against.

Usage:
    python src/data/densify_celebdf_test.py \
        --source ../dataset/Celeb-DF-v3 \
        --existing data/celebdf_v3_aligned \
        --output data/celebdf_v3_dense_test \
        --frames-per-video 20
"""

import argparse
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.preprocess_ffpp import preprocess_video_manifest

# Protocol B scores Celeb-DF-v2 against the two real pools. The other FaceSwap
# generators are included so the per-generator breakdown can be produced from
# the same dense extraction without a second pass.
DEFAULT_METHOD_PREFIXES = ("Celeb-real", "YouTube-real", "FaceSwap/")


def parse_args():
    parser = argparse.ArgumentParser(description="Densify the Celeb-DF test split")
    parser.add_argument("--source", required=True,
                        help="root of the raw Celeb-DF-v3 video tree")
    parser.add_argument("--existing", default="data/celebdf_v3_aligned",
                        help="aligned dir whose video_manifest.csv defines the splits")
    parser.add_argument("--output", default="data/celebdf_v3_dense_test")
    parser.add_argument("--detector-model",
                        default="models/face_detection_yunet_2023mar.onnx")
    parser.add_argument("--frames-per-video", type=int, default=20)
    parser.add_argument("--output-size", type=int, default=224)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--score-threshold", type=float, default=0.8)
    parser.add_argument("--max-detection-size", type=int, default=320)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--minimum-success-rate", type=float, default=0.90)
    parser.add_argument("--method-prefixes", nargs="+", default=list(DEFAULT_METHOD_PREFIXES))
    parser.add_argument("--splits", nargs="+", default=["test"])
    parser.add_argument("--max-videos", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    return parser.parse_args()


def select_rows(existing_root: Path, splits, method_prefixes):
    manifest = Path(existing_root) / "video_manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError(f"Missing video manifest: {manifest}")
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected = [
        row for row in rows
        if row["split"] in splits
        and any(row["method"].startswith(prefix) for prefix in method_prefixes)
    ]
    if not selected:
        raise RuntimeError(
            f"No videos matched splits={splits} prefixes={method_prefixes} in {manifest}"
        )
    return selected


def main():
    args = parse_args()
    rows = select_rows(Path(args.existing), set(args.splits), tuple(args.method_prefixes))

    by_method: dict = {}
    for row in rows:
        by_method[row["method"]] = by_method.get(row["method"], 0) + 1
    print(f"Selected {len(rows)} videos for dense re-extraction "
          f"at {args.frames_per_video} frames/video "
          f"(~{len(rows) * args.frames_per_video} frames):")
    for method in sorted(by_method):
        print(f"  {method:<32} {by_method[method]:>5}")

    report = preprocess_video_manifest(
        video_rows=rows,
        source_root=args.source,
        output_root=args.output,
        detector_model=args.detector_model,
        frames_per_video=args.frames_per_video,
        output_size=args.output_size,
        workers=args.workers,
        score_threshold=args.score_threshold,
        max_detection_size=args.max_detection_size,
        jpeg_quality=args.jpeg_quality,
        minimum_success_rate=args.minimum_success_rate,
        max_videos=args.max_videos,
        overwrite=args.overwrite,
        backend=args.backend,
    )
    print(report)
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
