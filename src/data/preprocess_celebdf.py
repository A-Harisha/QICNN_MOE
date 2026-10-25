"""Extract aligned face frames from Celeb-DF-v3 videos."""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.celebdf_manifest import build_video_manifest
from data.preprocess_ffpp import preprocess_video_manifest


def parse_args():
    parser = argparse.ArgumentParser(description="Extract aligned Celeb-DF-v3 face frames")
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", default="data/celebdf_v3_aligned")
    parser.add_argument("--detector-model", default="models/face_detection_yunet_2023mar.onnx")
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frames-per-video", type=int, default=4)
    parser.add_argument("--output-size", type=int, default=224)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--score-threshold", type=float, default=0.8)
    parser.add_argument("--max-detection-size", type=int, default=320)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--minimum-success-rate", type=float, default=0.95)
    parser.add_argument("--max-videos", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    video_rows = build_video_manifest(
        args.source,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    report = preprocess_video_manifest(
        video_rows=video_rows,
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