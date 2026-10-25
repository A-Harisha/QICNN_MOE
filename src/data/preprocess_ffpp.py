"""Extract aligned face frames from FaceForensics++ videos."""

import argparse
import csv
import os
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.ffpp_manifest import (
    CORE_METHODS,
    FRAME_FIELDS,
    VIDEO_FIELDS,
    audit_frame_manifest,
    build_video_manifest,
    read_manifest,
    write_audit,
    write_manifest,
)

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
_WORKER_ALIGNER = None
_WORKER_CONFIG = None


def _decode_yunet_outputs(outputs, input_size, score_threshold=0.8, nms_threshold=0.3):
    input_width, input_height = input_size
    faces = []
    for stride in (8, 16, 32):
        cols = input_width // stride
        rows = input_height // stride
        cls = np.clip(outputs[f"cls_{stride}"].reshape(-1), 0.0, 1.0)
        obj = np.clip(outputs[f"obj_{stride}"].reshape(-1), 0.0, 1.0)
        scores = np.sqrt(cls * obj)
        selected = np.flatnonzero(scores >= score_threshold)
        if not len(selected):
            continue
        boxes = outputs[f"bbox_{stride}"].reshape(-1, 4)[selected]
        landmarks = outputs[f"kps_{stride}"].reshape(-1, 10)[selected]
        grid_y, grid_x = np.divmod(selected, cols)
        center_x = (grid_x + boxes[:, 0]) * stride
        center_y = (grid_y + boxes[:, 1]) * stride
        widths = np.exp(boxes[:, 2]) * stride
        heights = np.exp(boxes[:, 3]) * stride
        decoded = np.empty((len(selected), 15), dtype=np.float32)
        decoded[:, 0] = center_x - widths / 2
        decoded[:, 1] = center_y - heights / 2
        decoded[:, 2] = widths
        decoded[:, 3] = heights
        for point in range(5):
            decoded[:, 4 + 2 * point] = (landmarks[:, 2 * point] + grid_x) * stride
            decoded[:, 5 + 2 * point] = (landmarks[:, 2 * point + 1] + grid_y) * stride
        decoded[:, 14] = scores[selected]
        faces.append(decoded)
    if not faces:
        return np.empty((0, 15), dtype=np.float32)
    faces = np.concatenate(faces)
    keep = cv2.dnn.NMSBoxes(
        faces[:, :4].tolist(), faces[:, 14].tolist(), score_threshold, nms_threshold
    )
    if len(keep) == 0:
        return np.empty((0, 15), dtype=np.float32)
    return faces[np.asarray(keep).reshape(-1)]


def _alignment_template(output_size: int) -> np.ndarray:
    template = np.array(
        [
            [38.2946, 51.6963],
            [73.5318, 51.5014],
            [56.0252, 71.7366],
            [41.5493, 92.3655],
            [70.7299, 92.2041],
        ],
        dtype=np.float32,
    )
    template[:, 0] += 8.0
    return template * (output_size / 112.0)


def align_face(image: np.ndarray, landmarks: np.ndarray, output_size: int = 224):
    """Align a face from five landmarks using an ArcFace-style template."""
    points = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
    transform, _ = cv2.estimateAffinePartial2D(
        points, _alignment_template(output_size), method=cv2.LMEDS
    )
    if transform is None:
        raise ValueError("Could not estimate face alignment transform")
    return cv2.warpAffine(
        image,
        transform,
        (output_size, output_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


class YuNetFaceAligner:
    def __init__(
        self,
        model_path,
        output_size: int = 224,
        score_threshold: float = 0.8,
        max_detection_size: int = 320,
    ):
        self.output_size = output_size
        self.max_detection_size = max_detection_size
        self.detector = cv2.FaceDetectorYN.create(
            str(model_path), "", (320, 320), score_threshold, 0.3, 5000
        )

    def detect_and_align(self, image: np.ndarray):
        height, width = image.shape[:2]
        scale = min(1.0, self.max_detection_size / max(height, width))
        if scale < 1.0:
            detection_image = cv2.resize(
                image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA
            )
        else:
            detection_image = image
        detect_height, detect_width = detection_image.shape[:2]
        self.detector.setInputSize((detect_width, detect_height))
        _, faces = self.detector.detect(detection_image)
        if faces is None or len(faces) == 0:
            return None, None
        face = max(faces, key=lambda item: float(item[2] * item[3]))
        landmarks = face[4:14].reshape(5, 2) / scale
        return align_face(image, landmarks, self.output_size), float(face[-1])


class OnnxYuNetFaceAligner:
    """YuNet inference through ONNX Runtime CUDAExecutionProvider."""

    def __init__(
        self,
        model_path,
        output_size: int = 224,
        score_threshold: float = 0.8,
        max_detection_size: int = 320,
    ):
        import onnxruntime as ort

        ort.preload_dlls()
        self.output_size = output_size
        self.score_threshold = score_threshold
        self.input_size = max_detection_size
        self.session = ort.InferenceSession(
            str(model_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        if self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("ONNX Runtime CUDAExecutionProvider did not initialize")
        self.output_names = [output.name for output in self.session.get_outputs()]
        input_shape = self.session.get_inputs()[0].shape
        self.input_height = int(input_shape[2])
        self.input_width = int(input_shape[3])

    def detect_and_align(self, image: np.ndarray):
        height, width = image.shape[:2]
        scale = min(self.input_width / width, self.input_height / height)
        resized_width = max(1, round(width * scale))
        resized_height = max(1, round(height * scale))
        resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
        padded = np.zeros((self.input_height, self.input_width, 3), dtype=np.uint8)
        padded[:resized_height, :resized_width] = resized
        blob = cv2.dnn.blobFromImage(padded)
        values = self.session.run(self.output_names, {"input": blob})
        outputs = dict(zip(self.output_names, values))
        faces = _decode_yunet_outputs(
            outputs, (self.input_width, self.input_height), self.score_threshold
        )
        if not len(faces):
            return None, None
        face = max(faces, key=lambda item: float(item[2] * item[3]))
        landmarks = face[4:14].reshape(5, 2) / scale
        return align_face(image, landmarks, self.output_size), float(face[-1])


def ensure_yunet_model(model_path) -> Path:
    path = Path(model_path)
    if path.exists() and path.stat().st_size > 100_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".download")
    try:
        urllib.request.urlretrieve(YUNET_URL, temporary)
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"Unable to download YuNet model. Download {YUNET_URL} to {path}"
        ) from exc
    if temporary.stat().st_size <= 100_000:
        temporary.unlink(missing_ok=True)
        raise RuntimeError("Downloaded YuNet model is unexpectedly small")
    temporary.replace(path)
    return path


def sample_frame_indices(frame_count: int, frames_per_video: int) -> list[int]:
    if frame_count <= 0 or frames_per_video <= 0:
        return []
    count = min(frame_count, frames_per_video)
    return sorted(set(np.linspace(0, frame_count - 1, count + 2)[1:-1].round().astype(int).tolist()))


def _init_worker(model_path, output_size, score_threshold, max_detection_size, config):
    global _WORKER_ALIGNER, _WORKER_CONFIG
    cv2.setNumThreads(1)
    aligner_class = OnnxYuNetFaceAligner if config["backend"] == "cuda" else YuNetFaceAligner
    _WORKER_ALIGNER = aligner_class(model_path, output_size, score_threshold, max_detection_size)
    _WORKER_CONFIG = config


def _process_video(row: dict):
    source_root = Path(_WORKER_CONFIG["source_root"])
    output_root = Path(_WORKER_CONFIG["output_root"])
    video_path = source_root / row["source_video"]
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return [], [{"source_video": row["source_video"], "frame_index": "", "reason": "open_failed"}]

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or int(row["frame_count"] or 0)
    positions = sample_frame_indices(frame_count, _WORKER_CONFIG["frames_per_video"])
    records = []
    failures = []
    class_name = "real" if row["label"] == "0" else "fake"
    pending = {}
    for frame_index in positions:
        relative = (
            Path("frames") / row["split"] / class_name / row["method"]
            / row["video_id"] / f"{frame_index:06d}.jpg"
        )
        destination = output_root / relative
        record = {
            "image_path": relative.as_posix(),
            "label": row["label"],
            "split": row["split"],
            "method": row["method"],
            "video_id": row["video_id"],
            "group_id": row["group_id"],
            "frame_index": str(frame_index),
            "source_video": row["source_video"],
            "face_score": "",
        }
        if destination.exists() and not _WORKER_CONFIG["overwrite"]:
            records.append(record)
        else:
            pending[frame_index] = (destination, record)

    frame_index = 0
    last_pending = max(pending, default=-1)
    while frame_index <= last_pending:
        success, frame = capture.read()
        if not success or frame is None:
            for missing_index in sorted(index for index in pending if index >= frame_index):
                failures.append({
                    "source_video": row["source_video"],
                    "frame_index": str(missing_index),
                    "reason": "decode_failed",
                })
            break
        if frame_index in pending:
            destination, record = pending[frame_index]
            aligned, score = _WORKER_ALIGNER.detect_and_align(frame)
            if aligned is None:
                failures.append({
                    "source_video": row["source_video"],
                    "frame_index": str(frame_index),
                    "reason": "face_not_found",
                })
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                if cv2.imwrite(
                    str(destination), aligned,
                    [cv2.IMWRITE_JPEG_QUALITY, _WORKER_CONFIG["jpeg_quality"]],
                ):
                    record["face_score"] = str(score)
                    records.append(record)
                else:
                    failures.append({
                        "source_video": row["source_video"],
                        "frame_index": str(frame_index),
                        "reason": "write_failed",
                    })
        frame_index += 1

    capture.release()
    return records, failures


def _write_failures(path: Path, failures: list[dict]):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("source_video", "frame_index", "reason"))
        writer.writeheader()
        writer.writerows(failures)


def preprocess_video_manifest(
    video_rows,
    source_root,
    output_root,
    detector_model,
    frames_per_video: int = 20,
    output_size: int = 224,
    workers: int = 4,
    score_threshold: float = 0.8,
    max_detection_size: int = 320,
    jpeg_quality: int = 95,
    minimum_success_rate: float = 0.95,
    max_videos: int = None,
    overwrite: bool = False,
    backend: str = "cpu",
):
    source_root = Path(source_root).resolve()
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    detector_model = ensure_yunet_model(detector_model)
    if backend not in ("cpu", "cuda"):
        raise ValueError("backend must be 'cpu' or 'cuda'")
    if backend == "cuda" and workers != 1:
        workers = 1

    video_rows = list(video_rows)
    if max_videos is not None:
        video_rows = video_rows[:max_videos]
    write_manifest(output_root / "video_manifest.csv", video_rows, VIDEO_FIELDS)

    config = {
        "source_root": str(source_root),
        "output_root": str(output_root),
        "frames_per_video": frames_per_video,
        "jpeg_quality": jpeg_quality,
        "overwrite": overwrite,
        "backend": backend,
    }
    records_by_key = {}
    frame_manifest = output_root / "manifest.csv"
    selected_videos = {row["source_video"] for row in video_rows}
    if frame_manifest.exists() and not overwrite:
        for record in read_manifest(frame_manifest):
            if record["source_video"] in selected_videos:
                records_by_key[(record["source_video"], record["frame_index"])] = record
    failures = []

    def merge_record(record):
        key = (record["source_video"], record["frame_index"])
        previous = records_by_key.get(key)
        if previous and not record["face_score"]:
            record["face_score"] = previous["face_score"]
        records_by_key[key] = record

    if workers <= 1:
        _init_worker(detector_model, output_size, score_threshold, max_detection_size, config)
        iterator = (_process_video(row) for row in video_rows)
        for records, video_failures in tqdm(iterator, total=len(video_rows), desc="Extracting"):
            for record in records:
                merge_record(record)
            failures.extend(video_failures)
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(detector_model, output_size, score_threshold, max_detection_size, config),
        ) as executor:
            futures = [executor.submit(_process_video, row) for row in video_rows]
            for index, future in enumerate(tqdm(as_completed(futures), total=len(futures), desc="Extracting"), 1):
                records, video_failures = future.result()
                for record in records:
                    merge_record(record)
                failures.extend(video_failures)
                if index % 100 == 0:
                    write_manifest(frame_manifest, sorted(records_by_key.values(), key=lambda row: row["image_path"]), FRAME_FIELDS)

    records = sorted(records_by_key.values(), key=lambda row: row["image_path"])
    write_manifest(frame_manifest, records, FRAME_FIELDS)
    _write_failures(output_root / "extraction_failures.csv", failures)
    report = audit_frame_manifest(frame_manifest, require_images=True)
    report["failed_frames"] = len(failures)
    attempted_frames = len(records) + len(failures)
    report["success_rate"] = len(records) / attempted_frames if attempted_frames else 0.0
    report["valid"] = report["valid"] and report["success_rate"] >= minimum_success_rate
    report["requested_videos"] = len(video_rows)
    report["frames_per_video"] = frames_per_video
    write_audit(output_root / "audit.json", report)
    return report


def preprocess_ffpp(
    source_root,
    output_root,
    detector_model,
    methods=CORE_METHODS,
    splits=(0.7, 0.15, 0.15),
    seed: int = 42,
    frames_per_video: int = 20,
    output_size: int = 224,
    workers: int = 4,
    score_threshold: float = 0.8,
    max_detection_size: int = 320,
    jpeg_quality: int = 95,
    minimum_success_rate: float = 0.95,
    max_videos: int = None,
    overwrite: bool = False,
    backend: str = "cpu",
):
    source_root = Path(source_root).resolve()
    video_rows = build_video_manifest(source_root, methods, splits, seed)
    return preprocess_video_manifest(
        video_rows=video_rows,
        source_root=source_root,
        output_root=output_root,
        detector_model=detector_model,
        frames_per_video=frames_per_video,
        output_size=output_size,
        workers=workers,
        score_threshold=score_threshold,
        max_detection_size=max_detection_size,
        jpeg_quality=jpeg_quality,
        minimum_success_rate=minimum_success_rate,
        max_videos=max_videos,
        overwrite=overwrite,
        backend=backend,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Extract aligned FF++ face frames")
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", default="data/ffpp_c23")
    parser.add_argument("--detector-model", default="models/face_detection_yunet_2023mar.onnx")
    parser.add_argument("--methods", nargs="+", default=list(CORE_METHODS))
    parser.add_argument("--splits", nargs=3, type=float, default=(0.7, 0.15, 0.15))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frames-per-video", type=int, default=20)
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
    report = preprocess_ffpp(
        source_root=args.source,
        output_root=args.output,
        detector_model=args.detector_model,
        methods=args.methods,
        splits=args.splits,
        seed=args.seed,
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
