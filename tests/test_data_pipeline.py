import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data.dataset import DeepfakeDataset, build_dataloader
from data.celebdf_manifest import build_video_manifest as build_celebdf_manifest
from data.feature_cache import FeatureCacheDataset
from data.ffpp_manifest import audit_frame_manifest, build_video_manifest
from data.preprocess_ffpp import _decode_yunet_outputs, align_face, sample_frame_indices
from utils.reproducibility import seed_everything


def _touch_video(root: Path, method: str, name: str):
    path = root / method / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"video")


def _write_frame_manifest(path: Path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


class TestFFPPManifest:
    def test_paired_identities_never_cross_splits(self, tmp_path):
        for identity in ("000", "001", "002", "003"):
            _touch_video(tmp_path, "original", f"{identity}.mp4")
        for method in ("Deepfakes", "Face2Face"):
            for pair in ("000_001", "001_000", "002_003", "003_002"):
                _touch_video(tmp_path, method, f"{pair}.mp4")

        rows = build_video_manifest(
            tmp_path,
            methods=["Deepfakes", "Face2Face"],
            splits=(0.5, 0.25, 0.25),
            seed=7,
        )

        identity_splits = {}
        for row in rows:
            identities = row["video_id"].split("_")
            for identity in identities:
                identity_splits.setdefault(identity, set()).add(row["split"])
        assert all(len(splits) == 1 for splits in identity_splits.values())
        assert len(rows) == 12

    def test_manifest_rejects_missing_method(self, tmp_path):
        (tmp_path / "original").mkdir()
        with pytest.raises(FileNotFoundError):
            build_video_manifest(tmp_path, methods=["Deepfakes"])


class TestCelebDFManifest:
    def test_preserves_official_test_split_and_assigns_remaining_videos(self, tmp_path):
        _touch_video(tmp_path, "YouTube-real", "00000.mp4")
        _touch_video(tmp_path, "Celeb-real", "id0_0000.mp4")
        _touch_video(tmp_path, "Celeb-real", "id1_0000.mp4")
        _touch_video(tmp_path, "Celeb-synthesis/FaceSwap/TestMethod", "id0_id1_0000.mp4")
        _touch_video(tmp_path, "Celeb-synthesis/FaceSwap/TestMethod", "id1_id0_0000.mp4")
        (tmp_path / "List_of_testing_videos.txt").write_text(
            "1 YouTube-real/00000.mp4\n"
            "0 Celeb-synthesis/FaceSwap/TestMethod/id0_id1_0000.mp4\n",
            encoding="utf-8",
        )

        rows = build_celebdf_manifest(tmp_path, validation_fraction=0.5, seed=7)

        by_path = {row["source_video"]: row for row in rows}
        assert len(rows) == 5
        assert by_path["YouTube-real/00000.mp4"]["split"] == "test"
        assert by_path["YouTube-real/00000.mp4"]["label"] == "0"
        fake_test = by_path["Celeb-synthesis/FaceSwap/TestMethod/id0_id1_0000.mp4"]
        assert fake_test["split"] == "test"
        assert fake_test["label"] == "1"
        assert {row["split"] for row in rows} <= {"train", "val", "test"}
        assert all(row["group_id"] == f'celebdf:{row["source_video"]}' for row in rows)

    def test_rejects_missing_official_test_video(self, tmp_path):
        _touch_video(tmp_path, "Celeb-real", "id0_0000.mp4")
        (tmp_path / "YouTube-real").mkdir()
        (tmp_path / "Celeb-synthesis").mkdir()
        (tmp_path / "List_of_testing_videos.txt").write_text(
            "1 YouTube-real/missing.mp4\n", encoding="utf-8"
        )

        with pytest.raises(FileNotFoundError, match="test-list videos are missing"):
            build_celebdf_manifest(tmp_path)


class TestFaceAlignment:
    def test_align_face_maps_landmarks_to_fixed_crop(self):
        image = np.zeros((160, 160, 3), dtype=np.uint8)
        landmarks = np.array(
            [[50, 60], [110, 60], [80, 85], [55, 115], [105, 115]],
            dtype=np.float32,
        )
        cv2.circle(image, (80, 85), 4, (255, 255, 255), -1)
        aligned = align_face(image, landmarks, output_size=112)
        assert aligned.shape == (112, 112, 3)
        assert aligned.max() > 0

    def test_sampling_is_uniform_and_avoids_video_edges(self):
        indices = sample_frame_indices(frame_count=100, frames_per_video=5)
        assert len(indices) == 5
        assert indices == sorted(set(indices))
        assert indices[0] > 0
        assert indices[-1] < 99

    def test_decodes_yunet_box_and_landmarks(self):
        outputs = {}
        for stride in (8, 16, 32):
            cells = (64 // stride) ** 2
            outputs[f"cls_{stride}"] = np.zeros((1, cells, 1), dtype=np.float32)
            outputs[f"obj_{stride}"] = np.zeros((1, cells, 1), dtype=np.float32)
            outputs[f"bbox_{stride}"] = np.zeros((1, cells, 4), dtype=np.float32)
            outputs[f"kps_{stride}"] = np.zeros((1, cells, 10), dtype=np.float32)
        outputs["cls_8"][0, 27, 0] = 1.0
        outputs["obj_8"][0, 27, 0] = 1.0
        faces = _decode_yunet_outputs(outputs, (64, 64), score_threshold=0.8)
        assert faces.shape == (1, 15)
        assert faces[0, -1] == pytest.approx(1.0)


class TestManifestDataset:
    def test_loads_only_requested_split(self, tmp_path):
        frames = tmp_path / "frames"
        frames.mkdir()
        train_image = frames / "train.jpg"
        val_image = frames / "val.jpg"
        cv2.imwrite(str(train_image), np.full((16, 16, 3), 32, dtype=np.uint8))
        cv2.imwrite(str(val_image), np.full((16, 16, 3), 224, dtype=np.uint8))
        manifest = tmp_path / "manifest.csv"
        rows = [
            {
                "image_path": "frames/train.jpg",
                "label": "0",
                "split": "train",
                "method": "original",
                "video_id": "000",
                "group_id": "core:000-001",
                "frame_index": "10",
                "source_video": "original/000.mp4",
                "face_score": "0.99",
            },
            {
                "image_path": "frames/val.jpg",
                "label": "1",
                "split": "val",
                "method": "Deepfakes",
                "video_id": "000_001",
                "group_id": "core:000-001",
                "frame_index": "10",
                "source_video": "Deepfakes/000_001.mp4",
                "face_score": "0.98",
            },
        ]
        _write_frame_manifest(manifest, rows)

        dataset = DeepfakeDataset(tmp_path, split="train", image_size=16, manifest=manifest)
        assert len(dataset) == 1
        assert dataset.labels == [0]
        image, label = dataset[0]
        assert image.shape == (3, 16, 16)
        assert label.item() == 0

    def test_audit_detects_group_leakage(self, tmp_path):
        manifest = tmp_path / "manifest.csv"
        rows = [
            {
                "image_path": "a.jpg", "label": "0", "split": "train",
                "method": "original", "video_id": "000", "group_id": "g0",
                "frame_index": "0", "source_video": "original/000.mp4", "face_score": "1.0",
            },
            {
                "image_path": "b.jpg", "label": "1", "split": "test",
                "method": "Deepfakes", "video_id": "000_001", "group_id": "g0",
                "frame_index": "0", "source_video": "Deepfakes/000_001.mp4", "face_score": "1.0",
            },
        ]
        _write_frame_manifest(manifest, rows)
        report = audit_frame_manifest(manifest, require_images=False)
        assert report["leaked_groups"] == ["g0"]
        assert report["valid"] is False


def test_global_seed_is_reproducible():
    seed_everything(17)
    first_numpy = np.random.rand(3)
    first_torch = torch.rand(3)
    seed_everything(17)
    assert np.array_equal(np.random.rand(3), first_numpy)
    assert torch.equal(torch.rand(3), first_torch)


def test_feature_cache_dataset(tmp_path):
    path = tmp_path / "train.pt"
    torch.save({
        "global_features": torch.randn(5, 16).half(),
        "tokens": torch.randn(5, 7, 16).half(),
        "labels": torch.tensor([0, 1, 1, 0, 1]),
    }, path)
    dataset = FeatureCacheDataset(path)
    features, label = dataset[1]
    assert features["global_features"].shape == (16,)
    assert features["tokens"].shape == (7, 16)
    assert label.item() == 1
    assert dataset.labels == [0, 1, 1, 0, 1]


class _LabelDataset(Dataset):
    def __init__(self, labels):
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return torch.tensor(index), self.labels[index]


def test_combined_loader_balances_each_dataset_and_class():
    small = _LabelDataset([0, 1])
    large = _LabelDataset([0, 0, 0, 0, 1, 1, 1, 1])

    loader = build_dataloader(
        [small, large],
        batch_size=2,
        num_workers=0,
        balanced=True,
        balance_datasets=True,
        samples_per_epoch=12,
    )

    weights = loader.sampler.weights.tolist()
    assert sum(weights[:2]) == pytest.approx(sum(weights[2:]))
    assert sum(weights[:1]) == pytest.approx(sum(weights[1:2]))
    assert sum(weights[2:6]) == pytest.approx(sum(weights[6:]))
    assert loader.sampler.num_samples == 12
