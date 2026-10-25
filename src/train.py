"""
Entry-point script: train or evaluate the QICNN model.

Usage:
    python src/train.py --config configs/config.yaml
    python src/train.py --config configs/config.yaml --mode evaluate --checkpoint checkpoints/qicnn_best.pt
"""

import argparse
import sys
from pathlib import Path

# Allow relative imports from src/
sys.path.insert(0, str(Path(__file__).parent))

from model.prototype_qicnn import QuantumPrototypeQICNN
from model.qicnn import ClassicalCNN, QICNN
from model.spatial_qicnn import SpatialFrequencyQICNN
from data.dataset import DeepfakeDataset, SelfBlendDataset, build_dataloader
from data.feature_cache import FeatureCacheDataset
from utils.config import load_config
from utils.trainer import Trainer
from utils.evaluator import Evaluator
from utils.logger import configure_file_logging, get_logger
from utils.reproducibility import seed_everything

logger = get_logger(__name__)


def build_model(cfg: dict):
    m = cfg.get("model", {})
    q = cfg.get("quantum", {})
    common = {
        "num_classes": m.get("num_classes", 2),
        "backbone_name": m.get("backbone", "custom"),
        "pretrained": m.get("pretrained", True),
        "channels": m.get("cnn_channels", [32, 64, 128, 256]),
        "dropout": m.get("dropout", 0.4),
        "stem_stride": m.get("stem_stride", 1),
        "stage_strides": m.get("stage_strides"),
    }
    variant = m.get("variant", "quantum")
    if variant == "classical":
        return ClassicalCNN(**common)
    if variant == "quantum_prototype":
        return QuantumPrototypeQICNN(
            **common,
            n_qubits=q.get("n_qubits", 8),
            n_quantum_layers=q.get("n_layers", 3),
            n_experts=q.get("n_experts", 8),
            subspace_dim=q.get("subspace_dim", 12),
            patch_grid=q.get("patch_grid", 3),
            device_name=q.get("device", "default.qubit"),
            initial_gate=q.get("initial_gate", 0.05),
            routing_warmup_epochs=q.get("routing_warmup_epochs", 2),
            routing_noise_std=q.get("routing_noise_std", 0.1),
            residual_limit=q.get("residual_limit", 2.0),
        )
    if variant in {"quantum_spatial_frequency", "classical_moe"}:
        return SpatialFrequencyQICNN(
            **common,
            n_qubits=q.get("n_qubits", 8),
            n_quantum_layers=q.get("n_layers", 3),
            n_experts=q.get("n_experts", 8),
            subspace_dim=q.get("subspace_dim"),
            patch_grid=q.get("patch_grid", 2),
            device_name=q.get("device", "default.qubit"),
            initial_gate=q.get("initial_gate", 0.1),
            expert_type="classical" if variant == "classical_moe" else "quantum",
        )
    if variant != "quantum":
        raise ValueError(f"Unknown model variant: {variant!r}")
    return QICNN(
        **common,
        image_size=m.get("image_size", 224),
        n_qubits=q.get("n_qubits", 8),
        n_quantum_layers=q.get("n_layers", 3),
        encoding=q.get("encoding", "angle"),
        device_name=q.get("device", "default.qubit"),
        reupload=q.get("reupload", True),
        initial_alpha=q.get("initial_alpha", 0.0),
    )


def build_loaders(cfg: dict):
    d_cfg = cfg.get("data", {})
    t_cfg = cfg.get("training", {})
    image_size = cfg.get("model", {}).get("image_size", 224)
    batch_size = t_cfg.get("batch_size", 32)
    num_workers = d_cfg.get("num_workers", 4)
    pin_memory = d_cfg.get("pin_memory", True)
    augmentation = d_cfg.get("augmentation", True)
    seed = d_cfg.get("seed", 42)
    splits = (
        d_cfg.get("train_split", 0.7),
        d_cfg.get("val_split", 0.15),
        d_cfg.get("test_split", 0.15),
    )
    datasets_cfg = d_cfg.get("datasets", [])

    feature_cache = d_cfg.get("feature_cache")
    if feature_cache:
        cache_root = Path(feature_cache)
        train_dataset = FeatureCacheDataset(cache_root / "train.pt")
        val_dataset = FeatureCacheDataset(cache_root / "val.pt")
        return (
            build_dataloader(
                train_dataset, batch_size=batch_size, num_workers=num_workers,
                balanced=True, pin_memory=pin_memory, seed=seed,
            ),
            build_dataloader(
                val_dataset, batch_size=batch_size, num_workers=num_workers,
                balanced=False, pin_memory=pin_memory, seed=seed,
            ),
        )

    if not datasets_cfg:
        raise RuntimeError("No datasets configured under data.datasets in the config.")
    missing = [ds.get("path", "") for ds in datasets_cfg if not Path(ds.get("path", "")).exists()]
    if missing:
        raise RuntimeError(
            f"Dataset paths do not exist: {missing}. Populate them as described in README."
        )

    train_datasets = [
        DeepfakeDataset(
            ds["path"], split="train", image_size=image_size, splits=splits,
            augmentation=augmentation, manifest=ds.get("manifest")
        )
        for ds in datasets_cfg
    ]
    val_datasets = [
        DeepfakeDataset(
            ds["path"], split="val", image_size=image_size, splits=splits,
            manifest=ds.get("manifest")
        )
        for ds in datasets_cfg
    ]

    # Self-blended pseudo-fakes are appended as extra *training* datasets. The
    # validation set is deliberately left untouched: it must keep scoring real
    # manipulations or model selection stops tracking the deployed task.
    sbi_cfg = d_cfg.get("self_blend", {})
    if sbi_cfg.get("enabled", False):
        sbi_sources = sbi_cfg.get("datasets") or [ds["path"] for ds in datasets_cfg]
        by_path = {ds["path"]: ds for ds in datasets_cfg}
        for source in sbi_sources:
            # A source may be a bare path or {path, manifest}. It need not appear
            # under data.datasets at all: a corpus can contribute real frames as
            # blend material while its fakes stay held out for evaluation.
            source = {"path": source} if isinstance(source, str) else dict(source)
            path = source["path"]
            manifest = (
                source.get("manifest")
                or by_path.get(path, {}).get("manifest")
                or "manifest.csv"
            )
            if not Path(path).exists():
                raise RuntimeError(f"Self-blend source path does not exist: {path}")
            train_datasets.append(
                SelfBlendDataset(
                    path, split="train", image_size=image_size, splits=splits,
                    augmentation=augmentation, manifest=manifest,
                    tag=Path(path).name,
                )
            )
        logger.info(
            "Self-blending enabled over %d source dataset(s); %d training datasets total",
            len(sbi_sources), len(train_datasets),
        )

    train_loader = build_dataloader(
        train_datasets, batch_size=batch_size, num_workers=num_workers, balanced=True,
        balance_datasets=d_cfg.get("balance_datasets", False),
        balance_methods=d_cfg.get("balance_methods", False),
        method_weights=d_cfg.get("method_weights"),
        samples_per_epoch=d_cfg.get("train_samples_per_epoch"),
        pin_memory=pin_memory, seed=seed
    )
    val_loader = build_dataloader(
        val_datasets, batch_size=batch_size, num_workers=num_workers, balanced=False,
        pin_memory=pin_memory, seed=seed
    )
    return train_loader, val_loader


def main():
    parser = argparse.ArgumentParser(description="QICNN Deepfake Detection")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--mode", choices=["train", "evaluate"], default="train")
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    # Recorded into every checkpoint's identity block so a saved model can be
    # traced back to the config that produced it.
    cfg["_config_path"] = args.config
    configure_file_logging(
        cfg.get("paths", {}).get("log_dir", "logs"),
        f'{cfg.get("training", {}).get("checkpoint_prefix", "qicnn")}.log',
    )
    seed_everything(cfg.get("data", {}).get("seed", 42))
    model = build_model(cfg)
    logger.info("Model parameters: %d", sum(p.numel() for p in model.parameters()))

    if args.mode == "train":
        train_loader, val_loader = build_loaders(cfg)
        trainer = Trainer(model, train_loader, val_loader, cfg)
        if args.checkpoint:
            trainer.load_checkpoint(args.checkpoint)
        trainer.fit()

    elif args.mode == "evaluate":
        if not args.checkpoint:
            raise ValueError("--checkpoint required for evaluate mode")
        _, val_loader = build_loaders(cfg)
        evaluator = Evaluator(
            model,
            args.checkpoint,
            image_size=cfg.get("model", {}).get("image_size", 224),
            threshold=cfg.get("evaluation", {}).get("threshold", 0.5),
        )
        metrics = evaluator.evaluate_loader(val_loader)
        for k, v in metrics.items():
            logger.info("%s: %.4f", k, v)


if __name__ == "__main__":
    main()
