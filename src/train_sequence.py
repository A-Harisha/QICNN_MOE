"""Train the classical baseline, then initialize and train the full QICNN."""

import argparse
import gc
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from train import build_loaders, build_model
from utils.config import load_config
from utils.logger import close_file_logging, configure_file_logging, get_logger
from utils.reproducibility import seed_everything
from utils.trainer import Trainer

logger = get_logger(__name__)


def load_shared_weights(model, checkpoint_path) -> int:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    source = checkpoint["model_state_dict"]
    target = model.state_dict()
    compatible = {
        name: tensor
        for name, tensor in source.items()
        if name in target and target[name].shape == tensor.shape
    }
    model.load_state_dict(compatible, strict=False)
    if not any(name.startswith("backbone.") for name in compatible):
        raise RuntimeError("Baseline checkpoint did not contain compatible backbone weights")
    logger.info("Transferred %d shared tensors from %s", len(compatible), checkpoint_path)
    return len(compatible)


def _checkpoint_path(config: dict) -> Path:
    checkpoint_dir = Path(config.get("paths", {}).get("checkpoint_dir", "checkpoints"))
    prefix = config.get("training", {}).get("checkpoint_prefix", "qicnn")
    return checkpoint_dir / f"{prefix}_best.pt"


def train_stage(config_path, initialization_checkpoint=None) -> Path:
    config = load_config(str(config_path))
    prefix = config.get("training", {}).get("checkpoint_prefix", "qicnn")
    configure_file_logging(
        config.get("paths", {}).get("log_dir", "logs"), f"{prefix}.log"
    )
    seed_everything(config.get("data", {}).get("seed", 42))
    if config.get("training", {}).get("require_cuda", False) and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for production training")

    model = build_model(config)
    if initialization_checkpoint is not None:
        load_shared_weights(model, initialization_checkpoint)
    train_loader, val_loader = build_loaders(config)
    trainer = Trainer(model, train_loader, val_loader, config)
    try:
        trainer.fit()
        checkpoint = _checkpoint_path(config)
        if not checkpoint.exists():
            raise RuntimeError(f"Training completed without a best checkpoint: {checkpoint}")
        return checkpoint
    finally:
        del trainer, model, train_loader, val_loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        close_file_logging()


def parse_args():
    parser = argparse.ArgumentParser(description="Train baseline followed by full QICNN")
    parser.add_argument("--baseline-config", default="configs/baseline.yaml")
    parser.add_argument("--baseline-checkpoint")
    parser.add_argument("--baseline-initialization-checkpoint")
    parser.add_argument("--quantum-config", default="configs/quantum.yaml")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.baseline_checkpoint:
        baseline_checkpoint = Path(args.baseline_checkpoint)
        if not baseline_checkpoint.exists():
            raise FileNotFoundError(f"Baseline checkpoint does not exist: {baseline_checkpoint}")
        logger.info("Reusing baseline checkpoint: %s", baseline_checkpoint)
    else:
        logger.info("Stage 1/2: classical baseline")
        initialization_checkpoint = None
        if args.baseline_initialization_checkpoint:
            initialization_checkpoint = Path(args.baseline_initialization_checkpoint)
            if not initialization_checkpoint.exists():
                raise FileNotFoundError(
                    "Baseline initialization checkpoint does not exist: "
                    f"{initialization_checkpoint}"
                )
        baseline_checkpoint = train_stage(args.baseline_config, initialization_checkpoint)
    logger.info("Training full quantum model initialized from baseline")
    quantum_checkpoint = train_stage(args.quantum_config, baseline_checkpoint)
    logger.info("Sequence complete: baseline=%s quantum=%s", baseline_checkpoint, quantum_checkpoint)


if __name__ == "__main__":
    main()
