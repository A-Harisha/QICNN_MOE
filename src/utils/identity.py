"""Checkpoint provenance: make every saved model self-identifying.

This repository now holds ~20 checkpoints across baseline / quantum-MoE /
classical-MoE arms, frozen and end-to-end regimes, FF++-only and joint
FF++/Celeb-DF training sets. Reconciling a number in the manuscript against the
weights that produced it has already cost real time, and a table whose
provenance cannot be re-established is a table that cannot be defended in
review.

Every checkpoint written from here on carries an ``identity`` block recording
what it is, what produced it, and a fingerprint of its own weights. Legacy
checkpoints predate the block, so :func:`describe_checkpoint` reconstructs what
it can from the state dict alone -- the architecture fingerprint and parameter
census are recoverable from any checkpoint ever written.

Two fingerprints are kept, and they answer different questions:

``architecture_fingerprint``
    Hash of (parameter name, shape) pairs only. Two checkpoints sharing it are
    the same architecture; they may be different training runs. This is what
    tells you a config still matches a checkpoint.
``weight_fingerprint``
    Hash of the actual tensor values. Two checkpoints sharing it are
    bit-identical models. This is what tells you whether the numbers in a
    results table came from the weights you are holding.
"""

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import torch


def _sha256_short(payload: bytes, length: int = 16) -> str:
    return hashlib.sha256(payload).hexdigest()[:length]


def architecture_fingerprint(state_dict: Dict[str, torch.Tensor], length: int = 16) -> str:
    """Hash structure only -- stable across training runs of the same model."""
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        tensor = state_dict[name]
        shape = tuple(tensor.shape) if hasattr(tensor, "shape") else ()
        digest.update(f"{name}:{shape}\n".encode("utf-8"))
    return digest.hexdigest()[:length]


def weight_fingerprint(state_dict: Dict[str, torch.Tensor], length: int = 16) -> str:
    """Hash the parameter values -- identifies one specific trained model."""
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        tensor = state_dict[name]
        if not hasattr(tensor, "detach"):
            continue
        array = tensor.detach().to("cpu", torch.float32).contiguous().numpy()
        digest.update(name.encode("utf-8"))
        digest.update(array.tobytes())
    return digest.hexdigest()[:length]


def config_fingerprint(config: dict, length: int = 16) -> str:
    return _sha256_short(
        json.dumps(config, sort_keys=True, default=str).encode("utf-8"), length
    )


def _is_variational_block(name: str, tensor) -> bool:
    """The (n_layers, n_qubits, 4) expert parameter block.

    Both SpatialFrequencyQICNN expert types register this as ``.weights`` with
    identical shape -- the quantum circuit's rotation/entangler angles and the
    classical control's recurrence coefficients are parameter-matched on
    purpose. Matching on shape therefore counts the right tensors for either
    variant; it does not, and cannot, tell them apart.
    """
    return (
        name.endswith(".weights")
        and getattr(tensor, "ndim", 0) == 3
        and tensor.shape[-1] == 4
    )


def parameter_census(model: torch.nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    variational = sum(
        p.numel() for name, p in model.named_parameters()
        if _is_variational_block(name, p)
    )
    return {
        "total": int(total),
        "trainable": int(trainable),
        "frozen": int(total - trainable),
        "expert_variational": int(variational),
    }


def build_identity(
    model: torch.nn.Module,
    config: dict,
    config_path: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble the identity block stored alongside the weights."""
    model_cfg = config.get("model", {})
    quantum_cfg = config.get("quantum", {})
    data_cfg = config.get("data", {})
    training_cfg = config.get("training", {})
    state_dict = model.state_dict()

    identity: Dict[str, Any] = {
        "schema": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run": {
            "config_path": str(config_path) if config_path else None,
            "config_fingerprint": config_fingerprint(config),
            "checkpoint_prefix": training_cfg.get("checkpoint_prefix"),
            "checkpoint_dir": config.get("paths", {}).get("checkpoint_dir"),
            "seed": data_cfg.get("seed", 42),
        },
        "architecture": {
            "variant": model_cfg.get("variant", "quantum"),
            "class": type(model).__name__,
            "backbone": model_cfg.get("backbone"),
            "pretrained": model_cfg.get("pretrained"),
            "image_size": model_cfg.get("image_size", 224),
            "stem_stride": model_cfg.get("stem_stride"),
            "stage_strides": model_cfg.get("stage_strides"),
            "fingerprint": architecture_fingerprint(state_dict),
        },
        "quantum": {
            "n_qubits": quantum_cfg.get("n_qubits"),
            "n_layers": quantum_cfg.get("n_layers"),
            "n_experts": quantum_cfg.get("n_experts"),
            "subspace_dim": quantum_cfg.get("subspace_dim"),
            "patch_grid": quantum_cfg.get("patch_grid"),
            "device": quantum_cfg.get("device"),
        } if model_cfg.get("variant") in {"quantum", "quantum_prototype",
                                          "quantum_spatial_frequency",
                                          "classical_moe"} else None,
        "parameters": parameter_census(model),
        "training_regime": {
            "freeze_backbone": training_cfg.get("freeze_backbone", False),
            "freeze_head": training_cfg.get("freeze_head", False),
            "epochs": training_cfg.get("epochs"),
            "batch_size": training_cfg.get("batch_size"),
            "learning_rate": training_cfg.get("learning_rate"),
            "label_smoothing": training_cfg.get("label_smoothing", 0.0),
            "weight_decay": training_cfg.get("weight_decay"),
            "mixed_precision": training_cfg.get("mixed_precision", True),
        },
        "data": {
            "datasets": [
                {"path": ds.get("path"), "manifest": ds.get("manifest")}
                for ds in data_cfg.get("datasets", [])
            ],
            "balance_datasets": data_cfg.get("balance_datasets", False),
            "balance_methods": data_cfg.get("balance_methods", False),
            "self_blend": data_cfg.get("self_blend", {}).get("enabled", False),
            "augmentation": data_cfg.get("augmentation", True),
            "train_samples_per_epoch": data_cfg.get("train_samples_per_epoch"),
        },
        "environment": {
            # str() is load-bearing: torch.__version__ is a TorchVersion object,
            # and any non-primitive stored here makes the checkpoint unreadable
            # under torch.load(weights_only=True) -- which is how every
            # evaluation path loads it.
            "torch": str(torch.__version__),
            "cuda": str(torch.version.cuda),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
    }
    if extra:
        identity.update(extra)
    return _plain(identity)


def _plain(value):
    """Coerce to primitives only.

    ``weights_only=True`` refuses to unpickle any class it has not been told
    about, so a single exotic object anywhere in the identity block would make
    the whole checkpoint unloadable by the evaluators. Config values arrive from
    YAML and can be tuples, numpy scalars or version objects, so everything is
    flattened here rather than trusted.
    """
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float, str)):
        return value
    if hasattr(value, "item"):  # numpy scalar
        try:
            return value.item()
        except Exception:
            pass
    return str(value)


# --------------------------------------------------------------------------- #
# Retroactive identification of checkpoints written before the identity block  #
# --------------------------------------------------------------------------- #

def _infer_variant(state_dict: Dict[str, torch.Tensor]) -> str:
    has_router = any("router" in key for key in state_dict)
    variational = [
        key for key, tensor in state_dict.items() if _is_variational_block(key, tensor)
    ]
    if has_router and variational:
        shape = tuple(state_dict[variational[0]].shape)
        return (
            f"spatial-frequency MoE, {len(variational)} experts with {shape} "
            f"variational blocks -- AMBIGUOUS: 'quantum_spatial_frequency' and "
            f"'classical_moe' produce byte-identical parameter structures "
            f"(they are parameter-matched by design; the two differ only in the "
            f"forward pass). The variant CANNOT be recovered from weights -- "
            f"only the training config records it."
        )
    if has_router:
        return "MoE-style model with a router but no (L, n, 4) expert blocks"
    return "classical trunk (no expert/router stack)"


def describe_checkpoint(path) -> Dict[str, Any]:
    """Identify any checkpoint, with or without a stored identity block."""
    path = Path(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model_state_dict", {})

    description: Dict[str, Any] = {
        "path": str(path),
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "epoch": checkpoint.get("epoch"),
        "best_val_auc": checkpoint.get("best_val_auc"),
        "metrics": checkpoint.get("metrics"),
        "has_identity_block": "identity" in checkpoint,
        "architecture_fingerprint": architecture_fingerprint(state_dict),
        "weight_fingerprint": weight_fingerprint(state_dict),
        "tensor_count": len(state_dict),
        "parameter_total": int(
            sum(t.numel() for t in state_dict.values() if hasattr(t, "numel"))
        ),
    }
    if "identity" in checkpoint:
        description["identity"] = checkpoint["identity"]
    else:
        # Legacy checkpoint: recover what the weights themselves reveal.
        description["inferred"] = {
            "variant": _infer_variant(state_dict),
            "note": (
                "Written before provenance stamping. Variant inferred from "
                "state-dict keys; config and training regime are unrecoverable "
                "from the file and must be matched via architecture_fingerprint."
            ),
        }
    return description


class ProvenanceError(RuntimeError):
    """A checkpoint could not be fingerprinted, so its numbers are untraceable."""


def checkpoint_provenance(path) -> Dict[str, Any]:
    """Provenance block for an evaluation report entry.

    Every table in the manuscript must be traceable to the exact weights that
    produced it. A stale-checkpoint defect reached a submitted table once
    (Protocol A, computed from a superseded two-expert model); it survived
    because the evaluator that produced it wrote no fingerprint and nothing
    downstream noticed the omission.

    This raises rather than returning an error record. An unstamped report is
    worse than no report: it looks usable and cannot be verified.
    """
    try:
        description = describe_checkpoint(path)
    except Exception as error:  # noqa: BLE001 - re-raised with context below
        raise ProvenanceError(
            f"Could not fingerprint checkpoint {path!r}: {error!r}"
        ) from error

    if not description.get("weight_fingerprint"):
        raise ProvenanceError(
            f"Checkpoint {path!r} produced no weight fingerprint; refusing to "
            f"write an untraceable evaluation report."
        )

    return {
        "weight_fingerprint": description["weight_fingerprint"],
        "architecture_fingerprint": description["architecture_fingerprint"],
        "epoch": description["epoch"],
        "best_val_auc": description["best_val_auc"],
        "tensor_count": description["tensor_count"],
        "parameter_total": description["parameter_total"],
        "identity": description.get("identity"),
        "inferred": description.get("inferred"),
    }
