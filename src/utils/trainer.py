"""
Training loop for QICNN deepfake detection.
"""

import time
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from utils.identity import build_identity
from utils.metrics import compute_metrics
from utils.logger import get_logger

logger = get_logger(__name__)


class Trainer:
    """
    Manages the training, validation, and checkpointing of a QICNN model.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: dict,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        t_cfg = config.get("training", {})
        require_cuda = t_cfg.get("require_cuda", False)
        requested_device = t_cfg.get("device", "auto")
        if device is not None:
            self.device = device
        elif requested_device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(requested_device)
        if require_cuda and (not torch.cuda.is_available() or self.device.type != "cuda"):
            raise RuntimeError("CUDA training is required but no CUDA device is available")
        self.model.to(self.device)

        self.epochs = t_cfg.get("epochs", 50)
        self.gradient_clip = float(t_cfg.get("gradient_clip", 1.0))
        self.accumulation_steps = max(1, int(t_cfg.get("gradient_accumulation_steps", 1)))
        self.quantum_warmup_epochs = int(t_cfg.get("quantum_warmup_epochs", 0))
        self.freeze_backbone = bool(t_cfg.get("freeze_backbone", False))
        self.freeze_head = bool(t_cfg.get("freeze_head", False))
        self.validate_before_training = bool(t_cfg.get("validate_before_training", False))
        self.early_stopping_min_delta = float(t_cfg.get("early_stopping_min_delta", 0.0))
        self.auxiliary_loss_weights = t_cfg.get("auxiliary_loss_weights", {})
        self.unfreeze_final_classifier_on_improvement = bool(
            t_cfg.get("unfreeze_final_classifier_on_improvement", False)
        )
        self.classifier_unfreeze_auc = float(t_cfg.get("classifier_unfreeze_auc", 1.0))
        self.final_classifier_unfrozen = False
        self.nonfinite_batches = 0
        self.mixed_precision = t_cfg.get("mixed_precision", True) and self.device.type == "cuda"
        self.checkpoint_dir = Path(config.get("paths", {}).get("checkpoint_dir", "checkpoints"))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_prefix = t_cfg.get("checkpoint_prefix", "qicnn")

        self.threshold = config.get("evaluation", {}).get("threshold", 0.5)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=float(t_cfg.get("label_smoothing", 0.0)))
        base_lr = float(t_cfg.get("learning_rate", 1e-4))
        backbone_lr = float(t_cfg.get("backbone_learning_rate", base_lr))
        quantum_lr = float(t_cfg.get("quantum_learning_rate", base_lr))
        projection_lr = float(t_cfg.get("quantum_projection_learning_rate", quantum_lr))
        circuit_lr = float(t_cfg.get("circuit_learning_rate", quantum_lr))
        gate_lr = float(t_cfg.get("gate_learning_rate", quantum_lr))
        backbone_parameters = list(model.backbone.parameters()) if hasattr(model, "backbone") else []
        projection_parameters = []
        circuit_parameters = []
        gate_parameters = []
        if hasattr(model, "quantum_parameter_groups"):
            quantum_groups = model.quantum_parameter_groups()
            projection_parameters.extend(quantum_groups.get("projection", []))
            circuit_parameters.extend(quantum_groups.get("circuit", []))
            gate_parameters.extend(quantum_groups.get("gate", []))
        elif hasattr(model, "quantum_map"):
            projection_parameters.extend(model.quantum_map.projection.parameters())
            circuit_parameters.extend(model.quantum_map.vql.parameters())
            if hasattr(model, "q_proj"):
                projection_parameters.extend(model.q_proj.parameters())
            if hasattr(model, "alpha"):
                gate_parameters.append(model.alpha)
        quantum_parameters = projection_parameters + circuit_parameters + gate_parameters
        assigned = {id(parameter) for parameter in backbone_parameters + quantum_parameters}
        head_parameters = [parameter for parameter in model.parameters() if id(parameter) not in assigned]
        parameter_groups = []
        if backbone_parameters:
            parameter_groups.append({"name": "backbone", "params": backbone_parameters, "lr": backbone_lr})
        if head_parameters:
            parameter_groups.append({"name": "head", "params": head_parameters, "lr": base_lr})
        if projection_parameters:
            parameter_groups.append({
                "name": "quantum_projection", "params": projection_parameters, "lr": projection_lr
            })
        if circuit_parameters:
            parameter_groups.append({
                "name": "circuit", "params": circuit_parameters, "lr": circuit_lr,
                "weight_decay": 0.0,
            })
        if gate_parameters:
            parameter_groups.append({
                "name": "gate", "params": gate_parameters, "lr": gate_lr,
                "weight_decay": 0.0,
            })
        self.optimizer = AdamW(
            parameter_groups,
            lr=base_lr,
            weight_decay=float(t_cfg.get("weight_decay", 1e-5)),
        )

        warmup_epochs = t_cfg.get("warmup_epochs", 5)
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[
                LinearLR(self.optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs),
                CosineAnnealingLR(self.optimizer, T_max=self.epochs - warmup_epochs),
            ],
            milestones=[warmup_epochs],
        )

        self.scaler = GradScaler(self.device.type, enabled=self.mixed_precision)
        self.best_val_auc = float("-inf")
        self.start_epoch = 1
        self.patience = t_cfg.get("early_stopping_patience", 10)
        self._no_improve = 0
        self.history: Dict[str, list] = {
            "train_loss": [], "val_loss": [], "val_auc": [], "val_f1": [], "val_acc": []
        }
        if self.device.type == "cuda":
            logger.info("CUDA device: %s", torch.cuda.get_device_name(self.device))

    # ------------------------------------------------------------------

    def _move_inputs(self, inputs):
        if isinstance(inputs, dict):
            return {
                name: value.to(
                    self.device,
                    dtype=torch.float32 if value.is_floating_point() else value.dtype,
                    non_blocking=True,
                )
                for name, value in inputs.items()
            }
        return inputs.to(self.device, non_blocking=True)

    def _forward(self, inputs):
        if isinstance(inputs, dict):
            return self.model.forward_from_features(**inputs)
        return self.model(inputs)

    def _set_trainable_stage(self, epoch: int):
        if not hasattr(self.model, "quantum_map") and not hasattr(
            self.model, "configure_trainable_stage"
        ):
            return
        backbone_trainable = not self.freeze_backbone
        head_trainable = not self.freeze_head and epoch > self.quantum_warmup_epochs
        if hasattr(self.model, "set_training_epoch"):
            self.model.set_training_epoch(epoch)
        if hasattr(self.model, "configure_trainable_stage"):
            self.model.configure_trainable_stage(
                backbone_trainable,
                head_trainable,
                final_classifier_trainable=self.final_classifier_unfrozen,
            )
            return
        for parameter in self.model.backbone.parameters():
            parameter.requires_grad_(backbone_trainable)
        for module_name in ("domain_norm", "classifier"):
            module = getattr(self.model, module_name)
            for parameter in module.parameters():
                parameter.requires_grad_(head_trainable)
        for module_name in ("quantum_map", "q_proj"):
            for parameter in getattr(self.model, module_name).parameters():
                parameter.requires_grad_(True)
        self.model.alpha.requires_grad_(True)
        if not backbone_trainable:
            self.model.backbone.eval()
        if not head_trainable:
            self.model.domain_norm.eval()
            self.model.classifier.eval()

    def train_epoch(self, epoch: int = 1) -> float:
        self.model.train()
        self._set_trainable_stage(epoch)
        total_loss, n = 0.0, 0
        pending = 0
        batches = len(self.train_loader)
        for index, (inputs, labels) in enumerate(self.train_loader):
            inputs = self._move_inputs(inputs)
            labels = labels.to(self.device, non_blocking=True)
            if pending == 0:
                # Zero at the head of each window, not after the step, so the
                # final window's gradients survive for grad_norm_summary().
                self.optimizer.zero_grad(set_to_none=True)
            with autocast(self.device.type, enabled=self.mixed_precision):
                logits = self._forward(inputs)
                loss = self.criterion(logits, labels)
                if hasattr(self.model, "auxiliary_losses"):
                    for name, auxiliary_loss in self.model.auxiliary_losses().items():
                        loss = loss + float(
                            self.auxiliary_loss_weights.get(name, 0.0)
                        ) * auxiliary_loss
                if hasattr(self.model, "supervised_auxiliary_losses"):
                    for name, auxiliary_loss in self.model.supervised_auxiliary_losses(labels).items():
                        loss = loss + float(
                            self.auxiliary_loss_weights.get(name, 0.0)
                        ) * auxiliary_loss
            if not torch.isfinite(loss):
                # Drop the whole accumulation window: its partial gradients are
                # unusable once one micro-batch has gone non-finite.
                self.nonfinite_batches += 1
                self.optimizer.zero_grad(set_to_none=True)
                pending = 0
                logger.warning("Rejected non-finite loss; retaining last finite parameters")
                continue
            self.scaler.scale(loss / self.accumulation_steps).backward()
            total_loss += loss.item() * labels.size(0)
            n += labels.size(0)
            pending += 1
            if pending < self.accumulation_steps and index + 1 < batches:
                continue
            self.scaler.unscale_(self.optimizer)
            gradients = [
                parameter.grad
                for parameter in self.model.parameters()
                if parameter.grad is not None
            ]
            if any(not torch.isfinite(gradient).all() for gradient in gradients):
                self.nonfinite_batches += 1
                self.optimizer.zero_grad(set_to_none=True)
                self.scaler.update()
                pending = 0
                logger.warning("Rejected non-finite gradients; retaining last finite parameters")
                continue
            nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            pending = 0
        if n == 0:
            raise RuntimeError("All training batches produced non-finite values")
        return total_loss / n

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        self.model.eval()
        all_logits, all_labels = [], []
        total_loss, n = 0.0, 0
        for inputs, labels in self.val_loader:
            inputs = self._move_inputs(inputs)
            labels = labels.to(self.device, non_blocking=True)
            with autocast(self.device.type, enabled=self.mixed_precision):
                logits = self._forward(inputs)
                loss = self.criterion(logits, labels)
            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())
            total_loss += loss.item() * labels.size(0)
            n += labels.size(0)

        all_logits = torch.cat(all_logits)
        all_labels = torch.cat(all_labels)
        metrics = compute_metrics(all_logits, all_labels, threshold=self.threshold)
        metrics["val_loss"] = total_loss / n
        return metrics

    def save_checkpoint(self, epoch: int, metrics: Dict[str, float], tag: str = "best"):
        path = self.checkpoint_dir / f"{self.checkpoint_prefix}_{tag}.pt"
        # Stamped at save time rather than construction so the parameter census
        # reflects the freeze/unfreeze state actually in force for this epoch.
        identity = build_identity(
            self.model, self.config, self.config.get("_config_path")
        )
        identity["run"]["epoch"] = int(epoch)
        identity["run"]["tag"] = tag
        torch.save(
            {
                "epoch": epoch,
                "identity": identity,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "scaler_state_dict": self.scaler.state_dict(),
                "best_val_auc": self.best_val_auc,
                "final_classifier_unfrozen": self.final_classifier_unfrozen,
                "nonfinite_batches": self.nonfinite_batches,
                "history": self.history,
                "metrics": metrics,
            },
            path,
        )
        logger.info("Saved checkpoint -> %s", path)

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt:
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        self.best_val_auc = ckpt.get("best_val_auc", 0.0)
        self.final_classifier_unfrozen = ckpt.get("final_classifier_unfrozen", False)
        self.nonfinite_batches = ckpt.get("nonfinite_batches", 0)
        self.history = ckpt.get("history", self.history)
        self.start_epoch = ckpt.get("epoch", 0) + 1
        logger.info("Loaded checkpoint from %s (epoch %d)", path, ckpt["epoch"])
        return ckpt

    # ------------------------------------------------------------------

    def fit(self):
        """Run full training loop with early stopping."""
        logger.info("Starting training on %s for %d epochs", self.device, self.epochs)
        if self.start_epoch == 1 and self.validate_before_training:
            val_metrics = self.validate()
            self.best_val_auc = val_metrics["auc_roc"]
            logger.info(
                "Epoch 0/%d | val_loss=%.4f | auc=%.4f | f1=%.4f | acc=%.4f",
                self.epochs,
                val_metrics["val_loss"],
                val_metrics["auc_roc"],
                val_metrics["f1"],
                val_metrics["accuracy"],
            )
            self.save_checkpoint(0, val_metrics, tag="best")
        for epoch in range(self.start_epoch, self.epochs + 1):
            t0 = time.time()
            train_loss = self.train_epoch(epoch)
            if hasattr(self.model, "grad_norm_summary"):
                logger.info("Diagnostics: %s", self.model.grad_norm_summary())
            val_metrics = self.validate()
            self.scheduler.step()

            if (
                self.unfreeze_final_classifier_on_improvement
                and not self.final_classifier_unfrozen
                and epoch >= self.quantum_warmup_epochs
                and val_metrics["auc_roc"] >= self.classifier_unfreeze_auc
            ):
                self.final_classifier_unfrozen = True
                logger.info(
                    "Validation AUC %.4f reached %.4f; unfreezing final classifier layer",
                    val_metrics["auc_roc"],
                    self.classifier_unfreeze_auc,
                )

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_metrics["val_loss"])
            self.history["val_auc"].append(val_metrics["auc_roc"])
            self.history["val_f1"].append(val_metrics["f1"])
            self.history["val_acc"].append(val_metrics["accuracy"])

            elapsed = time.time() - t0
            logger.info(
                "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | "
                "auc=%.4f | f1=%.4f | acc=%.4f | %.1fs",
                epoch, self.epochs,
                train_loss, val_metrics["val_loss"],
                val_metrics["auc_roc"], val_metrics["f1"], val_metrics["accuracy"],
                elapsed,
            )

            # Checkpoint best model
            if val_metrics["auc_roc"] > self.best_val_auc + self.early_stopping_min_delta:
                self.best_val_auc = val_metrics["auc_roc"]
                self.save_checkpoint(epoch, val_metrics, tag="best")
                self._no_improve = 0
            elif epoch > self.quantum_warmup_epochs:
                self._no_improve += 1
            else:
                self._no_improve = 0

            # Periodic checkpoint
            if epoch % 10 == 0:
                self.save_checkpoint(epoch, val_metrics, tag=f"epoch{epoch}")

            # Early stopping
            if self._no_improve >= self.patience:
                logger.info("Early stopping at epoch %d (no improvement for %d epochs)", epoch, self.patience)
                break

        logger.info("Training complete. Best val AUC: %.4f", self.best_val_auc)
        return self.history
