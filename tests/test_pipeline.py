"""
Unit tests for QICNN pipeline components.
Tests run on CPU with minimal qubits to stay fast.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

# Allow imports from src/
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from quantum.quantum_preprocessing import (
    AmplitudeEncoder,
    AngleEncoder,
    VariationalQuantumLayer,
    QuantumFeatureMap,
)
from model.qicnn import (
    ChannelAttention,
    ClassicalCNN,
    SpatialAttention,
    ResidualBlock,
    CNNBackbone,
    DetailPreservingResNet18,
    QICNN,
)
from model.spatial_qicnn import (
    LayerwiseClassicalStateEncoder,
    LayerwiseQuantumStateEncoder,
    QuantumExpert,
    SpatialFrequencyQICNN,
    quantum_fidelity_matrix,
    quantum_observables,
)
from utils.metrics import compute_metrics, compute_confusion_matrix
from utils.config import load_config, merge_configs
from utils.trainer import Trainer
from train import build_model
from train_sequence import load_shared_weights


# ---------------------------------------------------------------------------
# Quantum preprocessing tests
# ---------------------------------------------------------------------------

class TestAmplitudeEncoder:
    def test_output_shape(self):
        enc = AmplitudeEncoder(n_qubits=4)
        feat = torch.randn(16)
        out = enc.encode(feat)
        assert out.shape == (4,), f"Expected (4,), got {out.shape}"

    def test_output_range(self):
        enc = AmplitudeEncoder(n_qubits=4)
        feat = torch.randn(16)
        out = enc.encode(feat)
        assert (out >= -1.0).all() and (out <= 1.0).all()


class TestAngleEncoder:
    def test_output_shape(self):
        enc = AngleEncoder(n_qubits=4)
        feat = torch.randn(8)
        out = enc.encode(feat)
        assert out.shape == (4,)

    def test_output_range(self):
        enc = AngleEncoder(n_qubits=4)
        out = enc.encode(torch.zeros(8))
        assert (out >= -1.0).all() and (out <= 1.0).all()


class TestVariationalQuantumLayer:
    def test_forward_shape(self):
        vql = VariationalQuantumLayer(n_qubits=4, n_layers=1)
        x = torch.randn(2, 4)
        out = vql(x)
        # Z measurements + ring ZZ correlators -> 2 * n_qubits
        assert out.shape == (2, 8), f"Expected (2,8), got {out.shape}"

    def test_gradients(self):
        vql = VariationalQuantumLayer(n_qubits=4, n_layers=1)
        x = torch.randn(1, 4)
        out = vql(x)
        loss = out.sum()
        loss.backward()
        assert vql.weights.grad is not None

    def test_batch_matches_single(self):
        torch.manual_seed(0)
        vql = VariationalQuantumLayer(n_qubits=4, n_layers=2)
        x = torch.randn(3, 4)
        batched = vql(x)
        singles = torch.stack([vql(x[i]) for i in range(3)])
        assert torch.allclose(batched, singles, atol=1e-5)

    def test_invalid_encoding(self):
        with pytest.raises(ValueError):
            VariationalQuantumLayer(n_qubits=4, encoding="bogus")


class TestQuantumFeatureMap:
    def test_angle_output_shape(self):
        qfm = QuantumFeatureMap(input_dim=16, n_qubits=4, n_layers=1, encoding="angle")
        x = torch.randn(2, 16)
        out = qfm(x)
        assert out.shape == (2, 8), f"Expected (2,8), got {out.shape}"

    def test_amplitude_output_shape(self):
        qfm = QuantumFeatureMap(input_dim=16, n_qubits=4, n_layers=1, encoding="amplitude")
        x = torch.randn(2, 16)
        out = qfm(x)
        # 2 * n_qubits measurements + log-norm scalar
        assert out.shape == (2, 9), f"Expected (2,9), got {out.shape}"

    def test_amplitude_gradients(self):
        qfm = QuantumFeatureMap(input_dim=16, n_qubits=4, n_layers=1, encoding="amplitude")
        out = qfm(torch.randn(2, 16))
        out.sum().backward()
        assert qfm.projection[0].weight.grad is not None
        assert qfm.vql.weights.grad is not None

    def test_invalid_encoding(self):
        with pytest.raises(ValueError):
            QuantumFeatureMap(input_dim=16, n_qubits=4, encoding="bogus")


class TestLayerwiseQuantumStates:
    def test_state_shape_normalization_and_gradients(self):
        encoder = LayerwiseQuantumStateEncoder(n_qubits=4, n_layers=2, input_features=6)
        layer_inputs = torch.randn(3, 2, 6)
        states = encoder(layer_inputs)
        assert states.shape == (3, 16)
        assert torch.allclose(states.abs().square().sum(dim=-1), torch.ones(3), atol=1e-5)
        states.real.sum().backward()
        assert encoder.weights.grad is not None
        assert encoder.weights.grad.abs().sum() > 0

    def test_variational_blocks_start_as_identity(self):
        encoder = LayerwiseQuantumStateEncoder(n_qubits=4, n_layers=2, input_features=6)
        assert torch.count_nonzero(encoder.weights) == 0

    def test_expert_has_trainable_angle_scales(self):
        expert = QuantumExpert(
            input_dim=16, subspace_dim=6, n_qubits=4, n_layers=2,
            device_name="default.qubit",
        )
        assert expert.angle_scales.shape == (2, 6)
        assert expert.angle_scales.requires_grad

    def test_fidelity_is_symmetric_with_unit_diagonal(self):
        states = torch.randn(2, 4, 8, dtype=torch.complex64)
        states = states / states.norm(dim=-1, keepdim=True)
        fidelity = quantum_fidelity_matrix(states)
        assert fidelity.shape == (2, 4, 4)
        assert torch.allclose(fidelity, fidelity.transpose(1, 2), atol=1e-6)
        assert torch.allclose(fidelity.diagonal(dim1=1, dim2=2), torch.ones(2, 4), atol=1e-5)

    def test_pauli_y_known_state(self):
        state = torch.tensor([[1.0, 1j]], dtype=torch.complex64) / np.sqrt(2.0)
        observables = quantum_observables(state, n_qubits=1)
        assert observables[0, 0].item() == pytest.approx(0.0, abs=1e-6)
        assert observables[0, 1].item() == pytest.approx(1.0, abs=1e-6)
        assert observables[0, 2].item() == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Model architecture tests
# ---------------------------------------------------------------------------

class TestAttentionBlocks:
    def test_channel_attention(self):
        ca = ChannelAttention(channels=32)
        x = torch.randn(2, 32, 8, 8)
        out = ca(x)
        assert out.shape == x.shape

    def test_spatial_attention(self):
        sa = SpatialAttention()
        x = torch.randn(2, 64, 8, 8)
        out = sa(x)
        assert out.shape == x.shape


class TestResidualBlock:
    def test_same_channels(self):
        block = ResidualBlock(32, 32)
        x = torch.randn(2, 32, 16, 16)
        assert block(x).shape == (2, 32, 16, 16)

    def test_downsample(self):
        block = ResidualBlock(32, 64, stride=2)
        x = torch.randn(2, 32, 16, 16)
        assert block(x).shape == (2, 64, 8, 8)


class TestCNNBackbone:
    def test_output_dim(self):
        backbone = CNNBackbone(channels=[8, 16, 32])
        x = torch.randn(2, 3, 64, 64)
        out = backbone(x)
        assert out.shape == (2, 32), f"Expected (2,32), got {out.shape}"

    def test_preserves_spatial_detail(self):
        backbone = CNNBackbone(channels=[8, 16, 32], stage_strides=[1, 2])
        feature_map = backbone.forward_feature_map(torch.randn(2, 3, 64, 64))
        assert feature_map.shape == (2, 32, 32, 32)

    def test_invalid_stage_strides(self):
        with pytest.raises(ValueError):
            CNNBackbone(channels=[8, 16, 32], stage_strides=[1])

    def test_resnet_preserves_feature_grid(self):
        backbone = DetailPreservingResNet18(pretrained=False)
        feature_map = backbone.forward_feature_map(torch.randn(1, 3, 64, 64))
        assert feature_map.shape == (1, 512, 16, 16)


class TestClassicalCNN:
    def test_forward_shape(self):
        model = ClassicalCNN(
            num_classes=2,
            backbone_name="custom",
            channels=[8, 16],
            dropout=0.1,
        )
        assert model(torch.randn(2, 3, 32, 32)).shape == (2, 2)

    def test_build_model_selects_classical_variant(self):
        model = build_model({
            "model": {
                "variant": "classical",
                "backbone": "custom",
                "pretrained": False,
                "cnn_channels": [8, 16],
            }
        })
        assert isinstance(model, ClassicalCNN)

    def test_shared_weights_initialize_quantum_model(self, tmp_path):
        baseline = ClassicalCNN(
            backbone_name="custom", pretrained=False, channels=[8, 16]
        )
        quantum = QICNN(
            backbone_name="custom", pretrained=False, channels=[8, 16],
            n_qubits=4, n_quantum_layers=1,
        )
        with torch.no_grad():
            baseline.backbone.features[0].weight.fill_(0.125)
        checkpoint = tmp_path / "baseline.pt"
        torch.save({"model_state_dict": baseline.state_dict()}, checkpoint)
        transferred = load_shared_weights(quantum, checkpoint)
        assert transferred > 0
        assert torch.allclose(
            quantum.backbone.features[0].weight,
            baseline.backbone.features[0].weight,
        )


class TestQICNN:
    """Full end-to-end forward pass with tiny config."""

    def _make_model(self):
        return QICNN(
            num_classes=2,
            image_size=32,
            channels=[8, 16],
            n_qubits=4,
            n_quantum_layers=1,
            encoding="angle",
            dropout=0.1,
        )

    def test_forward_shape(self):
        model = self._make_model()
        x = torch.randn(2, 3, 32, 32)
        out = model(x)
        assert out.shape == (2, 2), f"Expected (2,2), got {out.shape}"

    def test_extract_features(self):
        model = self._make_model()
        x = torch.randn(2, 3, 32, 32)
        feat = model.extract_features(x)
        # gated fusion keeps the CNN feature dimension
        assert feat.shape == (2, model.backbone.out_dim)

    def test_no_nan(self):
        model = self._make_model()
        x = torch.randn(2, 3, 32, 32)
        out = model(x)
        assert not torch.isnan(out).any()

    def test_alpha_init_zero(self):
        model = self._make_model()
        assert model.alpha.item() == 0.0

    def test_configurable_alpha_initialization(self):
        model = QICNN(
            channels=[8, 16], n_qubits=4, n_quantum_layers=1,
            initial_alpha=0.05,
        )
        assert model.alpha.item() == pytest.approx(0.05)

    def test_gradient_flow(self):
        model = self._make_model()
        x = torch.randn(2, 3, 32, 32)
        y = torch.tensor([0, 1])
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        first_conv = model.backbone.features[0]
        assert first_conv.weight.grad is not None
        assert first_conv.weight.grad.abs().sum() > 0
        assert model.quantum_map.vql.weights.grad is not None
        assert model.alpha.grad is not None


class TestSpatialFrequencyQICNN:
    def _make_model(self):
        return SpatialFrequencyQICNN(
            num_classes=2,
            backbone_name="custom",
            pretrained=False,
            channels=[8, 16],
            n_qubits=4,
            n_quantum_layers=2,
            n_experts=2,
            subspace_dim=8,
            patch_grid=2,
            dropout=0.1,
        )

    def test_backbone_descriptors_preserve_spatial_and_frequency_regions(self):
        model = self._make_model()
        global_features, tokens = model.extract_backbone_features(torch.randn(2, 3, 32, 32))
        assert global_features.shape == (2, 16)
        assert tokens.shape == (2, 7, 16)

    def test_forward_from_cached_features(self):
        model = self._make_model()
        global_features = torch.randn(2, 16)
        tokens = torch.randn(2, 7, 16)
        logits = model.forward_from_features(global_features, tokens)
        assert logits.shape == (2, 2)
        loss = logits.sum()
        loss.backward()
        assert model.experts[0].encoder.weights.grad is not None
        assert model.spatial_gate[-1].weight.grad is not None

    def test_image_forward_and_diagnostics(self):
        model = self._make_model()
        logits = model(torch.randn(2, 3, 32, 32))
        assert logits.shape == (2, 2)
        assert not torch.isnan(logits).any()
        assert set(model.gate_values()) == {"spatial_gate", "frequency_gate"}

    def test_eight_experts_use_orthogonal_twelve_feature_subspaces(self):
        model = SpatialFrequencyQICNN(
            backbone_name="resnet18_detail", pretrained=False,
            n_qubits=8, n_quantum_layers=2, n_experts=8, subspace_dim=12,
        )
        assert len(model.experts) == 8
        assert all(expert.subspace.out_features == 12 for expert in model.experts)
        assert len({id(expert.encoder.weights) for expert in model.experts}) == 8
        basis = torch.cat([expert.subspace.weight for expert in model.experts], dim=0)
        gram = basis @ basis.transpose(0, 1)
        assert torch.allclose(gram, torch.eye(96), atol=1e-5)

    def test_routing_losses_and_region_gates_are_active(self):
        model = self._make_model()
        model.forward_from_features(torch.randn(2, 16), torch.randn(2, 7, 16))
        losses = model.auxiliary_losses()
        assert set(losses) == {"router_balance", "subspace_diversity"}
        assert all(torch.isfinite(value) and value >= 0 for value in losses.values())
        assert hasattr(model, "spatial_region_gate")
        assert hasattr(model, "frequency_region_gate")

    def test_build_model_selects_spatial_frequency_variant(self):
        model = build_model({
            "model": {
                "variant": "quantum_spatial_frequency",
                "backbone": "custom",
                "pretrained": False,
                "cnn_channels": [8, 16],
            },
            "quantum": {
                "n_qubits": 4, "n_layers": 1, "n_experts": 2,
                "subspace_dim": 8,
            },
        })
        assert isinstance(model, SpatialFrequencyQICNN)

    def test_classical_moe_matches_quantum_parameters_and_backpropagates(self):
        quantum_model = self._make_model()
        classical_model = SpatialFrequencyQICNN(
            num_classes=2,
            backbone_name="custom",
            pretrained=False,
            channels=[8, 16],
            n_qubits=4,
            n_quantum_layers=2,
            n_experts=2,
            subspace_dim=8,
            patch_grid=2,
            dropout=0.1,
            expert_type="classical",
        )
        assert sum(p.numel() for p in classical_model.parameters()) == sum(
            p.numel() for p in quantum_model.parameters()
        )
        assert all(
            isinstance(expert.encoder, LayerwiseClassicalStateEncoder)
            for expert in classical_model.experts
        )

        logits = classical_model.forward_from_features(
            torch.randn(2, 16), torch.randn(2, 7, 16)
        )
        torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
        assert classical_model.experts[0].encoder.weights.grad is not None
        assert classical_model.experts[0].encoder.weights.grad.abs().sum() > 0

    def test_build_model_selects_classical_moe_variant(self):
        model = build_model({
            "model": {
                "variant": "classical_moe",
                "backbone": "custom",
                "pretrained": False,
                "cnn_channels": [8, 16],
            },
            "quantum": {
                "n_qubits": 4, "n_layers": 1, "n_experts": 2,
                "subspace_dim": 8,
            },
        })
        assert isinstance(model, SpatialFrequencyQICNN)
        assert model.expert_type == "classical"


class TestQuantumTuningSchedule:
    def test_validate_before_training_saves_epoch_zero_checkpoint(self, tmp_path, monkeypatch):
        model = torch.nn.Linear(2, 2)
        dataset = TensorDataset(
            torch.randn(4, 2), torch.tensor([0, 1, 0, 1])
        )
        loader = DataLoader(dataset, batch_size=2)
        config = {
            "training": {
                "epochs": 1,
                "warmup_epochs": 0,
                "validate_before_training": True,
                "early_stopping_min_delta": 1.0,
            },
            "paths": {"checkpoint_dir": str(tmp_path)},
        }
        trainer = Trainer(model, loader, loader, config, device=torch.device("cpu"))
        metrics = {
            "val_loss": 0.4,
            "auc_roc": 0.8,
            "f1": 0.75,
            "accuracy": 0.75,
        }
        monkeypatch.setattr(trainer, "validate", lambda: metrics)

        def train_epoch(epoch):
            trainer.optimizer.zero_grad()
            trainer.optimizer.step()
            return 0.3

        monkeypatch.setattr(trainer, "train_epoch", train_epoch)

        trainer.fit()

        checkpoint = torch.load(
            tmp_path / "qicnn_best.pt", map_location="cpu", weights_only=True
        )
        assert checkpoint["epoch"] == 0
        assert checkpoint["metrics"]["auc_roc"] == pytest.approx(0.8)

    def test_quantum_warmup_freezes_baseline_then_unfreezes_head(self, tmp_path):
        model = QICNN(
            channels=[8, 16], n_qubits=4, n_quantum_layers=1,
            initial_alpha=0.05,
        )
        dataset = TensorDataset(
            torch.randn(4, 3, 32, 32), torch.tensor([0, 1, 0, 1])
        )
        loader = DataLoader(dataset, batch_size=2)
        config = {
            "training": {
                "epochs": 5,
                "warmup_epochs": 0,
                "quantum_warmup_epochs": 2,
                "freeze_backbone": True,
                "learning_rate": 1e-4,
                "quantum_projection_learning_rate": 3e-4,
                "circuit_learning_rate": 5e-3,
                "gate_learning_rate": 1e-2,
            },
            "paths": {"checkpoint_dir": str(tmp_path)},
        }
        trainer = Trainer(model, loader, loader, config, device=torch.device("cpu"))

        trainer._set_trainable_stage(epoch=1)
        assert not any(parameter.requires_grad for parameter in model.backbone.parameters())
        assert not any(parameter.requires_grad for parameter in model.classifier.parameters())
        assert all(parameter.requires_grad for parameter in model.quantum_map.parameters())
        assert model.alpha.requires_grad

        trainer._set_trainable_stage(epoch=3)
        assert not any(parameter.requires_grad for parameter in model.backbone.parameters())
        assert all(parameter.requires_grad for parameter in model.classifier.parameters())
        assert all(parameter.requires_grad for parameter in model.quantum_map.parameters())

        learning_rates = {group["name"]: group["lr"] for group in trainer.optimizer.param_groups}
        assert learning_rates["quantum_projection"] == pytest.approx(3e-4)
        assert learning_rates["circuit"] == pytest.approx(5e-3)
        assert learning_rates["gate"] == pytest.approx(1e-2)

    def test_only_final_classifier_layer_unfreezes(self, tmp_path):
        model = SpatialFrequencyQICNN(
            backbone_name="custom", pretrained=False, channels=[8, 16],
            n_qubits=4, n_quantum_layers=1, n_experts=2, subspace_dim=8,
        )
        dataset = TensorDataset(
            torch.randn(4, 3, 32, 32), torch.tensor([0, 1, 0, 1])
        )
        loader = DataLoader(dataset, batch_size=2)
        config = {
            "training": {
                "epochs": 3, "warmup_epochs": 0, "freeze_backbone": True,
                "freeze_head": True, "unfreeze_final_classifier_on_improvement": True,
            },
            "paths": {"checkpoint_dir": str(tmp_path)},
        }
        trainer = Trainer(model, loader, loader, config, device=torch.device("cpu"))
        trainer.final_classifier_unfrozen = True
        trainer._set_trainable_stage(epoch=2)
        assert all(parameter.requires_grad for parameter in model.classifier[-1].parameters())
        assert not any(
            parameter.requires_grad
            for layer in list(model.classifier.children())[:-1]
            for parameter in layer.parameters()
        )

    def test_nonfinite_batch_does_not_modify_parameters(self, tmp_path):
        model = torch.nn.Linear(2, 2)
        original = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        dataset = TensorDataset(
            torch.full((2, 2), float("nan")), torch.tensor([0, 1])
        )
        loader = DataLoader(dataset, batch_size=2)
        config = {
            "training": {"epochs": 1, "warmup_epochs": 0},
            "paths": {"checkpoint_dir": str(tmp_path)},
        }
        trainer = Trainer(model, loader, loader, config, device=torch.device("cpu"))
        with pytest.raises(RuntimeError, match="non-finite"):
            trainer.train_epoch()
        assert trainer.nonfinite_batches == 1
        for name, parameter in model.named_parameters():
            assert torch.equal(parameter, original[name])


class TestGradientAccumulation:
    """Accumulation lets the end-to-end configs keep an effective batch of 64
    on a card that only fits 16 once the trunk is unfrozen."""

    def _config(self, tmp_path, batch_size, accumulation):
        return {
            "training": {
                "epochs": 1, "warmup_epochs": 0, "batch_size": batch_size,
                "learning_rate": 1e-2, "mixed_precision": False,
                "gradient_clip": 1e9,  # off, so the comparison is exact
                "gradient_accumulation_steps": accumulation,
            },
            "paths": {"checkpoint_dir": str(tmp_path)},
        }

    def _run(self, tmp_path, batch_size, accumulation, samples=64):
        torch.manual_seed(0)
        model = torch.nn.Sequential(
            torch.nn.Linear(12, 32), torch.nn.Tanh(), torch.nn.Linear(32, 2)
        )
        torch.manual_seed(1)
        dataset = TensorDataset(torch.randn(samples, 12), torch.randint(0, 2, (samples,)))
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        trainer = Trainer(
            model, loader, loader, self._config(tmp_path, batch_size, accumulation),
            device=torch.device("cpu"),
        )
        loss = trainer.train_epoch(1)
        return model, trainer, loss

    def test_accumulated_step_matches_full_batch(self, tmp_path):
        full, _, full_loss = self._run(tmp_path, 64, 1)
        accumulated, _, accumulated_loss = self._run(tmp_path, 16, 4)
        assert accumulated_loss == pytest.approx(full_loss, abs=1e-6)
        for expected, actual in zip(full.parameters(), accumulated.parameters()):
            assert torch.allclose(expected, actual, atol=1e-6)

    def test_accumulation_differs_from_stepping_every_micro_batch(self, tmp_path):
        accumulated, _, _ = self._run(tmp_path, 16, 4)
        stepped, _, _ = self._run(tmp_path, 16, 1)
        assert not all(
            torch.allclose(expected, actual, atol=1e-6)
            for expected, actual in zip(accumulated.parameters(), stepped.parameters())
        )

    def test_gradients_survive_epoch_for_diagnostics(self, tmp_path):
        model, _, _ = self._run(tmp_path, 16, 4)
        assert any(
            parameter.grad is not None and parameter.grad.abs().sum() > 0
            for parameter in model.parameters()
        )

    def test_trailing_partial_window_still_steps(self, tmp_path):
        torch.manual_seed(0)
        model = torch.nn.Linear(12, 2)
        before = [parameter.detach().clone() for parameter in model.parameters()]
        dataset = TensorDataset(torch.randn(40, 12), torch.randint(0, 2, (40,)))
        loader = DataLoader(dataset, batch_size=16, shuffle=False)
        trainer = Trainer(
            model, loader, loader, self._config(tmp_path, 16, 4), device=torch.device("cpu")
        )
        trainer.train_epoch(1)
        assert any(
            not torch.equal(original, parameter)
            for original, parameter in zip(before, model.parameters())
        )

    def test_default_is_single_step(self, tmp_path):
        _, trainer, _ = self._run(tmp_path, 16, 1)
        assert trainer.accumulation_steps == 1


# ---------------------------------------------------------------------------
# Metrics tests
# ---------------------------------------------------------------------------

class TestMetrics:
    def _sample_data(self, n=20):
        labels = torch.tensor([0] * 10 + [1] * 10)
        logits = torch.randn(n, 2)
        # Force correct predictions by bumping the right class
        for i in range(n):
            logits[i, labels[i]] += 2.0
        return logits, labels

    def test_keys_present(self):
        logits, labels = self._sample_data()
        metrics = compute_metrics(logits, labels)
        for key in ["accuracy", "f1", "precision", "recall", "auc_roc"]:
            assert key in metrics

    def test_perfect_prediction(self):
        logits = torch.tensor([[10.0, 0.0], [10.0, 0.0], [0.0, 10.0], [0.0, 10.0]])
        labels = torch.tensor([0, 0, 1, 1])
        m = compute_metrics(logits, labels)
        assert m["accuracy"] == pytest.approx(1.0)
        assert m["auc_roc"] == pytest.approx(1.0)

    def test_confusion_matrix_shape(self):
        logits = torch.randn(10, 2)
        labels = torch.randint(0, 2, (10,))
        cm = compute_confusion_matrix(logits, labels)
        assert cm.shape == (2, 2)


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------

class TestConfig:
    def test_load_config(self, tmp_path):
        cfg_file = tmp_path / "test.yaml"
        cfg_file.write_text("model:\n  num_classes: 2\ntraining:\n  epochs: 10\n")
        cfg = load_config(str(cfg_file))
        assert cfg["model"]["num_classes"] == 2
        assert cfg["training"]["epochs"] == 10

    def test_merge_configs(self):
        base = {"a": 1, "b": {"x": 10, "y": 20}}
        override = {"b": {"y": 99}, "c": 3}
        result = merge_configs(base, override)
        assert result["b"]["y"] == 99
        assert result["b"]["x"] == 10
        assert result["c"] == 3
