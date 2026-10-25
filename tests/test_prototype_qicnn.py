import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from model.prototype_qicnn import (
    PrototypeQuantumExpert,
    PrototypeStateBank,
    QuantumPrototypeQICNN,
    direct_frequency_tokens,
)
from train import build_model


def test_direct_frequency_tokens_are_image_derived_and_finite():
    constant = torch.zeros(1, 3, 32, 32)
    checkerboard = ((torch.arange(32)[:, None] + torch.arange(32)[None, :]) % 2).float()
    checkerboard = checkerboard.expand(1, 3, 32, 32)
    constant_tokens = direct_frequency_tokens(constant, output_dim=16)
    checkerboard_tokens = direct_frequency_tokens(checkerboard, output_dim=16)
    assert constant_tokens.shape == (1, 6, 16)
    assert torch.isfinite(checkerboard_tokens).all()
    assert not torch.allclose(constant_tokens, checkerboard_tokens)


def test_quantum_prototypes_are_normalized_distinct_and_trainable():
    bank = PrototypeStateBank(n_qubits=4, n_layers=2, num_classes=2)
    states = bank()
    assert states.shape == (2, 16)
    assert torch.allclose(states.abs().square().sum(dim=-1), torch.ones(2), atol=1e-5)
    assert not torch.allclose(states[0], states[1])
    states.real.sum().backward()
    assert bank.weights.grad is not None
    assert bank.weights.grad.abs().sum() > 0


def test_prototype_expert_outputs_fidelities_and_gradients():
    expert = PrototypeQuantumExpert(
        input_dim=16,
        subspace_dim=8,
        n_qubits=4,
        n_layers=2,
        num_classes=2,
    )
    states, fidelities = expert(torch.randn(2, 5, 16))
    assert states.shape == (2, 5, 16)
    assert fidelities.shape == (2, 5, 2)
    assert ((fidelities >= 0) & (fidelities <= 1)).all()
    fidelities.sum().backward()
    assert expert.encoder.weights.grad is not None
    assert expert.prototypes.weights.grad is not None


class TestQuantumPrototypeQICNN:
    def _model(self):
        return QuantumPrototypeQICNN(
            backbone_name="custom",
            pretrained=False,
            channels=[8, 16],
            n_qubits=4,
            n_quantum_layers=2,
            n_experts=2,
            subspace_dim=8,
            patch_grid=3,
            routing_warmup_epochs=1,
        )

    def test_extracts_nine_spatial_and_six_frequency_tokens(self):
        model = self._model()
        global_features, tokens = model.extract_backbone_features(torch.randn(2, 3, 32, 32))
        assert global_features.shape == (2, 16)
        assert tokens.shape == (2, 15, 16)

    def test_fidelity_logits_and_metric_losses_drive_quantum_parameters(self):
        model = self._model()
        global_features = torch.randn(2, 16)
        tokens = torch.randn(2, 15, 16)
        labels = torch.tensor([0, 1])
        logits = model.forward_from_features(global_features, tokens)
        losses = model.supervised_auxiliary_losses(labels)
        assert logits.shape == (2, 2)
        assert set(losses) == {"quantum_metric", "prototype_separation"}
        total = torch.nn.functional.cross_entropy(logits, labels) + sum(losses.values())
        total.backward()
        assert model.experts[0].encoder.weights.grad is not None
        assert model.experts[0].prototypes.weights.grad is not None
        assert model.experts[0].observable_attention.weight.grad is not None

    def test_router_changes_from_dense_to_top_two_after_warmup(self):
        model = QuantumPrototypeQICNN(
            backbone_name="custom",
            pretrained=False,
            channels=[8, 16],
            n_qubits=4,
            n_quantum_layers=1,
            n_experts=4,
            subspace_dim=4,
            patch_grid=3,
            routing_warmup_epochs=1,
        )
        tokens = torch.randn(2, 15, 16)
        model.train()
        model.set_training_epoch(1)
        dense = model.routing_weights(tokens)
        assert (dense > 0).sum(dim=-1).min() == 4
        model.set_training_epoch(2)
        sparse = model.routing_weights(tokens)
        assert (sparse > 0).sum(dim=-1).max() == 2

    def test_zero_quantum_gate_recovers_baseline_logits(self):
        model = self._model().eval()
        global_features = torch.randn(2, 16)
        tokens = torch.randn(2, 15, 16)
        with torch.no_grad():
            model.quantum_gate_logit.fill_(-30.0)
            expected = model.baseline_logits(global_features)
            actual = model.forward_from_features(global_features, tokens)
        assert torch.allclose(actual, expected, atol=1e-5)

    def test_build_model_selects_prototype_variant(self):
        model = build_model({
            "model": {
                "variant": "quantum_prototype",
                "backbone": "custom",
                "pretrained": False,
                "cnn_channels": [8, 16],
            },
            "quantum": {
                "n_qubits": 4,
                "n_layers": 1,
                "n_experts": 2,
                "subspace_dim": 8,
                "patch_grid": 3,
            },
        })
        assert isinstance(model, QuantumPrototypeQICNN)
