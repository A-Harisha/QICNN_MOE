"""Quantum-prototype mixture-of-experts image classifier."""

import math

import pennylane as qml
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.qicnn import _build_classifier, build_backbone
from model.spatial_qicnn import (
    LayerwiseQuantumStateEncoder,
    quantum_fidelity_matrix,
    quantum_observables,
)


def _factor_pair(size: int) -> tuple[int, int]:
    height = int(math.sqrt(size))
    while height > 1 and size % height:
        height -= 1
    return height, size // height


def direct_frequency_tokens(images: torch.Tensor, output_dim: int) -> torch.Tensor:
    """Return low/mid/high FFT and horizontal/vertical/diagonal Haar tokens."""
    grayscale = 0.2989 * images[:, 0] + 0.5870 * images[:, 1] + 0.1140 * images[:, 2]
    spectrum = torch.fft.rfft2(grayscale.float(), norm="ortho")
    magnitude = torch.log1p(spectrum.abs())
    magnitude = torch.fft.fftshift(magnitude, dim=(-2,))
    height, width = magnitude.shape[-2:]
    y = torch.linspace(-1.0, 1.0, height, device=images.device).view(1, height, 1)
    x = torch.linspace(0.0, 1.0, width, device=images.device).view(1, 1, width)
    radius = torch.sqrt(y.square() + x.square())
    masks = (
        radius < 0.30,
        (radius >= 0.30) & (radius < 0.65),
        radius >= 0.65,
    )
    pooled_shape = _factor_pair(output_dim)
    fft_tokens = [
        F.adaptive_avg_pool2d((magnitude * mask).unsqueeze(1), pooled_shape).flatten(1)
        for mask in masks
    ]

    even_height = grayscale.shape[-2] // 2 * 2
    even_width = grayscale.shape[-1] // 2 * 2
    values = grayscale[:, :even_height, :even_width]
    top_left = values[:, 0::2, 0::2]
    top_right = values[:, 0::2, 1::2]
    bottom_left = values[:, 1::2, 0::2]
    bottom_right = values[:, 1::2, 1::2]
    haar_bands = (
        (top_left - top_right + bottom_left - bottom_right).abs() * 0.5,
        (top_left + top_right - bottom_left - bottom_right).abs() * 0.5,
        (top_left - top_right - bottom_left + bottom_right).abs() * 0.5,
    )
    haar_tokens = [
        F.adaptive_avg_pool2d(band.unsqueeze(1), pooled_shape).flatten(1)
        for band in haar_bands
    ]
    return torch.stack(fft_tokens + haar_tokens, dim=1)


class PrototypeStateBank(nn.Module):
    """Circuit-prepared trainable class prototype states."""

    def __init__(
        self,
        n_qubits: int = 8,
        n_layers: int = 2,
        num_classes: int = 2,
        device_name: str = "default.qubit",
    ):
        super().__init__()
        weights = 0.05 * torch.randn(num_classes, n_layers, n_qubits, 3)
        if num_classes > 1:
            weights[:, 0, 0, 1] += torch.linspace(0.0, math.pi / 2, num_classes)
        self.weights = nn.Parameter(weights)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.num_classes = num_classes
        device = qml.device(device_name, wires=n_qubits)

        @qml.qnode(device, interface="torch", diff_method="best")
        def circuit(parameters):
            for layer in range(n_layers):
                for wire in range(n_qubits):
                    qml.Rot(
                        parameters[:, layer, wire, 0],
                        parameters[:, layer, wire, 1],
                        parameters[:, layer, wire, 2],
                        wires=wire,
                    )
                distance = 1 if layer % 2 == 0 or n_qubits < 3 else 2
                for wire in range(n_qubits):
                    qml.CNOT(wires=(wire, (wire + distance) % n_qubits))
            return qml.state()

        self.circuit = circuit

    def forward(self) -> torch.Tensor:
        output_device = self.weights.device
        states = self.circuit(self.weights.to(device="cpu", dtype=torch.float32))
        return states.to(device=output_device, dtype=torch.complex64)


class PrototypeQuantumExpert(nn.Module):
    """Distinct learned subspace, VQC state encoder, and quantum prototypes."""

    def __init__(
        self,
        input_dim: int,
        subspace_dim: int,
        n_qubits: int,
        n_layers: int,
        num_classes: int = 2,
        device_name: str = "default.qubit",
    ):
        super().__init__()
        self.subspace = nn.Linear(input_dim, subspace_dim, bias=False)
        self.subspace_norm = nn.LayerNorm(subspace_dim)
        self.layer_maps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(subspace_dim, subspace_dim),
                nn.LayerNorm(subspace_dim),
                nn.Tanh(),
            )
            for _ in range(n_layers)
        ])
        self.angle_scales = nn.Parameter(torch.ones(n_layers, subspace_dim))
        self.encoder = LayerwiseQuantumStateEncoder(
            n_qubits=n_qubits,
            n_layers=n_layers,
            input_features=subspace_dim,
            device_name=device_name,
        )
        self.prototypes = PrototypeStateBank(
            n_qubits=n_qubits,
            n_layers=max(2, n_layers),
            num_classes=num_classes,
            device_name=device_name,
        )
        self.observable_attention = nn.Linear(7 * n_qubits, 1, bias=False)
        nn.init.zeros_(self.observable_attention.weight)
        self._last_observable_attention = None

    def forward(self, tokens: torch.Tensor):
        batch, token_count, feature_dim = tokens.shape
        flattened = tokens.reshape(batch * token_count, feature_dim)
        subspace = self.subspace_norm(self.subspace(flattened))
        layer_inputs = torch.stack([
            math.pi * self.angle_scales[layer] * layer_map(subspace)
            for layer, layer_map in enumerate(self.layer_maps)
        ], dim=1)
        states = self.encoder(layer_inputs).reshape(batch, token_count, -1)
        prototypes = self.prototypes()
        overlaps = torch.einsum("btd,cd->btc", states.conj(), prototypes)
        observables = quantum_observables(states, self.encoder.n_qubits)
        self._last_observable_attention = torch.tanh(
            self.observable_attention(observables).squeeze(-1)
        )
        return states, overlaps.abs().square().real.clamp(0.0, 1.0)


class QuantumPrototypeQICNN(nn.Module):
    """Sparse quantum-expert classifier whose class evidence is state fidelity."""

    def __init__(
        self,
        num_classes: int = 2,
        backbone_name: str = "resnet18_detail",
        pretrained: bool = True,
        channels: list[int] = None,
        n_qubits: int = 8,
        n_quantum_layers: int = 3,
        n_experts: int = 8,
        subspace_dim: int = 12,
        patch_grid: int = 3,
        dropout: float = 0.3,
        device_name: str = "default.qubit",
        initial_gate: float = 0.05,
        routing_warmup_epochs: int = 2,
        routing_noise_std: float = 0.1,
        residual_limit: float = 2.0,
        stem_stride: int = 1,
        stage_strides: list[int] = None,
    ):
        super().__init__()
        if n_experts < 2:
            raise ValueError("n_experts must be at least two for sparse routing")
        if not n_qubits <= subspace_dim <= 2 * n_qubits:
            raise ValueError("subspace_dim must be between n_qubits and 2*n_qubits")
        self.backbone = build_backbone(
            backbone_name,
            channels=channels,
            pretrained=pretrained,
            stem_stride=stem_stride,
            stage_strides=stage_strides,
        )
        feature_dim = self.backbone.out_dim
        if n_experts * subspace_dim > feature_dim:
            raise ValueError("Combined expert subspaces exceed the feature dimension")
        self.num_classes = num_classes
        self.patch_grid = patch_grid
        self.spatial_token_count = patch_grid ** 2
        self.frequency_token_count = 6
        self.routing_warmup_epochs = routing_warmup_epochs
        self.routing_noise_std = routing_noise_std
        self.residual_limit = residual_limit
        self.current_epoch = 0

        self.experts = nn.ModuleList([
            PrototypeQuantumExpert(
                feature_dim, subspace_dim, n_qubits, n_quantum_layers,
                num_classes, device_name,
            )
            for _ in range(n_experts)
        ])
        basis = torch.empty(n_experts * subspace_dim, feature_dim)
        nn.init.orthogonal_(basis)
        with torch.no_grad():
            for index, expert in enumerate(self.experts):
                start = index * subspace_dim
                expert.subspace.weight.copy_(basis[start:start + subspace_dim])

        self.router = nn.Linear(feature_dim, n_experts)
        self.frequency_norm = nn.LayerNorm(feature_dim)
        hidden_dim = max(feature_dim // 4, 16)
        self.spatial_region_gate = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
        )
        self.frequency_region_gate = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
        )
        self.spatial_sample_gate = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
        )
        self.frequency_sample_gate = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
        )
        for gate in (
            self.spatial_region_gate,
            self.frequency_region_gate,
            self.spatial_sample_gate,
            self.frequency_sample_gate,
        ):
            nn.init.zeros_(gate[-1].weight)
            nn.init.zeros_(gate[-1].bias)
        self.quantum_gate_logit = nn.Parameter(
            torch.tensor(math.log(initial_gate / (1.0 - initial_gate)))
        )
        self.log_fidelity_scale = nn.Parameter(torch.tensor(math.log(8.0)))
        self.log_attention_temperature = nn.Parameter(torch.zeros(1))
        self.domain_norm = nn.LayerNorm(feature_dim)
        self.classifier = _build_classifier(feature_dim, num_classes, dropout)
        self.calibrator = nn.Linear(num_classes, num_classes)
        with torch.no_grad():
            self.calibrator.weight.copy_(torch.eye(num_classes))
            self.calibrator.bias.zero_()

        self.register_buffer(
            "image_mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "image_std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
        )
        self._last_quantum_logits = None
        self._last_prototypes = []
        self._auxiliary_losses = {}
        self._routing_statistics = {}
        self._gate_statistics = {}

    def _pool_feature_map(self, feature_map: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.backbone.pool_score(feature_map).flatten(2), dim=-1)
        return torch.bmm(feature_map.flatten(2), weights.transpose(1, 2)).squeeze(-1)

    def extract_backbone_features(self, images: torch.Tensor):
        feature_map = self.backbone.forward_feature_map(images)
        global_features = self._pool_feature_map(feature_map)
        spatial = F.adaptive_avg_pool2d(
            feature_map, (self.patch_grid, self.patch_grid)
        ).flatten(2).transpose(1, 2)
        restored_images = (images * self.image_std + self.image_mean).clamp(0.0, 1.0)
        frequency = direct_frequency_tokens(restored_images, self.backbone.out_dim)
        return global_features, torch.cat([spatial, frequency], dim=1)

    def set_training_epoch(self, epoch: int):
        self.current_epoch = epoch

    def routing_weights(self, tokens: torch.Tensor) -> torch.Tensor:
        logits = self.router(tokens)
        if self.current_epoch <= self.routing_warmup_epochs:
            return torch.softmax(logits, dim=-1)
        if self.training and self.routing_noise_std > 0:
            logits = logits + self.routing_noise_std * torch.randn_like(logits)
        values, indices = torch.topk(logits, k=2, dim=-1)
        sparse = torch.full_like(logits, float("-inf"))
        sparse.scatter_(-1, indices, values)
        return torch.softmax(sparse, dim=-1)

    def subspace_diversity_loss(self):
        bases = [F.normalize(expert.subspace.weight, dim=1) for expert in self.experts]
        overlaps = [
            (left @ right.transpose(0, 1)).square().mean()
            for index, left in enumerate(bases)
            for right in bases[index + 1:]
        ]
        return torch.stack(overlaps).mean()

    def _expert_fidelities(self, tokens: torch.Tensor):
        routing = self.routing_weights(tokens)
        mean_routing = routing.mean(dim=(0, 1))
        balance = routing.shape[-1] * mean_routing.square().sum() - 1.0
        self._auxiliary_losses = {
            "router_balance": balance,
            "subspace_diversity": self.subspace_diversity_loss(),
        }
        self._routing_statistics = {
            "router_entropy": (
                -(mean_routing * mean_routing.clamp_min(1e-8).log()).sum()
                / math.log(routing.shape[-1])
            ).detach().item(),
            "router_min_usage": mean_routing.detach().min().item(),
            "router_max_usage": mean_routing.detach().max().item(),
        }
        scores = tokens.new_zeros(tokens.shape[0], tokens.shape[1], self.num_classes)
        novelty = tokens.new_zeros(tokens.shape[0], tokens.shape[1])
        prototype_states = []
        for index, expert in enumerate(self.experts):
            states, fidelities = expert(tokens)
            weight = routing[..., index]
            scores = scores + weight.unsqueeze(-1) * fidelities
            novelty = novelty + weight * (1.0 - quantum_fidelity_matrix(states)).mean(dim=-1)
            novelty = novelty + 0.1 * weight * expert._last_observable_attention
            prototype_states.append(expert.prototypes())
        self._last_prototypes = prototype_states
        return scores, novelty

    def _branch_logits(self, scores, novelty, region_gate):
        temperature = self.log_attention_temperature.exp().clamp(0.1, 10.0)
        gate = region_gate.squeeze(-1).clamp(1e-5, 1.0)
        attention = torch.softmax(novelty * temperature + gate.log(), dim=1)
        branch_scores = torch.sum(attention.unsqueeze(-1) * scores, dim=1)
        centered = branch_scores - branch_scores.mean(dim=-1, keepdim=True)
        return self.log_fidelity_scale.exp().clamp(1.0, 50.0) * centered

    def baseline_logits(self, global_features: torch.Tensor):
        return self.classifier(self.domain_norm(global_features))

    def forward_from_features(self, global_features: torch.Tensor, tokens: torch.Tensor):
        tokens = torch.cat([
            tokens[:, :self.spatial_token_count],
            self.frequency_norm(tokens[:, self.spatial_token_count:]),
        ], dim=1)
        scores, novelty = self._expert_fidelities(tokens)
        split = self.spatial_token_count
        spatial_region_gate = torch.sigmoid(self.spatial_region_gate(tokens[:, :split]))
        frequency_region_gate = torch.sigmoid(self.frequency_region_gate(tokens[:, split:]))
        spatial_logits = self._branch_logits(
            scores[:, :split], novelty[:, :split], spatial_region_gate
        )
        frequency_logits = self._branch_logits(
            scores[:, split:], novelty[:, split:], frequency_region_gate
        )
        spatial_gate = torch.sigmoid(self.spatial_sample_gate(global_features))
        frequency_gate = torch.sigmoid(self.frequency_sample_gate(global_features))
        quantum_gate = torch.sigmoid(self.quantum_gate_logit)
        quantum_logits = quantum_gate * (
            spatial_gate * spatial_logits + frequency_gate * frequency_logits
        )
        quantum_logits = self.residual_limit * torch.tanh(quantum_logits / self.residual_limit)
        self._last_quantum_logits = quantum_logits
        self._gate_statistics = {
            "quantum_gate": quantum_gate.detach().item(),
            "spatial_sample_gate": spatial_gate.detach().mean().item(),
            "frequency_sample_gate": frequency_gate.detach().mean().item(),
            "spatial_region_gate": spatial_region_gate.detach().mean().item(),
            "frequency_region_gate": frequency_region_gate.detach().mean().item(),
        }
        return self.calibrator(self.baseline_logits(global_features) + quantum_logits)

    def forward(self, images: torch.Tensor):
        return self.forward_from_features(*self.extract_backbone_features(images))

    def auxiliary_losses(self):
        return dict(self._auxiliary_losses)

    def supervised_auxiliary_losses(self, labels: torch.Tensor):
        if self._last_quantum_logits is None:
            raise RuntimeError("forward must run before supervised auxiliary losses")
        correct = self._last_quantum_logits.gather(1, labels[:, None]).squeeze(1)
        incorrect = self._last_quantum_logits.masked_fill(
            F.one_hot(labels, self.num_classes).bool(), float("-inf")
        ).max(dim=1).values
        metric = F.cross_entropy(self._last_quantum_logits, labels)
        metric = metric + F.relu(0.2 - correct + incorrect).mean()
        separation = torch.stack([
            quantum_fidelity_matrix(states.unsqueeze(0))[0, 0, 1]
            for states in self._last_prototypes
        ]).mean()
        return {"quantum_metric": metric, "prototype_separation": separation}

    def quantum_parameter_groups(self):
        projection = [self.frequency_norm.weight, self.frequency_norm.bias]
        circuit = []
        for expert in self.experts:
            projection.extend(expert.subspace.parameters())
            projection.extend(expert.subspace_norm.parameters())
            projection.extend(expert.layer_maps.parameters())
            projection.append(expert.angle_scales)
            projection.extend(expert.observable_attention.parameters())
            circuit.extend(expert.encoder.parameters())
            circuit.extend(expert.prototypes.parameters())
        projection.extend(self.router.parameters())
        gate = [
            self.quantum_gate_logit,
            self.log_fidelity_scale,
            self.log_attention_temperature,
        ]
        for module in (
            self.spatial_region_gate,
            self.frequency_region_gate,
            self.spatial_sample_gate,
            self.frequency_sample_gate,
        ):
            gate.extend(module.parameters())
        return {"projection": projection, "circuit": circuit, "gate": gate}

    def configure_trainable_stage(
        self,
        backbone_trainable: bool,
        head_trainable: bool,
        final_classifier_trainable: bool = False,
    ):
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(backbone_trainable)
        for module in (self.domain_norm, self.classifier):
            for parameter in module.parameters():
                parameter.requires_grad_(head_trainable)
        for parameter in self.calibrator.parameters():
            parameter.requires_grad_(final_classifier_trainable)
        frozen = {
            id(parameter)
            for module in (self.backbone, self.domain_norm, self.classifier, self.calibrator)
            for parameter in module.parameters()
        }
        for parameter in self.parameters():
            if id(parameter) not in frozen:
                parameter.requires_grad_(True)
        gate_trainable = self.current_epoch > self.routing_warmup_epochs
        for parameter in self.quantum_parameter_groups()["gate"]:
            parameter.requires_grad_(gate_trainable)
        if not backbone_trainable:
            self.backbone.eval()
        if not head_trainable:
            self.domain_norm.eval()
            self.classifier.eval()
        if not final_classifier_trainable:
            self.calibrator.eval()

    @torch.no_grad()
    def grad_norm_summary(self):
        groups = self.quantum_parameter_groups()

        def norm(parameters):
            return sum(
                parameter.grad.square().sum().item()
                for parameter in parameters if parameter.grad is not None
            ) ** 0.5

        summary = {
            "grad_norm/backbone": norm(self.backbone.parameters()),
            "grad_norm/projection": norm(groups["projection"]),
            "grad_norm/circuit": norm(groups["circuit"]),
            "grad_norm/gate": norm(groups["gate"]),
            **self._routing_statistics,
            **self._gate_statistics,
        }
        summary.update({
            f"aux/{name}": value.detach().item()
            for name, value in self._auxiliary_losses.items()
        })
        return summary
