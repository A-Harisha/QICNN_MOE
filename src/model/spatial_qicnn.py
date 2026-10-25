"""Spatial-frequency mixture-of-quantum-experts model."""

import math

import pennylane as qml
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.qicnn import _build_classifier, build_backbone


def quantum_fidelity_matrix(states: torch.Tensor) -> torch.Tensor:
    overlaps = torch.einsum("bpd,bqd->bpq", states.conj(), states)
    return overlaps.abs().square().real.clamp(0.0, 1.0)


def quantum_observables(states: torch.Tensor, n_qubits: int) -> torch.Tensor:
    dimension = 2 ** n_qubits
    indices = torch.arange(dimension, device=states.device)
    probabilities = states.abs().square()
    values = []
    for qubit in range(n_qubits):
        bit = 1 << (n_qubits - qubit - 1)
        signs = 1.0 - 2.0 * ((indices & bit) != 0).to(probabilities.dtype)
        paired = states[..., indices ^ bit]
        x_value = (states.conj() * paired).sum(dim=-1).real
        y_phase = torch.where(
            (indices & bit) != 0,
            torch.tensor(1j, device=states.device),
            torch.tensor(-1j, device=states.device),
        )
        y_value = (states.conj() * paired * y_phase).sum(dim=-1).real
        values.extend((x_value, y_value, (probabilities * signs).sum(dim=-1)))
    for qubit in range(n_qubits):
        next_qubit = (qubit + 1) % n_qubits
        left_bit = 1 << (n_qubits - qubit - 1)
        right_bit = 1 << (n_qubits - next_qubit - 1)
        xx = (states.conj() * states[..., indices ^ left_bit ^ right_bit]).sum(dim=-1).real
        left_sign = 1.0 - 2.0 * ((indices & left_bit) != 0).to(probabilities.dtype)
        right_sign = 1.0 - 2.0 * ((indices & right_bit) != 0).to(probabilities.dtype)
        zz = (probabilities * left_sign * right_sign).sum(dim=-1)
        values.extend((xx, zz))
    for qubit in range(n_qubits):
        distant_qubit = (qubit + 2) % n_qubits
        left_bit = 1 << (n_qubits - qubit - 1)
        right_bit = 1 << (n_qubits - distant_qubit - 1)
        xx = (states.conj() * states[..., indices ^ left_bit ^ right_bit]).sum(dim=-1).real
        left_sign = 1.0 - 2.0 * ((indices & left_bit) != 0).to(probabilities.dtype)
        right_sign = 1.0 - 2.0 * ((indices & right_bit) != 0).to(probabilities.dtype)
        zz = (probabilities * left_sign * right_sign).sum(dim=-1)
        values.extend((xx, zz))
    return torch.stack(values, dim=-1).float()


class LayerwiseQuantumStateEncoder(nn.Module):
    """Variational state encoder with a different data projection at every layer."""

    def __init__(
        self,
        n_qubits: int = 8,
        n_layers: int = 3,
        input_features: int = None,
        device_name: str = "default.qubit",
    ):
        super().__init__()
        input_features = input_features or n_qubits
        if not n_qubits <= input_features <= 2 * n_qubits:
            raise ValueError("input_features must be between n_qubits and 2*n_qubits")
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.input_features = input_features
        self.weights = nn.Parameter(torch.zeros(n_layers, n_qubits, 4))
        device = qml.device(device_name, wires=n_qubits)

        @qml.qnode(device, interface="torch", diff_method="best")
        def circuit(layer_inputs, weights):
            for layer in range(n_layers):
                for feature in range(input_features):
                    wire = feature % n_qubits
                    angle = layer_inputs[:, layer, feature]
                    axis = (feature + layer) % 3
                    if axis == 0:
                        qml.RX(angle, wires=wire)
                    elif axis == 1:
                        qml.RY(angle, wires=wire)
                    else:
                        qml.RZ(angle, wires=wire)
                for wire in range(n_qubits):
                    qml.Rot(*weights[layer, wire, :3], wires=wire)
                for wire in range(n_qubits):
                    target = (wire + 1) % n_qubits
                    qml.CNOT(wires=(wire, target))
                    qml.RY(weights[layer, wire, 3], wires=target)
                    qml.CNOT(wires=(wire, target))
            return qml.state()

        self.circuit = circuit

    def forward(self, layer_inputs: torch.Tensor) -> torch.Tensor:
        output_device = layer_inputs.device
        inputs_cpu = layer_inputs.to(device="cpu", dtype=torch.float32)
        weights_cpu = self.weights.to(device="cpu", dtype=torch.float32)
        states = self.circuit(inputs_cpu, weights_cpu)
        return states.to(device=output_device, dtype=torch.complex64)


class LayerwiseClassicalStateEncoder(nn.Module):
    """Parameter-matched classical replacement for the variational circuit."""

    def __init__(
        self,
        n_qubits: int = 8,
        n_layers: int = 3,
        input_features: int = None,
    ):
        super().__init__()
        input_features = input_features or n_qubits
        if not n_qubits <= input_features <= 2 * n_qubits:
            raise ValueError("input_features must be between n_qubits and 2*n_qubits")
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.input_features = input_features
        self.weights = nn.Parameter(torch.zeros(n_layers, n_qubits, 4))

    def forward(self, layer_inputs: torch.Tensor):
        hidden = layer_inputs.new_zeros(layer_inputs.shape[0], self.n_qubits)
        for layer in range(self.n_layers):
            values = layer_inputs[:, layer]
            primary = values[:, :self.n_qubits]
            secondary = F.pad(
                values[:, self.n_qubits:],
                (0, 2 * self.n_qubits - self.input_features),
            )
            weights = self.weights[layer]
            update = torch.tanh(
                primary * (1.0 + weights[:, 0])
                + weights[:, 1]
                + secondary * (1.0 + weights[:, 2])
                + weights[:, 3]
            )
            hidden = torch.tanh(hidden + update)

        nearest = torch.roll(hidden, shifts=-1, dims=-1)
        distant = torch.roll(hidden, shifts=-2, dims=-1)
        features = torch.cat([
            hidden,
            hidden.sin(),
            hidden.cos(),
            hidden * nearest,
            torch.cos(hidden - nearest),
            hidden * distant,
            torch.cos(hidden - distant),
        ], dim=-1)
        states = F.normalize(
            torch.cat([hidden, hidden.sin(), hidden.cos()], dim=-1), dim=-1
        )
        return states, features


class QuantumExpert(nn.Module):
    def __init__(
        self,
        input_dim: int,
        subspace_dim: int,
        n_qubits: int,
        n_layers: int,
        device_name: str,
    ):
        super().__init__()
        self.n_qubits = n_qubits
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
            n_qubits, n_layers, subspace_dim, device_name
        )
        self.readout = nn.Sequential(
            nn.Linear(7 * n_qubits, input_dim),
            nn.LayerNorm(input_dim),
        )

    def forward(self, tokens: torch.Tensor):
        batch, token_count, feature_dim = tokens.shape
        flattened = tokens.reshape(batch * token_count, feature_dim)
        subspace = self.subspace_norm(self.subspace(flattened))
        layer_inputs = torch.stack(
            [
                math.pi * self.angle_scales[layer] * layer_map(subspace)
                for layer, layer_map in enumerate(self.layer_maps)
            ],
            dim=1,
        )
        states = self.encoder(layer_inputs).reshape(batch, token_count, -1)
        observables = quantum_observables(states, self.n_qubits)
        return states, self.readout(observables)


class ClassicalExpert(nn.Module):
    def __init__(
        self,
        input_dim: int,
        subspace_dim: int,
        n_qubits: int,
        n_layers: int,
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
        self.encoder = LayerwiseClassicalStateEncoder(n_qubits, n_layers, subspace_dim)
        self.readout = nn.Sequential(
            nn.Linear(7 * n_qubits, input_dim),
            nn.LayerNorm(input_dim),
        )

    def forward(self, tokens: torch.Tensor):
        batch, token_count, feature_dim = tokens.shape
        flattened = tokens.reshape(batch * token_count, feature_dim)
        subspace = self.subspace_norm(self.subspace(flattened))
        layer_inputs = torch.stack(
            [
                math.pi * self.angle_scales[layer] * layer_map(subspace)
                for layer, layer_map in enumerate(self.layer_maps)
            ],
            dim=1,
        )
        states, features = self.encoder(layer_inputs)
        return (
            states.reshape(batch, token_count, -1),
            self.readout(features).reshape(batch, token_count, -1),
        )


class SpatialFrequencyQICNN(nn.Module):
    """QICNN with local spatial/frequency quantum experts and fidelity attention."""

    def __init__(
        self,
        num_classes: int = 2,
        backbone_name: str = "resnet18_detail",
        pretrained: bool = True,
        channels: list[int] = None,
        n_qubits: int = 8,
        n_quantum_layers: int = 3,
        n_experts: int = 8,
        subspace_dim: int = None,
        patch_grid: int = 2,
        dropout: float = 0.3,
        device_name: str = "default.qubit",
        initial_gate: float = 0.1,
        stem_stride: int = 1,
        stage_strides: list[int] = None,
        expert_type: str = "quantum",
    ):
        super().__init__()
        if n_experts < 1:
            raise ValueError("n_experts must be positive")
        if expert_type not in {"quantum", "classical"}:
            raise ValueError("expert_type must be 'quantum' or 'classical'")
        subspace_dim = subspace_dim or min(12, 2 * n_qubits)
        if not n_qubits <= subspace_dim <= 2 * n_qubits:
            raise ValueError("subspace_dim must be between n_qubits and 2*n_qubits")
        if patch_grid < 1:
            raise ValueError("patch_grid must be positive")
        self.backbone = build_backbone(
            backbone_name,
            channels=channels,
            pretrained=pretrained,
            stem_stride=stem_stride,
            stage_strides=stage_strides,
        )
        self.patch_grid = patch_grid
        self.spatial_token_count = patch_grid ** 2
        feature_dim = self.backbone.out_dim
        if n_experts * subspace_dim > feature_dim:
            raise ValueError("The combined expert subspaces cannot exceed the backbone feature dimension")
        self.expert_type = expert_type
        if expert_type == "quantum":
            self.experts = nn.ModuleList([
                QuantumExpert(feature_dim, subspace_dim, n_qubits, n_quantum_layers, device_name)
                for _ in range(n_experts)
            ])
        else:
            self.experts = nn.ModuleList([
                ClassicalExpert(feature_dim, subspace_dim, n_qubits, n_quantum_layers)
                for _ in range(n_experts)
            ])
        subspace_basis = torch.empty(n_experts * subspace_dim, feature_dim)
        nn.init.orthogonal_(subspace_basis)
        with torch.no_grad():
            for expert_index, expert in enumerate(self.experts):
                start = expert_index * subspace_dim
                expert.subspace.weight.copy_(subspace_basis[start:start + subspace_dim])
        self.router = nn.Linear(feature_dim, n_experts)
        self.log_attention_temperature = nn.Parameter(torch.zeros(1))
        self.spatial_norm = nn.LayerNorm(feature_dim)
        self.frequency_norm = nn.LayerNorm(feature_dim)
        hidden_dim = max(feature_dim // 4, 16)
        gate_bias = math.log(initial_gate / (1.0 - initial_gate))
        self.spatial_gate = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
        )
        self.frequency_gate = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
        )
        self.spatial_region_gate = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
        )
        self.frequency_region_gate = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
        )
        for gate in (self.spatial_gate, self.frequency_gate):
            nn.init.zeros_(gate[-1].weight)
            nn.init.constant_(gate[-1].bias, gate_bias)
        for gate in (self.spatial_region_gate, self.frequency_region_gate):
            nn.init.zeros_(gate[-1].weight)
            nn.init.zeros_(gate[-1].bias)
        self.domain_norm = nn.LayerNorm(feature_dim)
        self.classifier = _build_classifier(feature_dim, num_classes, dropout)
        self._last_gates = {"spatial_gate": initial_gate, "frequency_gate": initial_gate}
        self._region_statistics = {}
        self._routing_statistics = {}
        self._auxiliary_losses = {}

    def _pool_feature_map(self, feature_map: torch.Tensor) -> torch.Tensor:
        scores = self.backbone.pool_score(feature_map).flatten(2)
        weights = torch.softmax(scores, dim=-1)
        return torch.bmm(feature_map.flatten(2), weights.transpose(1, 2)).squeeze(-1)

    def extract_backbone_features(self, images: torch.Tensor):
        feature_map = self.backbone.forward_feature_map(images)
        global_features = self._pool_feature_map(feature_map)
        spatial = F.adaptive_avg_pool2d(
            feature_map, (self.patch_grid, self.patch_grid)
        ).flatten(2).transpose(1, 2)
        height = feature_map.shape[-2] // 2 * 2
        width = feature_map.shape[-1] // 2 * 2
        values = feature_map[:, :, :height, :width]
        top_left = values[:, :, 0::2, 0::2]
        top_right = values[:, :, 0::2, 1::2]
        bottom_left = values[:, :, 1::2, 0::2]
        bottom_right = values[:, :, 1::2, 1::2]
        horizontal = (top_left - top_right + bottom_left - bottom_right) * 0.5
        vertical = (top_left + top_right - bottom_left - bottom_right) * 0.5
        diagonal = (top_left - top_right - bottom_left + bottom_right) * 0.5
        frequency = torch.stack(
            [band.mean(dim=(-2, -1)) for band in (horizontal, vertical, diagonal)], dim=1
        )
        return global_features, torch.cat([spatial, frequency], dim=1)

    def _quantum_tokens(self, tokens: torch.Tensor):
        routing = torch.softmax(self.router(tokens), dim=-1)
        mean_routing = routing.mean(dim=(0, 1))
        self._auxiliary_losses = {
            "router_balance": routing.shape[-1] * mean_routing.square().sum() - 1.0,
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
        mixed = torch.zeros_like(tokens)
        novelty = torch.zeros(tokens.shape[:2], device=tokens.device, dtype=tokens.dtype)
        for expert_index, expert in enumerate(self.experts):
            states, readout = expert(tokens)
            expert_weight = routing[..., expert_index]
            mixed = mixed + expert_weight.unsqueeze(-1) * readout
            dissimilarity = (1.0 - quantum_fidelity_matrix(states)).mean(dim=-1)
            novelty = novelty + expert_weight * dissimilarity
        return mixed, novelty

    def subspace_diversity_loss(self):
        bases = [F.normalize(expert.subspace.weight, dim=1) for expert in self.experts]
        overlaps = []
        for left_index, left in enumerate(bases):
            for right in bases[left_index + 1:]:
                overlaps.append((left @ right.transpose(0, 1)).square().mean())
        return torch.stack(overlaps).mean() if overlaps else bases[0].new_zeros(())

    def auxiliary_losses(self):
        return dict(self._auxiliary_losses)

    def _attention_pool(
        self,
        features: torch.Tensor,
        novelty: torch.Tensor,
        region_gate: torch.Tensor,
    ):
        temperature = self.log_attention_temperature.exp().clamp(0.1, 10.0)
        gate = region_gate.squeeze(-1).clamp(1e-5, 1.0)
        attention = torch.softmax(novelty * temperature + gate.log(), dim=1)
        return torch.sum(attention.unsqueeze(-1) * region_gate * features, dim=1)

    def forward_from_features(self, global_features: torch.Tensor, tokens: torch.Tensor):
        quantum_tokens, novelty = self._quantum_tokens(tokens)
        spatial_end = self.spatial_token_count
        spatial_region_gate = torch.sigmoid(self.spatial_region_gate(tokens[:, :spatial_end]))
        frequency_region_gate = torch.sigmoid(self.frequency_region_gate(tokens[:, spatial_end:]))
        spatial_features = self._attention_pool(
            quantum_tokens[:, :spatial_end], novelty[:, :spatial_end], spatial_region_gate
        )
        frequency_features = self._attention_pool(
            quantum_tokens[:, spatial_end:], novelty[:, spatial_end:], frequency_region_gate
        )
        spatial_gate = torch.sigmoid(self.spatial_gate(global_features))
        frequency_gate = torch.sigmoid(self.frequency_gate(global_features))
        self._last_gates = {
            "spatial_gate": spatial_gate.detach().mean().item(),
            "frequency_gate": frequency_gate.detach().mean().item(),
        }
        self._region_statistics = {
            "spatial_region_gate": spatial_region_gate.detach().mean().item(),
            "frequency_region_gate": frequency_region_gate.detach().mean().item(),
        }
        fused = global_features
        fused = fused + spatial_gate * self.spatial_norm(spatial_features)
        fused = fused + frequency_gate * self.frequency_norm(frequency_features)
        return self.classifier(self.domain_norm(fused))

    def forward(self, images: torch.Tensor):
        return self.forward_from_features(*self.extract_backbone_features(images))

    def gate_values(self):
        return dict(self._last_gates)

    def quantum_parameter_groups(self):
        projection = []
        circuit = []
        for expert in self.experts:
            projection.extend(expert.subspace.parameters())
            projection.extend(expert.subspace_norm.parameters())
            projection.extend(expert.layer_maps.parameters())
            projection.append(expert.angle_scales)
            projection.extend(expert.readout.parameters())
            circuit.extend(expert.encoder.parameters())
        projection.extend(self.router.parameters())
        gate = list(self.spatial_gate.parameters()) + list(self.frequency_gate.parameters())
        gate.extend(self.spatial_region_gate.parameters())
        gate.extend(self.frequency_region_gate.parameters())
        gate.append(self.log_attention_temperature)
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
        if final_classifier_trainable and not head_trainable:
            for parameter in self.classifier[-1].parameters():
                parameter.requires_grad_(True)
        assigned = {id(parameter) for parameter in self.backbone.parameters()}
        assigned.update(id(parameter) for parameter in self.domain_norm.parameters())
        assigned.update(id(parameter) for parameter in self.classifier.parameters())
        for parameter in self.parameters():
            if id(parameter) not in assigned:
                parameter.requires_grad_(True)
        if not backbone_trainable:
            self.backbone.eval()
        if not head_trainable:
            self.domain_norm.eval()
            self.classifier.eval()

    @torch.no_grad()
    def grad_norm_summary(self):
        def norm(parameters):
            return sum(
                parameter.grad.pow(2).sum().item()
                for parameter in parameters if parameter.grad is not None
            ) ** 0.5

        groups = self.quantum_parameter_groups()
        summary = {
            "grad_norm/backbone": norm(self.backbone.parameters()),
            "grad_norm/projection": norm(groups["projection"]),
            "grad_norm/circuit": norm(groups["circuit"]),
            "grad_norm/gate": norm(groups["gate"]),
            **self.gate_values(),
            **self._region_statistics,
            **self._routing_statistics,
        }
        summary.update({
            f"aux/{name}": value.detach().item()
            for name, value in self._auxiliary_losses.items()
        })
        gradients = [
            parameter.grad.flatten() for parameter in groups["circuit"]
            if parameter.grad is not None
        ]
        if gradients:
            summary["grad_var/circuit"] = torch.cat(gradients).var().item()
        return summary
