"""
Quantum Preprocessing Module for QICNN Deepfake Detection.

Implements PennyLane circuits for feature encoding: amplitude encoding,
angle encoding with data re-uploading, and batched variational layers.
"""

import math

import pennylane as qml
import torch
import torch.nn as nn


def _build_device(n_qubits: int, device_name: str = "default.qubit"):
    """Create a PennyLane quantum device."""
    return qml.device(device_name, wires=n_qubits)


class AmplitudeEncoder:
    """Encode a normalised feature vector into qubit amplitudes."""

    def __init__(self, n_qubits: int, device_name: str = "default.qubit"):
        self.n_qubits = n_qubits
        self.device = _build_device(n_qubits, device_name)
        self._build_circuit()

    def _build_circuit(self):
        n_qubits = self.n_qubits

        @qml.qnode(self.device, interface="torch", diff_method="best")
        def circuit(features):
            # Pad or truncate features to match 2^n_qubits amplitudes
            size = 2 ** n_qubits
            padded = torch.zeros(size, dtype=features.dtype, device=features.device)
            length = min(features.shape[0], size)
            padded[:length] = features[:length]
            norm = torch.norm(padded)
            padded = padded / (norm + 1e-8)
            qml.AmplitudeEmbedding(padded, wires=range(n_qubits), normalize=False)
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        self.circuit = circuit

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        """Return expectation values as an encoded feature vector."""
        return torch.stack(self.circuit(features))


class AngleEncoder:
    """Encode features using rotation-angle embedding."""

    def __init__(self, n_qubits: int, device_name: str = "default.qubit"):
        self.n_qubits = n_qubits
        self.device = _build_device(n_qubits, device_name)
        self._build_circuit()

    def _build_circuit(self):
        n_qubits = self.n_qubits

        @qml.qnode(self.device, interface="torch", diff_method="best")
        def circuit(features):
            qml.AngleEmbedding(features[:n_qubits], wires=range(n_qubits), rotation="Y")
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        self.circuit = circuit

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        return torch.stack(self.circuit(features))


class VariationalQuantumLayer(nn.Module):
    """
    Trainable variational circuit executed with batch parameter broadcasting.

    encoding="angle":     AngleEmbedding, optionally re-uploaded before every
                          entangling block (data re-uploading ansatz).
    encoding="amplitude": AmplitudeEmbedding of a 2^n_qubits vector, followed
                          by the entangling blocks.

    Measurements: <Z_i> for every qubit plus ring <Z_i Z_{i+1}> correlators,
    giving 2 * n_qubits outputs per sample.
    """

    def __init__(
        self,
        n_qubits: int = 8,
        n_layers: int = 3,
        device_name: str = "default.qubit",
        encoding: str = "angle",
        reupload: bool = True,
    ):
        super().__init__()
        if encoding not in ("angle", "amplitude"):
            raise ValueError(f"Unknown encoding: {encoding!r} (expected 'angle' or 'amplitude')")
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.encoding = encoding
        self.reupload = reupload and encoding == "angle"
        self.out_dim = 2 * n_qubits

        block_shape = qml.StronglyEntanglingLayers.shape(1, n_qubits)
        self.weights = nn.Parameter(0.1 * torch.randn(n_layers, *block_shape))

        dev = _build_device(n_qubits, device_name)
        wires = range(n_qubits)

        def measurements():
            zs = [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
            zzs = [
                qml.expval(qml.PauliZ(i) @ qml.PauliZ((i + 1) % n_qubits))
                for i in range(n_qubits)
            ]
            return zs + zzs

        if encoding == "angle":

            @qml.qnode(dev, interface="torch", diff_method="best")
            def circuit(inputs, weights):
                if self.reupload:
                    for layer in range(n_layers):
                        qml.AngleEmbedding(inputs, wires=wires, rotation="Y")
                        qml.StronglyEntanglingLayers(weights[layer], wires=wires)
                else:
                    qml.AngleEmbedding(inputs, wires=wires, rotation="Y")
                    for layer in range(n_layers):
                        qml.StronglyEntanglingLayers(weights[layer], wires=wires)
                return measurements()

        else:

            @qml.qnode(dev, interface="torch", diff_method="best")
            def circuit(inputs, weights):
                qml.AmplitudeEmbedding(inputs, wires=wires, normalize=True, pad_with=0.0)
                for layer in range(n_layers):
                    qml.StronglyEntanglingLayers(weights[layer], wires=wires)
                return measurements()

        self.circuit = circuit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, features) or (features,) tensor. Feature dim must be
               n_qubits for angle encoding or <= 2^n_qubits for amplitude.
        Returns:
            (batch, 2 * n_qubits) expectation values (float32).
        """
        single = x.dim() == 1
        if single:
            x = x.unsqueeze(0)
        output_device = x.device
        circuit_inputs = x.to(device="cpu", dtype=torch.float32)
        circuit_weights = self.weights.to(device="cpu", dtype=torch.float32)
        out = self.circuit(circuit_inputs, circuit_weights)
        out = torch.stack([o.reshape(x.shape[0]) for o in out], dim=-1).float()
        out = out.to(output_device)
        return out.squeeze(0) if single else out


class QuantumFeatureMap(nn.Module):
    """
    Classical projection -> variational quantum circuit -> quantum features.

    angle:     input_dim -> n_qubits angles scaled to [-pi, pi].
    amplitude: input_dim -> 2^n_qubits amplitudes; the pre-normalization
               log-norm is appended so magnitude information is not lost.

    Output dim: 2*n_qubits (angle) or 2*n_qubits + 1 (amplitude).
    """

    def __init__(
        self,
        input_dim: int,
        n_qubits: int = 8,
        n_layers: int = 3,
        encoding: str = "angle",
        device_name: str = "default.qubit",
        reupload: bool = True,
    ):
        super().__init__()
        if encoding not in ("angle", "amplitude"):
            raise ValueError(f"Unknown encoding: {encoding!r} (expected 'angle' or 'amplitude')")
        self.n_qubits = n_qubits
        self.encoding = encoding

        if encoding == "angle":
            self.projection = nn.Sequential(
                nn.Linear(input_dim, n_qubits * 2),
                nn.LayerNorm(n_qubits * 2),
                nn.Tanh(),
                nn.Linear(n_qubits * 2, n_qubits),
                nn.Tanh(),
            )
            self.out_dim = 2 * n_qubits
        else:
            amp_dim = 2 ** n_qubits
            self.projection = nn.Sequential(
                nn.Linear(input_dim, amp_dim),
                nn.LayerNorm(amp_dim),
            )
            self.out_dim = 2 * n_qubits + 1

        self.vql = VariationalQuantumLayer(
            n_qubits, n_layers, device_name, encoding=encoding, reupload=reupload
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, input_dim) tensor.
        Returns:
            (batch, out_dim) quantum feature tensor.
        """
        projected = self.projection(x)
        if self.encoding == "angle":
            return self.vql(math.pi * projected)
        log_norm = torch.log(projected.norm(dim=-1, keepdim=True) + 1e-8)
        return torch.cat([self.vql(projected), log_norm], dim=-1)
