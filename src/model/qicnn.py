"""
Hybrid Quantum-Classical CNN for Deepfake Detection.

Architecture:
  - Classical CNN backbone with residual blocks and channel attention
  - Quantum feature map branch (QuantumFeatureMap)
  - Late fusion of classical and quantum features
  - Binary classification head
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

from quantum.quantum_preprocessing import QuantumFeatureMap


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class ChannelAttention(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        mid = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        avg = self.fc(self.avg_pool(x).view(b, c))
        mx = self.fc(self.max_pool(x).view(b, c))
        scale = torch.sigmoid(avg + mx).view(b, c, 1, 1)
        return x * scale


class SpatialAttention(nn.Module):
    """Spatial attention from CBAM."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.bn = nn.BatchNorm2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=1, keepdim=True)
        mx, _ = x.max(dim=1, keepdim=True)
        attn = torch.sigmoid(self.bn(self.conv(torch.cat([avg, mx], dim=1))))
        return x * attn


class ResidualBlock(nn.Module):
    """Pre-activation residual block with CBAM attention."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.ca = ChannelAttention(out_channels)
        self.sa = SpatialAttention()

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = self.ca(out)
        out = self.sa(out)
        out = F.relu(out + self.shortcut(x), inplace=True)
        return out


# ---------------------------------------------------------------------------
# CNN Backbone
# ---------------------------------------------------------------------------

class CNNBackbone(nn.Module):
    """Multi-stage CNN backbone producing a flat feature vector."""

    def __init__(
        self,
        channels: list[int] = None,
        input_channels: int = 3,
        stem_stride: int = 1,
        stage_strides: list[int] = None,
    ):
        super().__init__()
        if channels is None:
            channels = [32, 64, 128, 256]
        if stage_strides is None:
            stage_strides = [1] + [2] * max(len(channels) - 2, 0)
        if len(stage_strides) != len(channels) - 1:
            raise ValueError("stage_strides must have one value per channel transition")
        if stem_stride not in (1, 2) or any(stride not in (1, 2) for stride in stage_strides):
            raise ValueError("stem_stride and stage_strides must contain only 1 or 2")

        layers = [
            nn.Conv2d(input_channels, channels[0], 3, stride=stem_stride, padding=1, bias=False),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(inplace=True),
        ]

        in_ch = channels[0]
        for out_ch, stride in zip(channels[1:], stage_strides):
            layers.append(ResidualBlock(in_ch, out_ch, stride=stride))
            in_ch = out_ch

        self.features = nn.Sequential(*layers)
        self.pool_score = nn.Conv2d(channels[-1], 1, kernel_size=1)
        nn.init.zeros_(self.pool_score.weight)
        nn.init.zeros_(self.pool_score.bias)
        self.out_dim = channels[-1]

    def forward_feature_map(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.forward_feature_map(x)
        scores = self.pool_score(features).flatten(2)
        weights = torch.softmax(scores, dim=-1)
        return torch.bmm(features.flatten(2), weights.transpose(1, 2)).squeeze(-1)


class DetailPreservingResNet18(nn.Module):
    """ImageNet-pretrained ResNet-18 modified to retain a 4x spatial grid."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        model.conv1.stride = (1, 1)
        model.maxpool = nn.Identity()
        model.layer4[0].conv1.stride = (1, 1)
        model.layer4[0].downsample[0].stride = (1, 1)
        self.features = nn.Sequential(
            model.conv1,
            model.bn1,
            model.relu,
            model.layer1,
            model.layer2,
            model.layer3,
            model.layer4,
        )
        self.pool_score = nn.Conv2d(512, 1, kernel_size=1)
        nn.init.zeros_(self.pool_score.weight)
        nn.init.zeros_(self.pool_score.bias)
        self.out_dim = 512

    def forward_feature_map(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.forward_feature_map(x)
        weights = torch.softmax(self.pool_score(features).flatten(2), dim=-1)
        return torch.bmm(features.flatten(2), weights.transpose(1, 2)).squeeze(-1)


def build_backbone(
    name: str,
    channels: list[int] = None,
    pretrained: bool = True,
    stem_stride: int = 1,
    stage_strides: list[int] = None,
) -> nn.Module:
    if name == "custom":
        return CNNBackbone(
            channels,
            stem_stride=stem_stride,
            stage_strides=stage_strides,
        )
    if name == "resnet18_detail":
        return DetailPreservingResNet18(pretrained=pretrained)
    raise ValueError(f"Unknown backbone: {name!r}")


def _build_classifier(feature_dim: int, num_classes: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(feature_dim, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout),
        nn.Linear(512, 128),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout / 2),
        nn.Linear(128, num_classes),
    )


class ClassicalCNN(nn.Module):
    """Classical control model sharing the QICNN backbone and classifier."""

    def __init__(
        self,
        num_classes: int = 2,
        backbone_name: str = "resnet18_detail",
        pretrained: bool = True,
        channels: list[int] = None,
        dropout: float = 0.4,
        stem_stride: int = 1,
        stage_strides: list[int] = None,
    ):
        super().__init__()
        self.backbone = build_backbone(
            backbone_name,
            channels=channels,
            pretrained=pretrained,
            stem_stride=stem_stride,
            stage_strides=stage_strides,
        )
        self.domain_norm = nn.LayerNorm(self.backbone.out_dim)
        self.classifier = _build_classifier(self.backbone.out_dim, num_classes, dropout)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.domain_norm(self.backbone(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))


# ---------------------------------------------------------------------------
# Hybrid QICNN
# ---------------------------------------------------------------------------

class QICNN(nn.Module):
    """
    Quantum-Inspired CNN for deepfake detection.

    Classical CNN path and a quantum feature map path are fused before the
    final classification head.
    """

    def __init__(
        self,
        num_classes: int = 2,
        image_size: int = 224,
        channels: list[int] = None,
        n_qubits: int = 8,
        n_quantum_layers: int = 3,
        encoding: str = "angle",
        dropout: float = 0.4,
        device_name: str = "default.qubit",
        reupload: bool = True,
        stem_stride: int = 1,
        stage_strides: list[int] = None,
        backbone_name: str = "custom",
        pretrained: bool = True,
        initial_alpha: float = 0.0,
    ):
        super().__init__()
        if channels is None:
            channels = [32, 64, 128, 256]

        self.backbone = build_backbone(
            backbone_name,
            channels=channels,
            pretrained=pretrained,
            stem_stride=stem_stride,
            stage_strides=stage_strides,
        )
        cnn_dim = self.backbone.out_dim          # e.g. 256

        # Quantum branch: takes CNN features -> quantum features
        self.quantum_map = QuantumFeatureMap(
            input_dim=cnn_dim,
            n_qubits=n_qubits,
            n_layers=n_quantum_layers,
            encoding=encoding,
            device_name=device_name,
            reupload=reupload,
        )

        # Gated residual fusion: f = c + alpha * W q(c); alpha starts at 0 so
        # the model must learn to use the quantum branch, and alpha measures it.
        self.q_proj = nn.Linear(self.quantum_map.out_dim, cnn_dim)
        self.alpha = nn.Parameter(torch.tensor([initial_alpha], dtype=torch.float32))
        self.domain_norm = nn.LayerNorm(cnn_dim)

        # Classification head
        self.classifier = _build_classifier(cnn_dim, num_classes, dropout)

    def _fuse(self, x: torch.Tensor) -> torch.Tensor:
        cnn_feat = self.backbone(x)               # (B, cnn_dim)
        q_feat = self.quantum_map(cnn_feat)       # (B, q_dim)
        return self.domain_norm(cnn_feat + self.alpha * self.q_proj(q_feat))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self._fuse(x))

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return fused feature vector before the classifier."""
        return self._fuse(x)

    @torch.no_grad()
    def grad_norm_summary(self) -> dict:
        """Per-branch gradient norms and circuit-gradient variance (barren-plateau watch)."""

        def grad_norm(module: nn.Module) -> float:
            total = 0.0
            for p in module.parameters():
                if p.grad is not None:
                    total += p.grad.pow(2).sum().item()
            return total ** 0.5

        summary = {
            "grad_norm/backbone": grad_norm(self.backbone),
            "grad_norm/quantum": grad_norm(self.quantum_map),
            "grad_norm/classifier": grad_norm(self.classifier),
            "alpha": self.alpha.item(),
        }
        w_grad = self.quantum_map.vql.weights.grad
        if w_grad is not None:
            summary["grad_var/circuit"] = w_grad.var().item()
        return summary
