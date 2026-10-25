"""Mechanism diagnostics for the gated quantum branch, from one audited source.

Section V-E of the manuscript reports gate magnitudes, router entropy and
per-expert utilisation. Those quantities were previously quoted from two places
at once -- the per-epoch training log and an ad-hoc measurement -- and the two
do not agree, because they are not the same statistic:

  * the training log records ``router_entropy`` as the entropy OF THE MEAN
    routing distribution (average first over batch and tokens, then take the
    entropy). Averaging first washes out per-token structure, so this figure is
    close to 1.0 almost by construction;
  * the manuscript reports the MEAN OF THE PER-TOKEN entropies, which is the
    quantity that actually bears on whether individual tokens are routed
    selectively. By Jensen's inequality it is always the smaller of the two.

Both are reported here, named unambiguously, computed on the evaluation split
from a single fingerprinted checkpoint. The same distinction applies to expert
utilisation: ``max of mean`` (log) and ``mean of max`` (manuscript) differ, and
both appear below.

Usage:
    python src/evaluate_diagnostics.py \
        --config configs/spatial_frequency_tuned.yaml \
        --checkpoint checkpoints/spatial_frequency_4expert_tuned/qicnn_4expert_tuned_best.pt \
        --output results/diagnostics_STAMPED
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from data.dataset import DeepfakeDataset, get_val_transforms
from train import build_model
from utils.config import load_config
from utils.identity import checkpoint_provenance
from utils.reproducibility import seed_everything


def _entropy_rows(probabilities: torch.Tensor) -> torch.Tensor:
    """Shannon entropy of each row, normalised to [0, 1] by log(n_experts)."""
    safe = probabilities.clamp_min(1e-8)
    return -(probabilities * safe.log()).sum(-1) / math.log(probabilities.shape[-1])


@torch.no_grad()
def collect(config_path, checkpoint_path, output_dir, batch_size=32, limit=None):
    config = load_config(config_path)
    seed_everything(config.get("data", {}).get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(config)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    dataset_spec = config["data"]["datasets"][0]
    dataset = DeepfakeDataset(
        root=dataset_spec["path"],
        manifest=dataset_spec.get("manifest", "manifest.csv"),
        split="test",
        transform=get_val_transforms(config["model"].get("image_size", 224)),
    )
    if limit:
        dataset = torch.utils.data.Subset(dataset, range(min(limit, len(dataset))))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    spatial_gates, frequency_gates = [], []
    per_token_entropy, routing_sums, max_weights = [], None, []
    token_count = 0

    for inputs, _ in tqdm(loader, desc="diagnostics"):
        images = inputs["image"] if isinstance(inputs, dict) else inputs
        images = images.to(device, non_blocking=True)

        global_features, tokens = model.extract_backbone_features(images)
        routing = torch.softmax(model.router(tokens), dim=-1)  # (B, T, E)

        per_token_entropy.append(_entropy_rows(routing).flatten().cpu())
        max_weights.append(routing.max(-1).values.flatten().cpu())
        summed = routing.sum(dim=(0, 1)).cpu()
        routing_sums = summed if routing_sums is None else routing_sums + summed
        token_count += routing.shape[0] * routing.shape[1]

        model.forward_from_features(global_features, tokens)
        gates = model.gate_values()
        spatial_gates.append(gates["spatial_gate"])
        frequency_gates.append(gates["frequency_gate"])

    per_token_entropy = torch.cat(per_token_entropy)
    max_weights = torch.cat(max_weights)
    utilisation = (routing_sums / token_count).tolist()
    mean_routing = torch.tensor(utilisation)

    report = {
        "source": {
            "config": str(config_path),
            "checkpoint": str(checkpoint_path),
            "provenance": checkpoint_provenance(checkpoint_path),
            "split": "test",
            "dataset_root": dataset_spec["path"],
            "frames_scored": int(len(dataset)),
            "tokens_scored": int(token_count),
        },
        "gates": {
            "definition": "sigmoid output of the outer gate MLP, averaged over frames",
            "spatial_gate_mean": float(np.mean(spatial_gates)),
            "frequency_gate_mean": float(np.mean(frequency_gates)),
        },
        "router": {
            "mean_per_token_entropy": float(per_token_entropy.mean()),
            "entropy_of_mean_routing": float(_entropy_rows(mean_routing.unsqueeze(0))[0]),
            "mean_max_expert_weight": float(max_weights.mean()),
            "max_of_mean_utilisation": float(mean_routing.max()),
            "per_expert_utilisation": [float(value) for value in utilisation],
            "uniform_reference": 1.0 / len(utilisation),
            "note": (
                "mean_per_token_entropy is the manuscript's figure; "
                "entropy_of_mean_routing is what the training log records. "
                "The first is always the smaller of the two."
            ),
        },
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description="Mechanism diagnostics, single source")
    parser.add_argument("--config", default="configs/spatial_frequency_tuned.yaml")
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/spatial_frequency_4expert_tuned/qicnn_4expert_tuned_best.pt",
    )
    parser.add_argument("--output", default="results/diagnostics_STAMPED")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    report = collect(
        args.config, args.checkpoint, args.output, args.batch_size, args.limit
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
