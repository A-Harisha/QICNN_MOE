"""Identify checkpoints: what model is this, and did it produce that number?

Usage:
    python src/identify_model.py checkpoints/baseline/baseline_best.pt
    python src/identify_model.py --all
    python src/identify_model.py --all --json > checkpoint_registry.json
    python src/identify_model.py --match <weight_fingerprint>
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from utils.identity import describe_checkpoint


def _fmt(value, width=None):
    text = "-" if value is None else str(value)
    return text.ljust(width) if width else text


def print_human(description: dict) -> None:
    print(f"\n{'=' * 78}")
    print(description["path"])
    print("=" * 78)
    print(f"  size                     {description['size_mb']} MB")
    print(f"  epoch                    {_fmt(description['epoch'])}")
    print(f"  best_val_auc             {_fmt(description['best_val_auc'])}")
    print(f"  tensors / parameters     {description['tensor_count']} / "
          f"{description['parameter_total']:,}")
    print(f"  architecture_fingerprint {description['architecture_fingerprint']}")
    print(f"  weight_fingerprint       {description['weight_fingerprint']}")

    identity = description.get("identity")
    if identity:
        architecture = identity.get("architecture", {})
        run = identity.get("run", {})
        data = identity.get("data", {})
        regime = identity.get("training_regime", {})
        parameters = identity.get("parameters", {})
        print(f"  --- stamped identity ---")
        print(f"  variant                  {_fmt(architecture.get('variant'))}")
        print(f"  backbone                 {_fmt(architecture.get('backbone'))}")
        print(f"  config                   {_fmt(run.get('config_path'))}")
        print(f"  config_fingerprint       {_fmt(run.get('config_fingerprint'))}")
        print(f"  created                  {_fmt(identity.get('created_utc'))}")
        print(f"  seed                     {_fmt(run.get('seed'))}")
        print(f"  params total/trainable   {parameters.get('total', 0):,} / "
              f"{parameters.get('trainable', 0):,}")
        if identity.get("quantum"):
            quantum = identity["quantum"]
            print(f"  circuit                  {_fmt(quantum.get('n_qubits'))} qubits x "
                  f"{_fmt(quantum.get('n_layers'))} layers x "
                  f"{_fmt(quantum.get('n_experts'))} experts")
        print(f"  freeze backbone/head     {regime.get('freeze_backbone')} / "
              f"{regime.get('freeze_head')}")
        print(f"  label_smoothing          {_fmt(regime.get('label_smoothing'))}")
        print(f"  self_blend               {data.get('self_blend')}")
        print(f"  balance_methods          {data.get('balance_methods')}")
        print(f"  datasets                 "
              f"{', '.join(d.get('path', '?') for d in data.get('datasets', [])) or '-'}")
        print(f"  gpu                      "
              f"{_fmt(identity.get('environment', {}).get('gpu'))}")
    else:
        inferred = description.get("inferred", {})
        print(f"  --- no identity block (legacy checkpoint) ---")
        print(f"  inferred variant         {_fmt(inferred.get('variant'))}")
        print(f"  note                     {inferred.get('note', '')}")


def main():
    parser = argparse.ArgumentParser(description="Identify QICNN checkpoints")
    parser.add_argument("checkpoints", nargs="*", help="checkpoint paths")
    parser.add_argument("--all", action="store_true",
                        help="describe every .pt under checkpoints/")
    parser.add_argument("--root", default="checkpoints")
    parser.add_argument("--json", action="store_true", help="emit JSON instead")
    parser.add_argument("--match", help="report which checkpoints carry this "
                                        "weight or architecture fingerprint")
    args = parser.parse_args()

    paths = [Path(p) for p in args.checkpoints]
    if args.all or args.match:
        paths = sorted(Path(args.root).rglob("*.pt"))
    if not paths:
        parser.error("no checkpoints given; pass paths or --all")

    descriptions = []
    for path in paths:
        try:
            descriptions.append(describe_checkpoint(path))
        except Exception as error:  # a corrupt checkpoint must not hide the rest
            descriptions.append({"path": str(path), "error": repr(error)})

    if args.match:
        hits = [
            d for d in descriptions
            if args.match in (d.get("weight_fingerprint"), d.get("architecture_fingerprint"))
        ]
        if args.json:
            print(json.dumps(hits, indent=2, default=str))
        elif not hits:
            print(f"No checkpoint under {args.root} matches {args.match}")
        else:
            for description in hits:
                kind = ("weight" if description.get("weight_fingerprint") == args.match
                        else "architecture")
                print(f"{kind:12s}  {description['path']}")
        return

    if args.json:
        print(json.dumps(descriptions, indent=2, default=str))
        return

    for description in descriptions:
        if "error" in description:
            print(f"\n{description['path']}: FAILED TO READ -- {description['error']}")
        else:
            print_human(description)

    if len(descriptions) > 1:
        print(f"\n{'=' * 78}\nSUMMARY ({len(descriptions)} checkpoints)\n{'=' * 78}")
        print(f"{'arch':<18}{'weights':<18}{'stamped':<9}{'path'}")
        for description in descriptions:
            if "error" in description:
                continue
            print(f"{description['architecture_fingerprint']:<18}"
                  f"{description['weight_fingerprint']:<18}"
                  f"{str(description['has_identity_block']):<9}"
                  f"{description['path']}")


if __name__ == "__main__":
    main()
