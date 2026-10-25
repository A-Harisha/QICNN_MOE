"""Post-hoc score processing: aggregation, ensembling, calibration.

Everything here operates on ``predictions.csv`` files already written by
``evaluate_generalization.py``. No model is loaded and no GPU is touched, so the
whole sweep runs in seconds and can be repeated freely.

Three levers are swept:

1. **Frame -> video aggregation.** The evaluator currently averages frame
   probabilities. Manipulation artefacts are frame-sparse, so a mean over frames
   dilutes the few frames that actually carry evidence. Order statistics
   (top-k, quantiles) and averaging in logit space are the alternatives.
2. **Ensembling.** The three arms are already scored on identical frames; their
   logits can be averaged at no cost.
3. **Calibration.** Cross-dataset specificity collapses (~0.56 at video level
   on Celeb-DF while recall is 0.93) because the operating point learned
   in-domain does not transfer. Temperature scaling plus a re-chosen threshold
   fixes the operating point. It does **not** change AUROC by construction --
   both are monotone transforms -- and is reported on its own axis.

Selection honesty
-----------------
A rule chosen by looking at the test set it is then reported on is not a
result, it is test-set tuning -- which is precisely the criticism this project
is already trying to answer. So selection is **cross-fitted**: the rule reported
on protocol P is the rule that won on the *other* protocols. The best-on-self
("oracle") number is printed alongside purely to show how much of the gain is
selection noise. Report the cross-fitted column; the oracle column is a
diagnostic, not a claim.
"""

import argparse
import csv
import json
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from evaluate_study import binary_metrics, paired_group_bootstrap_auc

_EPS = 1e-6


def _logit(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(probabilities, _EPS, 1.0 - _EPS)
    return np.log(clipped / (1.0 - clipped))


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


# ------------------------------------------------------------- aggregators --
def _trimmed_mean(values: np.ndarray, fraction: float = 0.2) -> float:
    if len(values) < 5:
        return float(values.mean())
    ordered = np.sort(values)
    cut = int(np.floor(len(ordered) * fraction))
    kept = ordered[cut: len(ordered) - cut] if cut else ordered
    return float(kept.mean())


def _topk_mean(values: np.ndarray, fraction: float) -> float:
    k = max(1, int(np.ceil(len(values) * fraction)))
    return float(np.sort(values)[-k:].mean())


AGGREGATORS: "OrderedDict[str, Callable[[np.ndarray], float]]" = OrderedDict([
    ("mean_prob", lambda v: float(v.mean())),
    ("logit_mean", lambda v: float(_sigmoid(_logit(v).mean()))),
    ("median", lambda v: float(np.median(v))),
    ("trimmed_mean_20", lambda v: _trimmed_mean(v, 0.2)),
    ("topk_mean_50", lambda v: _topk_mean(v, 0.5)),
    ("topk_mean_25", lambda v: _topk_mean(v, 0.25)),
    ("q75", lambda v: float(np.quantile(v, 0.75))),
    ("q90", lambda v: float(np.quantile(v, 0.90))),
    ("max", lambda v: float(v.max())),
])


class Protocol:
    """One predictions.csv: frame scores plus the grouping metadata."""

    def __init__(self, name: str, path: Path):
        with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise RuntimeError(f"No rows in {path}")
        self.name = name
        self.path = Path(path)
        self.labels = np.asarray([int(row["label"]) for row in rows])
        self.groups = np.asarray([row["group_id"] for row in rows])
        self.videos = np.asarray([row["source_video"] for row in rows])
        self.methods = np.asarray([row["method"] for row in rows])
        self.frame_probs: Dict[str, np.ndarray] = {}
        for column in rows[0]:
            if column.startswith("prob_fake_"):
                self.frame_probs[column[len("prob_fake_"):]] = np.asarray(
                    [float(row[column]) for row in rows], dtype=np.float64
                )
        if not self.frame_probs:
            raise RuntimeError(f"No prob_fake_* columns in {path}")

        # Video index built once; every aggregation rule reuses it.
        order = list(OrderedDict.fromkeys(self.videos.tolist()))
        self._video_index = [np.flatnonzero(self.videos == video) for video in order]
        self.video_labels = np.asarray(
            [self.labels[idx][0] for idx in self._video_index]
        )
        self.video_groups = np.asarray(
            [self.groups[idx][0] for idx in self._video_index]
        )
        self.video_methods = np.asarray(
            [self.methods[idx][0] for idx in self._video_index]
        )
        self.frames_per_video = float(
            np.mean([len(idx) for idx in self._video_index])
        )

    def aggregate(self, frame_scores: np.ndarray, rule: str) -> np.ndarray:
        function = AGGREGATORS[rule]
        return np.asarray(
            [function(frame_scores[idx]) for idx in self._video_index], dtype=np.float64
        )

    def ensemble_frame_scores(self, members: List[str]) -> np.ndarray:
        """Average member logits per frame -- the standard cheap ensemble."""
        stacked = np.stack([_logit(self.frame_probs[m]) for m in members])
        return _sigmoid(stacked.mean(axis=0))


# ------------------------------------------------------------- calibration --
def fit_temperature(probabilities: np.ndarray, labels: np.ndarray) -> float:
    """Single-parameter temperature minimising NLL on the given scores."""
    logits = _logit(probabilities)
    labels = labels.astype(np.float64)

    def nll(temperature: float) -> float:
        scaled = logits / temperature
        # log-sum-exp form, stable for large |scaled|
        return float(
            np.mean(np.logaddexp(0.0, scaled) - labels * scaled)
        )

    grid = np.geomspace(0.2, 12.0, 80)
    best = min(grid, key=nll)
    refined = np.linspace(best * 0.7, best * 1.4, 60)
    return float(min(refined, key=nll))


def youden_threshold(probabilities: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(probabilities)
    ordered_probs = probabilities[order]
    ordered_labels = labels[order]
    positives = ordered_labels.sum()
    negatives = len(ordered_labels) - positives
    if positives == 0 or negatives == 0:
        return 0.5
    # Sweep every candidate cut once, tracking TPR - FPR.
    tp = positives - np.cumsum(ordered_labels)
    fp = negatives - np.cumsum(1 - ordered_labels)
    j = tp / positives - fp / negatives
    best = int(np.argmax(j))
    return float(ordered_probs[best])


# ------------------------------------------------------------------ sweeps --
def sweep_protocol(protocol: Protocol, ensembles: Dict[str, List[str]]) -> dict:
    """Video AUROC for every (score source, aggregation rule) pair."""
    sources: "OrderedDict[str, np.ndarray]" = OrderedDict(protocol.frame_probs)
    for name, members in ensembles.items():
        if all(member in protocol.frame_probs for member in members):
            sources[name] = protocol.ensemble_frame_scores(members)

    table: dict = {}
    for source_name, frame_scores in sources.items():
        table[source_name] = {}
        for rule in AGGREGATORS:
            video_scores = protocol.aggregate(frame_scores, rule)
            table[source_name][rule] = float(
                binary_metrics(protocol.video_labels, video_scores)["auc_roc"]
            )
    return {"sources": sources, "auc": table}


def cross_fitted_choice(auc_by_protocol: Dict[str, dict], target: str,
                        source_name: str) -> str:
    """Rule that wins on every protocol except ``target``."""
    scores = {rule: [] for rule in AGGREGATORS}
    for name, table in auc_by_protocol.items():
        if name == target or source_name not in table:
            continue
        for rule, value in table[source_name].items():
            if not np.isnan(value):
                scores[rule].append(value)
    usable = {rule: np.mean(values) for rule, values in scores.items() if values}
    if not usable:
        return "mean_prob"
    return max(usable, key=usable.get)


def main():
    parser = argparse.ArgumentParser(
        description="Aggregation / ensemble / calibration sweep over predictions.csv"
    )
    parser.add_argument(
        "--predictions", action="append", nargs=2, metavar=("NAME", "CSV"),
        required=True, help="repeatable: protocol name, predictions.csv path",
    )
    parser.add_argument("--output", default="results/postprocess_sweep")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--reference-rule", default="mean_prob")
    args = parser.parse_args()

    protocols = [Protocol(name, Path(path)) for name, path in args.predictions]
    model_names = sorted(set().union(*[set(p.frame_probs) for p in protocols]))

    ensembles: Dict[str, List[str]] = {}
    if len(model_names) > 1:
        ensembles["ENSEMBLE_all"] = list(model_names)
    for i, a in enumerate(model_names):
        for b in model_names[i + 1:]:
            ensembles[f"ENSEMBLE_{a}+{b}"] = [a, b]

    sweeps = {p.name: sweep_protocol(p, ensembles) for p in protocols}
    auc_by_protocol = {name: sweep["auc"] for name, sweep in sweeps.items()}

    report = {
        "inputs": [
            {
                "protocol": p.name,
                "path": str(p.path),
                "frames": int(len(p.labels)),
                "videos": int(len(p.video_labels)),
                "frames_per_video": round(p.frames_per_video, 2),
                "models": sorted(p.frame_probs),
            }
            for p in protocols
        ],
        "selection": (
            "cross-fitted: the rule reported for a protocol is the rule that "
            "maximised mean video AUROC on the other protocols"
            if len(protocols) > 1 else
            "SINGLE PROTOCOL SUPPLIED -- no cross-fitting possible; the sweep "
            "below is exploratory and must not be reported as a selected result"
        ),
        "aggregation_sweep": auc_by_protocol,
        "selected": {},
        "calibration": {},
    }

    # ---- selected rule per (protocol, source) with a paired bootstrap CI ----
    for protocol in protocols:
        sweep = sweeps[protocol.name]
        selected = {}
        for source_name, frame_scores in sweep["sources"].items():
            rule = cross_fitted_choice(auc_by_protocol, protocol.name, source_name)
            oracle = max(
                sweep["auc"][source_name], key=lambda r: sweep["auc"][source_name][r]
            )
            candidate = protocol.aggregate(frame_scores, rule)
            baseline_scores = protocol.aggregate(frame_scores, args.reference_rule)
            comparison = paired_group_bootstrap_auc(
                protocol.video_labels, candidate, baseline_scores,
                protocol.video_groups, samples=args.bootstrap_samples,
            )
            selected[source_name] = {
                "cross_fitted_rule": rule,
                "cross_fitted_auc": sweep["auc"][source_name][rule],
                "reference_rule": args.reference_rule,
                "reference_auc": sweep["auc"][source_name][args.reference_rule],
                "delta_vs_reference": comparison,
                "oracle_rule": oracle,
                "oracle_auc": sweep["auc"][source_name][oracle],
            }
        report["selected"][protocol.name] = selected

    # ------------------------- calibration, also cross-fitted ---------------
    for protocol in protocols:
        others = [p for p in protocols if p.name != protocol.name]
        entry = {}
        for model in sorted(protocol.frame_probs):
            uncalibrated = protocol.aggregate(protocol.frame_probs[model], "mean_prob")
            base = binary_metrics(protocol.video_labels, uncalibrated, 0.5)
            record = {
                "uncalibrated_at_0.5": {
                    key: base[key] for key in
                    ("auc_roc", "accuracy", "balanced_accuracy", "specificity",
                     "recall", "f1", "ece_15bin")
                }
            }
            donors = [p for p in others if model in p.frame_probs]
            if donors:
                donor_probs = np.concatenate(
                    [p.aggregate(p.frame_probs[model], "mean_prob") for p in donors]
                )
                donor_labels = np.concatenate([p.video_labels for p in donors])
                temperature = fit_temperature(donor_probs, donor_labels)
                calibrated_donor = _sigmoid(_logit(donor_probs) / temperature)
                threshold = youden_threshold(calibrated_donor, donor_labels)
                calibrated = _sigmoid(_logit(uncalibrated) / temperature)
                tuned = binary_metrics(protocol.video_labels, calibrated, threshold)
                record["calibrated"] = {
                    "fitted_on": [p.name for p in donors],
                    "temperature": round(temperature, 4),
                    "threshold": round(threshold, 4),
                    **{key: tuned[key] for key in
                       ("auc_roc", "accuracy", "balanced_accuracy", "specificity",
                        "recall", "f1", "ece_15bin")},
                }
                record["note"] = (
                    "AUROC is invariant to temperature and threshold by "
                    "construction; only the operating-point metrics move."
                )
            else:
                record["calibrated"] = None
            entry[model] = record
        report["calibration"][protocol.name] = entry

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "postprocess_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    _write_markdown(report, output_dir / "postprocess_summary.md")
    print(json.dumps(report["selected"], indent=2, default=str))
    print(f"\nWrote {output_dir / 'postprocess_report.json'}")
    print(f"Wrote {output_dir / 'postprocess_summary.md'}")


def _write_markdown(report: dict, path: Path) -> None:
    lines = ["# Post-processing sweep", "", f"_Selection: {report['selection']}_", ""]
    for entry in report["inputs"]:
        lines.append(
            f"- **{entry['protocol']}** — {entry['videos']} videos, "
            f"{entry['frames']} frames ({entry['frames_per_video']} frames/video)"
        )
    lines.append("")

    for protocol, table in report["aggregation_sweep"].items():
        lines += [f"## {protocol} — video AUROC by aggregation rule", ""]
        rules = list(AGGREGATORS)
        lines.append("| source | " + " | ".join(rules) + " |")
        lines.append("|" + "---|" * (len(rules) + 1))
        for source, values in table.items():
            cells = [f"{values[rule]:.4f}" for rule in rules]
            lines.append(f"| {source} | " + " | ".join(cells) + " |")
        lines.append("")

    for protocol, selected in report["selected"].items():
        lines += [f"## {protocol} — cross-fitted selection", "",
                  "| source | rule | AUROC | vs mean_prob | 95% CI | oracle rule | oracle AUROC |",
                  "|---|---|---|---|---|---|---|"]
        for source, values in selected.items():
            delta = values["delta_vs_reference"]
            lines.append(
                f"| {source} | {values['cross_fitted_rule']} | "
                f"{values['cross_fitted_auc']:.4f} | "
                f"{delta['auc_delta']:+.4f} | "
                f"[{delta['ci_95_low']:+.4f}, {delta['ci_95_high']:+.4f}] | "
                f"{values['oracle_rule']} | {values['oracle_auc']:.4f} |"
            )
        lines.append("")

    for protocol, entry in report["calibration"].items():
        lines += [f"## {protocol} — calibration (AUROC unchanged by design)", "",
                  "| model | acc | bal-acc | specificity | recall | ECE | T | thr |",
                  "|---|---|---|---|---|---|---|---|"]
        for model, record in entry.items():
            raw = record["uncalibrated_at_0.5"]
            lines.append(
                f"| {model} (raw @0.5) | {raw['accuracy']:.4f} | "
                f"{raw['balanced_accuracy']:.4f} | {raw['specificity']:.4f} | "
                f"{raw['recall']:.4f} | {raw['ece_15bin']:.4f} | - | 0.50 |"
            )
            calibrated = record.get("calibrated")
            if calibrated:
                lines.append(
                    f"| {model} (calibrated) | {calibrated['accuracy']:.4f} | "
                    f"{calibrated['balanced_accuracy']:.4f} | "
                    f"{calibrated['specificity']:.4f} | {calibrated['recall']:.4f} | "
                    f"{calibrated['ece_15bin']:.4f} | {calibrated['temperature']:.3f} | "
                    f"{calibrated['threshold']:.3f} |"
                )
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
