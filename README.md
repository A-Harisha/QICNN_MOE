<div align="center">

# QICNN

### Quantum-Inspired CNN for Cross-Dataset Deepfake Detection

*Do variational quantum circuits earn their place in a deepfake detector, or is it the classical machinery around them?*

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![PennyLane](https://img.shields.io/badge/PennyLane-0.36%2B-green.svg)](https://pennylane.ai/)
[![Tests](https://img.shields.io/badge/tests-89%20passed-brightgreen.svg)](tests)
[![Status](https://img.shields.io/badge/IEEE%20Access-under%20review-orange.svg)](#citation)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey.svg)](LICENSE)

<img src="assets/architecture.png" alt="QICNN architecture: detail-preserving ResNet-18, spatial and Haar-frequency tokens, router, four quantum experts, fidelity novelty pooling, gated residual fusion and classifier" width="100%">

</div>

Official code for **"Quantum-Inspired Convolutional Neural Network for
Cross-Dataset Deepfake Detection"** by Harisha and Nishat Afshan Ansari
(IEEE Access, under review).

QICNN places a small ensemble of variational quantum circuits on top of a
ResNet-18 face-forgery detector. It is tested against a **parameter-matched
classical control** with **paired identity-group bootstrap** statistics, so the
contribution of the circuits can be told apart from the contribution of the
classical components around them.

> **Scope.** The circuits run by classical state-vector simulation in
> PennyLane. The paper claims no quantum speedup or hardware quantum advantage.

## Contents

- [Highlights](#highlights)
- [How it works](#how-it-works)
- [Results](#results)
- [Installation](#installation)
- [Datasets](#datasets)
- [Evaluation protocols](#evaluation-protocols)
- [Reproducing the paper](#reproducing-the-paper)
- [Repository layout](#repository-layout)
- [Citation](#citation)

---

## Highlights

- **Spatial and frequency tokens.** A detail-preserving ResNet-18 trunk
  produces four spatial tokens and three Haar-wavelet frequency tokens for each
  face crop.
- **Four quantum experts.** Each expert is an 8-qubit, 3-layer data
  re-uploading circuit with 96 trainable parameters, so the ensemble has 384 in
  total. That is under 0.1% of the trainable branch.
- **Fidelity-based pooling.** Expert outputs are pooled with fidelity-derived
  novelty attention and added back to the classical descriptor through two
  learned scalar gates. With both gates at zero the network reduces to the
  frozen classical baseline.
- **Attribution by design.** The classical control swaps only the 384-parameter
  circuit core for a classical recurrence of the same shape. Everything else is
  identical.
- **Audited evaluation.**
  - Splits are grouped by identity and scores are aggregated per video.
  - Confidence intervals come from 1,000 paired bootstrap resamples with a
    fixed seed.
  - Every report carries fingerprints of the checkpoints that produced it, and
    the evaluators refuse to run on checkpoints without them.

## How it works

### Forward pass

```mermaid
flowchart LR
    A["Face crop<br/>3 x 224 x 224"] --> B["Detail-preserving ResNet-18<br/>512 x 56 x 56 feature map"]
    B --> C["Attention pool<br/>global descriptor c, 512-d"]
    B --> D["Token construction<br/>4 spatial + 3 Haar frequency<br/>= 7 x 512"]
    D --> E{"Router<br/>softmax over 4 experts"}
    E --> F["4 x quantum expert<br/>8 qubits, 3 layers, 96 params each"]
    F --> G["56 observables per expert<br/>Linear + LayerNorm"]
    G --> H["Fidelity novelty pooling<br/>q_s spatial, q_f frequency"]
    H -->|"gamma_s * LN of q_s<br/>+ gamma_f * LN of q_f"| I(("+"))
    C -->|"residual identity path"| I
    I --> J["Classifier<br/>512 to 128 to 2"]
    J --> K["Real / Fake"]
```

Each expert projects its token into an 8-dimensional subspace, encodes it into
an 8-qubit register with per-layer data re-uploading and a trainable entangling
ring, and reads out 56 single-qubit and two-body observables. A circuit has
four trainable parameters per qubit per layer, which gives `3 x 8 x 4 = 96` per
expert and `384` across the four experts.

### The parameter-matched control

The only difference between the two arms is what the 384 core parameters
drive. The comparison therefore tests whether the circuit justifies its scale
and position, not whether variational circuits can do things that size-matched
classical maps cannot.

```mermaid
flowchart LR
    T["Shared by both arms<br/>trunk, tokens, router, projections,<br/>pooling, gates, classifier, training recipe"] --> X{"384-parameter<br/>expert core"}
    X -->|"QICNN"| Q["Variational quantum circuit<br/>state-vector simulation"]
    X -->|"Control"| C["Classical recurrence<br/>same shape, same parameter count"]
    Q --> D["Paired identity-group bootstrap<br/>1,000 resamples, fixed seed"]
    C --> D
    D --> R["Quantum minus classical<br/>difference with 95% CI"]
```

### Evaluation design

```mermaid
flowchart LR
    FF["FaceForensics++ C23<br/>four core manipulations"] -->|"identity-grouped<br/>70 / 15 / 15 split"| M["Models trained on FF++"]
    M --> ID["In-domain<br/>750 videos"]
    M --> PA["Protocol A: unseen manipulations<br/>DeepFakeDetection + FaceShifter<br/>1,300 videos"]
    M --> PB["Protocol B: unseen corpus<br/>Celeb-DF-v2, 518 videos"]
    FF --> J["Joint training<br/>FF++ and Celeb-DF-v3"]
    CD["Celeb-DF-v3<br/>training portion"] --> J
    J --> PC["Protocol C<br/>Celeb-DF-v2, 518 videos"]
```

---

## Results

All numbers are video-level and taken from the manuscript. Confidence
intervals are 95% paired identity-group bootstrap intervals; a dagger marks an
interval that excludes zero.

### In-domain (held-out FF++ C23, 750 videos)

| Model | AUROC | Acc. | F1 | EER | ECE |
|---|---|---|---|---|---|
| Frozen classical baseline | 0.9796 | 0.9360 | 0.9591 | **0.0667** | 0.0161 |
| Global-token QICNN | 0.9807 | 0.9387 | 0.9610 | 0.0733 | 0.0173 |
| **Spatial-frequency QICNN** | **0.9816** | **0.9453** | **0.9654** | 0.0742 | **0.0149** |
| Parameter-matched control | 0.9814 | 0.9387 | 0.9610 | 0.0725 | 0.0165 |

### All protocols, with the matched control

| Protocol | Trained on | Tested on | Videos | Baseline | QICNN | Matched control | Q - C | 95% CI |
|---|---|---|---|---|---|---|---|---|
| In-domain | FF++ | FF++ C23 test | 750 | 0.9796 | 0.9816 | 0.9814 | +0.00026 | [-0.00039, +0.00091] |
| **A**: unseen manipulations | FF++ | DFD + FaceShifter | 1,300 | 0.8925 | **0.9051** | 0.9031 | **+0.00202** † | [+0.00027, +0.00381] |
| **B**: unseen corpus | FF++ | Celeb-DF-v2 | 518 | 0.8653 | 0.8659 | 0.8696 | -0.00365 | [-0.00730, +0.00031] |
| **C**: joint training (e2e) | FF++ + Celeb-DF-v3 | Celeb-DF-v2 | 518 | 0.9106 | 0.9194 | **0.9257** | -0.00631 † | [-0.01207, -0.00120] |

<div align="center">
<img src="assets/roc_curves.png" alt="Video-level ROC curves for the in-domain test, Protocol A and Protocol B" width="95%">
</div>

*Video-level ROC curves: in-domain (left), Protocol A (middle) and Protocol B
(right). Probabilities are averaged within each source video.*

### What the numbers say

- **The gated branch helps on unseen manipulations.** Against the frozen
  baseline, the branch as a whole gains **+0.0126** video AUROC on Protocol A
  (CI [+0.0071, +0.0191]). The matched classical control recovers **+0.0105**
  of that with no circuit at all.
- **The circuit-specific effect is small and protocol-dependent.** The one
  advantage over the control is **+0.0020** on Protocol A. The control is
  ahead on Protocol C (-0.0063, CI excludes zero), though the epoch-matched
  epoch-10 pair ties at +0.00003. In-domain, Protocol B and the self-blended
  comparison, the intervals include zero.
- **Two of five paired comparisons separate the arms, one in each direction.**
  The paper reports this as a measurement, not as a general property of
  variational circuits.
- **Supervision matters more than head design.** Replacing the supervision
  signal with self-blended images gains **+0.0448** on Protocol A, about three
  and a half times the quantum branch's gain. The same change drops Protocol B
  AUROC from 0.8653 to 0.7399.

### Training diagnostics

<div align="center">
<img src="assets/training_diagnostics.png" alt="Training diagnostics over 18 epochs: fusion gate magnitudes and circuit gradient norm" width="70%">
</div>

*One training run over 18 epochs. **(a)** The spatial gate rises from its
initial 0.05 to 0.1008, while the frequency gate stays near zero, so the
network uses the spatial tokens selectively. **(b)** The circuit gradient norm
stays within [0.0084, 0.0535] with no decline.*

---

## Installation

```bash
git clone https://github.com/A-Harisha/QICNN-Quantum-MoE.git
cd QICNN-Quantum-MoE
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The reported runs used Python 3.14.3, PyTorch 2.13 with CUDA 13.0 and
PennyLane 0.45 on Windows 11. To reproduce that environment exactly, run
`pip install -r requirements-lock.txt` instead. On a machine without an NVIDIA
GPU, replace `onnxruntime-gpu` with `onnxruntime` in `requirements.txt`.

### Quick check

```bash
pytest tests -q                       # 89 tests, no dataset required
jupyter notebook notebooks/QICNN_Demo.ipynb
```

The notebook builds a small model and runs a forward pass on synthetic input.
It also shows the quantum encoders.

---

## Datasets

The datasets are not redistributed. Request access from their owners:

- **FaceForensics++ (C23)**: original videos plus Deepfakes, Face2Face,
  FaceSwap, NeuralTextures, DeepFakeDetection and FaceShifter.
- **Celeb-DF**: the scripts read the v3 release layout (`Celeb-real/`,
  `YouTube-real/`, `Celeb-synthesis/`) and keep its official test list.

Faces are cropped with the YuNet detector, which is downloaded to `models/` on
first use. Each run writes identity-grouped 70/15/15 splits and a full audit
trail: `video_manifest.csv`, `manifest.csv`, `extraction_failures.csv` and
`audit.json`.

```bash
# FF++ training corpus (four core manipulations)
python src/data/preprocess_ffpp.py --source <FF++_C23> \
    --output data/ffpp_c23_aligned --frames-per-video 20 --workers 8

# Protocol A: manipulations never seen in training
python src/data/preprocess_ffpp.py --source <FF++_C23> \
    --output data/ffpp_unseen_aligned --methods DeepFakeDetection FaceShifter

# Celeb-DF: 4-frame training set and 20-frame test set
python src/data/preprocess_celebdf.py --source <Celeb-DF-v3> \
    --output data/celebdf_v3_aligned --frames-per-video 4
python src/data/densify_celebdf_test.py --source <Celeb-DF-v3>
```

`--backend cuda` runs face detection on the GPU. In our setup, eight CPU
workers were faster because video decoding is the bottleneck.

## Evaluation protocols

| Protocol | Test set | Trained on |
|---|---|---|
| In-domain | Held-out FF++ split, 750 videos | FF++ |
| **A**: unseen manipulations | FF++ DeepFakeDetection + FaceShifter, 1,300 videos | FF++ |
| **B**: unseen corpus | Celeb-DF-v2 after identity filtering, 518 videos | FF++ |
| **C**: joint training | Same 518 Celeb-DF-v2 videos, 4 frames each | FF++ + Celeb-DF-v3 |

Protocol C is not zero-shot, so its absolute scores cannot be compared with
Protocol B's.

---

## Reproducing the paper

Run all commands from the repository root.

```mermaid
flowchart LR
    P["preprocess_*.py<br/>face crops and manifests"] --> T["train.py<br/>train_sequence.py"]
    T --> E["evaluate_*.py<br/>predictions.csv and report.json"]
    E --> A["evaluate_attribution.py<br/>paired quantum vs classical test"]
```

### 1. Train

```bash
# Frozen classical baseline
python src/train.py --config configs/baseline.yaml

# QICNN and its parameter-matched classical control, both built on that baseline
python src/train_sequence.py --baseline-checkpoint checkpoints/baseline/baseline_best.pt \
    --quantum-config configs/spatial_frequency_tuned.yaml
python src/train_sequence.py --baseline-checkpoint checkpoints/baseline/baseline_best.pt \
    --quantum-config configs/classical_moe_tuned.yaml
```

| Config | Used for |
|---|---|
| `baseline.yaml` | Frozen classical baseline |
| `spatial_frequency_tuned.yaml` | **QICNN (main model)** |
| `classical_moe_tuned.yaml` | Parameter-matched classical control |
| `quantum_tuned.yaml` | Ablation: global tokens instead of spatial-frequency tokens |
| `sbi_*.yaml`, `sbi2_baseline.yaml` | Ablation: self-blended supervision |
| `baseline_ffpp_celebdf.yaml`, `*_ffpp_celebdf_e2e.yaml` | Protocol C, seed 42 |
| `*_ffpp_celebdf_e2e_seed{43,44,45}.yaml`, `*_seed44_ext.yaml` | Multi-seed replication |

<details>
<summary>Development configs</summary>

The remaining configs are development runs that led to the tuned versions:
`config.yaml`, `quantum.yaml`, `spatial_frequency.yaml`,
`spatial_frequency_gated.yaml`, `spatial_frequency_e2e.yaml`,
`spatial_frequency_ffpp_celebdf.yaml`, `prototype_qml.yaml` and `smoke.yaml`.
They are kept so that the logged history stays reproducible.

</details>

### 2. Evaluate

```bash
python src/evaluate_study.py          # in-domain: baseline vs QICNN variants
python src/evaluate_control.py        # in-domain: classical control

# Protocols A and B: pass one --model NAME CONFIG CHECKPOINT per arm
python src/evaluate_generalization.py \
    --model baseline      configs/baseline.yaml                checkpoints/baseline/baseline_best.pt \
    --model quantum_moe   configs/spatial_frequency_tuned.yaml <checkpoint> \
    --model classical_moe configs/classical_moe_tuned.yaml     <checkpoint> \
    --dataset-root data/ffpp_unseen_aligned --output results/<run>

# Paired quantum-vs-classical test on a finished run
python src/evaluate_attribution.py --run results/<run> \
    --candidate <arm> --reference <arm> --output results/attribution_<name>
```

Each evaluation writes the per-frame scores to `predictions.csv` and the
metrics to `report.json`. The report is stamped with fingerprints of the
checkpoints' weights and architecture, and the evaluators refuse to run on
checkpoints without them. Two helpers support this:

- `python src/identify_model.py --all` lists every checkpoint with its
  fingerprint.
- `python src/evaluate_diagnostics.py` inspects the gate and attention
  behaviour of the quantum branch.

### 3. Multi-seed replication (Windows)

The long runs use PowerShell drivers in `scripts/windows/`, which can be
started from any directory:

```powershell
.\scripts\windows\run_e2e_ffpp_celebdf.ps1     # Protocol C pair, seed 42
.\scripts\windows\run_seed_replication.ps1     # seeds 43-45, resumable
.\scripts\windows\watch_training.ps1           # live progress table
```

Then check and score the runs:

```bash
python scripts/check_seed_stopping.py      # did the 12-epoch cap bind?
python scripts/stamp_seed_reports.py       # write provenance reports
python scripts/score_seed_replication.py   # paired Protocol C scores
```

`run_sbi_pipeline.ps1` and `run_sbi_eval.ps1` train and evaluate the
self-blended ablation.

---

## Repository layout

```
assets/                 figures used in this README
configs/                one YAML per experiment
notebooks/              QICNN_Demo.ipynb
scripts/                seed-replication utilities; windows/ holds the PowerShell drivers
src/
  data/                 face extraction, manifests, self-blending, feature caching
  model/                spatial_qicnn.py (QICNN + control), qicnn.py, prototype_qicnn.py
  quantum/              encoders and variational layers
  utils/                training loop, metrics, identity grouping, reproducibility
  train.py, train_sequence.py, evaluate_*.py, identify_model.py
tests/                  pytest suite (89 tests)
```

`data/`, `checkpoints/`, `logs/` and `results/` are created at run time and
are not tracked by git.

## Citation

```bibtex
@article{harisha2026qicnn,
  title   = {Quantum-Inspired Convolutional Neural Network for Cross-Dataset Deepfake Detection},
  author  = {Harisha and Ansari, Nishat Afshan},
  journal = {IEEE Access},
  note    = {Under review},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE).
