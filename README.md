# Geminet — Reproduction

Reproduction of **Geminet**: a learned traffic engineering (TE) system that uses edge-level dual variables (λ) and two MLPs to compute near-optimal path split ratios in milliseconds.

> This repository contains a full reproduction of the core Geminet algorithm, including training, evaluation, and a zero-shot cross-topology transfer experiment.

---

## Directory Layout

```
Geminet/
├── geminet.py              # Main CLI entry (train / eval)
├── geminet_helper.py       # Argument definitions
├── eval_baseline.py        # Compare Geminet vs Uniform vs LP Optimal
├── eval_transfer.py        # Zero-shot cross-topology transfer evaluation
├── src/
│   ├── config.py           # DATA_DIR / MODEL_DIR / RESULT_DIR
│   ├── geminet_env.py      # Topology loading, incidence matrices, path slices
│   ├── data_loader.py      # .hist / .opt traffic matrix loading
│   ├── model.py            # GeminetModel: MLP1 (init λ) + MLP2 (Δλ)
│   ├── decoder.py          # Grouped Softmin: λ → path split ratios
│   ├── loss.py             # Imitation loss + congestion-aware loss
│   ├── evaluator.py        # MLU evaluation
│   ├── trainer.py          # Training / evaluation loop
│   └── Data/
│       ├── GEANT/          # GÉANT topology + traffic matrices
│       ├── Facebook_pod_a/ # Facebook pod-a topology + traffic matrices
│       └── Facebook_pod_b/ # Facebook pod-b topology + traffic matrices
└── Model/
    └── geminet_scale02_long_latest.pt  # Trained checkpoint (GÉANT, demand_scale=0.2)
```

---

## Environment

- Python 3.8 or 3.9
- PyTorch ≥ 1.12
- See `requirements.txt` for full dependency list

```bash
pip install -r requirements.txt
```

---

## Quick Start

### Train

```bash
# Train on GÉANT with demand_scale=0.2 (recommended)
python geminet.py --topo_name GEANT --demand_scale 0.2 --epochs 30
```

### Evaluate (Geminet vs Uniform vs LP Optimal)

```bash
# Evaluate on GÉANT (uses trained checkpoint)
python eval_baseline.py --topo_name GEANT --demand_scale 0.2
```

### Zero-shot Cross-topology Transfer

```bash
# Transfer GÉANT-trained MLP weights to Facebook_pod_a (no retraining)
python eval_transfer.py
```

---

## Key Results

### Performance on GÉANT (1000 TMs)

| demand_scale | Uniform MLU | Geminet MLU | LP Optimal | Improvement |
|:---:|:---:|:---:|:---:|:---:|
| 0.15 | 2.450 | 0.859 | 0.266 | **65.0%** |
| 0.20 | 3.267 | 1.162 | 0.355 | **64.4%** |
| 0.25 | 4.084 | 1.470 | 0.444 | **64.0%** |

### Zero-shot Transfer: GÉANT → Facebook_pod_a

| Method | Avg MLU | P50 | P90 |
|:---:|:---:|:---:|:---:|
| Uniform Split | 1.255 | 1.318 | 1.585 |
| Geminet (transferred) | 1.687 | 1.732 | 2.323 |
| LP Optimal | 0.762 | 0.797 | 0.990 |

> Zero-shot transfer degrades performance (-34.5% vs Uniform), revealing that MLP weights are **dimensionally** topology-agnostic but **semantically** coupled to the training topology's physical statistics. Fine-tuning on the target topology is required for cross-topology deployment.

---

## Model Architecture

```
demand [B, K]
    │
    ▼
MLP1 (2 → 128 → 1)          # per-path: [demand, bottleneck_cap] → path potential
    │  aggregate via path_to_edges
    ▼
λ [B, E]                     # initial edge dual variables
    │
    ▼  ×L iterations (L=10)
MLP2 (4 → 128 → 1)          # per-edge: [flow, capacity, λ, MLU] → Δλ
    │  λ ← λ + Δλ
    ▼
Decoder (Grouped Softmin)    # λ → path split ratios
    │
    ▼
split ratios [B, P]
```

---

## Citation

If you use this reproduction, please also cite the original Geminet paper.
