# Skinrisk — Dermatoscopic Lesion Classifier

A clinical-decision-support classifier for dermatoscopic skin lesions: predicts the lesion
type from a dermatoscope image among 8 classes (HAM10000 + ISIC2019 + PAD-UFES-20 taxonomy).

> ⚠️ **Disclaimer.** This is a research tool intended for healthcare professionals as a
> decision aid. It does not provide a medical diagnosis and does not replace consultation
> and clinical examination by a qualified dermatologist. **Biopsy remains the reference for
> any definitive diagnosis.** When in doubt, always consult a healthcare professional.

## What's in the repo

This repository contains the **code only** — dataset images and trained checkpoints are not
included (sizes prohibit it; see [Data](#data) and [Reproducibility](#reproducibility)).

```
skinrisk/
├── README.md                       ← this file
├── requirements.txt                ← PyTorch / CUDA path (production)
├── requirements-mlx.txt            ← Apple Silicon MLX path (experimental)
├── docs/
│   ├── operating_procedure_fr.md   ← step-by-step training howto (French)
│   └── spec_fr.md                  ← original technical spec (French)
├── src/
│   ├── data/                       ← taxonomies, datasets, splits
│   ├── models/                     ← classifier wrappers (B7, DINOv2)
│   └── training/                   ← trainers, metrics
├── scripts/                        ← entry points (train/evaluate/predict/smoke)
├── configs/                        ← YAML configs for each run
├── app.py                          ← Gradio web UI (Base model)
└── app-large.py                    ← Gradio web UI (Large model)
```

## Approaches explored

The repo holds two parallel training stacks. Both build on the same data pipeline.

| Stack | Hardware | Backbone | Status |
|---|---|---|---|
| **PyTorch + CUDA** | NVIDIA A100 80GB | DINOv2-Base / DINOv2-Large via `timm` | **Production** — best results |
| PyTorch + MPS | Apple Silicon (M-series) | EfficientNet-B7 via `timm` | Abandoned (kernel panics under memory pressure for full fine-tune) |
| MLX + Apple Silicon | M-series | DINOv2 via `mlx-image` | Functional but ~3.5× slower than CUDA, used as fallback |

The README below summarises the **A100 / DINOv2-Base** run that produced the headline
numbers. See [`docs/operating_procedure_fr.md`](docs/operating_procedure_fr.md) for the MLX
fallback procedure.

---

## A100 training run — Dermoset v1, 8 classes

**Hardware**: NVIDIA A100 80GB PCIe (RunPod)
**Backbone**: `vit_base_patch14_dinov2.lvd142m` (DINOv2-Base, 86.8 M parameters)
**Training time**: ~50 min for 12 epochs
**Best checkpoint**: epoch 8

### Configuration

| | |
|---|---|
| Dataset | Dermoset v1 (HAM10000 + ISIC 2019 + derm12345 + PAD-UFES-20) |
| Train / Val / Test | 31,465 / 3,892 / 4,222 (4,181 valid after missing-file filter) |
| Classes | 8 — `NV`, `MEL`, `BCC`, `AK`, `SCC`, `BKL`, `DF`, `VASC` |
| Critical classes | `MEL`, `BCC`, `AK`, `SCC` (cancers and pre-cancers) |
| Image size | 518² (DINOv2 native, patch14) |
| Batch size | 64 (no gradient accumulation) |
| Precision | bf16 autocast |
| Sampler | `WeightedRandomSampler` (inverse-frequency) |
| Loss | Weighted CE + critical-class boost ×1.5 + label smoothing 0.05 |
| Phase 1 / Phase 2 | 4 epochs head-only (lr 1e-3) + 8 epochs full backbone (lr 5e-6) |

### Test-set metrics (4,181 samples)

| Metric | Value | Target | Status |
|---|---|---|---|
| **Macro AUC** | **0.9213** | > 0.92 | ✅ met |
| Macro F1 | 0.4820 | — | — |
| Accuracy | 0.4987 | — | — |
| **Critical recall ↓ (min)** | **0.7059** | > 0.80 | ⚠️ close (driven by SCC) |
| Critical recall mean | **0.7514** | — | — |
| Critical false-negatives | 317 / 1,314 | — | 24.1% missed |

### Per-class breakdown (test set)

| Class | Critical | Support | Precision | **Recall** | AUC |
|---|---|---|---|---|---|
| NV | no | 2,457 | 0.995 | 0.343 | 0.951 |
| **MEL** | ✓ | 565 | 0.277 | **0.765** | 0.818 |
| **BCC** | ✓ | 469 | 0.744 | **0.750** | 0.960 |
| **AK** | ✓ | 195 | 0.445 | **0.785** | 0.962 |
| **SCC** | ✓ | 85 | 0.282 | **0.706** | 0.907 |
| BKL | no | 343 | 0.426 | 0.545 | 0.833 |
| DF | no | 35 | 0.135 | 0.886 | 0.950 |
| VASC | no | 32 | 0.359 | 0.875 | 0.989 |

### Reading the numbers

**Targets met or near**:
- ✅ Macro AUC 0.92 hit.
- ✅ Recall MEL 76.5%, BCC 75.0%, AK 78.5% — within 5 points of the 80% target.
- ⚠️ Recall SCC 70.6% — the hardest critical class (only 85 test samples, smallest minority).
- ✅ Per-class AUC 0.82–0.99 — features learned discriminate well; the bottleneck is argmax calibration.

**Expected weak points**:
- NV recall at 34%: the sampler pushes the model away from this dominant class (74% of the dataset). Almost-perfect precision (99.5%) compensates — when the model says NV, it is right.
- BKL recall at 54%: classic confusion with pigmented MEL.

### Training trajectory (validation set)

| Epoch | Phase | val AUC | val F1 | crit min | crit mean | Score |
|---|---|---|---|---|---|---|
| 1 | P1 | 0.898 | 0.233 | 0.071 | 0.523 | 0.933 |
| 2 | P1 | 0.896 | 0.275 | 0.264 | 0.590 | 1.028 |
| 3 | P1 | 0.878 | 0.244 | 0.171 | 0.576 | 0.964 |
| 4 | P1 | 0.899 | 0.281 | 0.199 | 0.586 | 0.998 |
| 5 | P2 | 0.929 | 0.404 | 0.544 | 0.634 | 1.201 |
| 6 | P2 | 0.920 | 0.379 | 0.537 | 0.696 | 1.189 |
| 7 | P2 | 0.935 | 0.468 | 0.607 | 0.723 | 1.239 |
| **8** | **P2** | **0.929** | **0.473** | **0.640** | **0.745** | **1.249** ⭐ best |
| 9 | P2 | 0.930 | 0.500 | 0.494 | 0.705 | 1.177 |
| 10 | P2 | 0.927 | 0.521 | 0.584 | 0.739 | 1.219 |
| 11 | P2 | 0.929 | 0.538 | 0.596 | 0.723 | 1.227 |
| 12 | P2 | 0.928 | 0.547 | 0.562 | 0.711 | 1.209 |

`Score = AUC + 0.5 × critmin`. AUC stabilises at ~0.93 from epoch 5; macro-F1 keeps
climbing; `critmin` oscillates around 60% in phase 2.

### What's left to push past 80% recall on every critical class

1. **Larger backbone** — DINOv2-Large was tried in a follow-up run; mixed result (better on AK/SCC, worse on MEL/BCC). Not decisive on its own.
2. **Ensemble Base + Large** — averaging softmax of independent runs typically adds 3–5 points on minority recall.
3. **More SCC data** — 1,107 training samples is the bottleneck for the rarest critical class.
4. **Hard mining** on the BKL ↔ MEL and NV ↔ rest confusions.
5. **Test-time augmentation** at inference — a built-in TTA path is provided in the predict / Gradio scripts (`--tta 8`).

---

## Setup

### Production path (PyTorch + CUDA)

```bash
conda create -n skinrisk-cuda python=3.11 -y
conda activate skinrisk-cuda
pip install -r requirements.txt
```

### Apple Silicon path (MLX, experimental)

```bash
conda create -n skinrisk-mlx python=3.11 -y
conda activate skinrisk-mlx
pip install -r requirements-mlx.txt
```

## Data

The dataset is **not** included. Image files come from public sources:

- HAM10000: <https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T>
- ISIC 2019: <https://challenge2019.isic-archive.com/>
- PAD-UFES-20: <https://data.mendeley.com/datasets/zr7vgbcyr2>
- ISIC 2020 (used in the older 7-class pipeline): <https://challenge2020.isic-archive.com/>

The Dermoset-v1 manifest used here merges these four sources, deduplicates, and stratifies
into train/val/test (70/15/15) with patient-level grouping. The manifest schema is:

```
src_id, source, modality, label, patient_id, dst_path, split
```

Where `dst_path` is a relative path like `processed/isic2019/ISIC_0000000.jpg`.

## Reproducibility

After cloning + setting up the environment:

1. Build (or download) the dataset under a chosen `DATASET_ROOT`, with images in
   `<DATASET_ROOT>/processed/{ham10000,isic2019,derm12345,padufes20}/` and a manifest at
   `<DATASET_ROOT>/manifests/dermoset_v1.parquet`.
2. Edit `configs/training_dermoset.yaml` to point `paths.manifest` and `paths.dataset_root`
   at your `DATASET_ROOT`.
3. Train:
   ```bash
   python scripts/train_torch_v2.py --config configs/training_dermoset.yaml
   ```
4. Evaluate:
   ```bash
   python scripts/evaluate_torch_v2.py \
       --checkpoint models/dermoset_v1/best_model.pth \
       --output-dir results/dermoset_v1_test
   ```
5. (Optional) launch the Gradio UI:
   ```bash
   python app.py                                       # uses default checkpoint
   python app.py --checkpoint path/to/best_model.pth   # custom checkpoint
   ```

## Repository layout

| Path | Purpose |
|---|---|
| `src/data/taxonomy_v2.py` | 8-class dermoset taxonomy + critical-class set |
| `src/data/dataset_v2.py` | PyTorch `Dataset` over the parquet manifest, albumentations transforms, sampler weights |
| `src/data/splits.py` | Build the legacy 7-class HAM/ISIC manifest (kept for reference) |
| `src/data/taxonomy.py`, `dataset.py` | Older 7-class HAM10000 path |
| `src/models/classifier_torch_v2.py` | DINOv2 timm wrapper + classification head |
| `src/models/classifier_mlx.py` | DINOv2 via mlx-image (experimental) |
| `src/models/classifier.py` | EfficientNet-B7 (older PyTorch MPS attempts) |
| `src/training/trainer_torch_v2.py` | Production trainer: 2-phase, weighted CE + sampler, MLflow, bf16 |
| `src/training/trainer_mlx.py` | MLX equivalent |
| `src/training/metrics.py` | Per-class metrics + critical-class aggregations |
| `scripts/train_torch_v2.py`, `evaluate_torch_v2.py`, `predict_torch_v2.py` | Production entry points |
| `scripts/train_mlx.py`, `evaluate_mlx.py`, `predict_mlx.py` | MLX entry points |
| `scripts/smoke_torch_v2.py`, `sanity_mlx.py`, `smoke_test.py` | Quick end-to-end checks |
| `configs/training_dermoset.yaml` | DINOv2-Base @ 518² production config |
| `configs/training_dermoset_large.yaml` | DINOv2-Large @ 518² (follow-up run) |
| `configs/training_*.yaml` | Other historical configs |
| `app.py`, `app-large.py` | Gradio UIs (different default checkpoints, ports 7860 / 7861) |

## License & medical-use disclaimer

This project is licensed under the **Apache License 2.0** — see [`LICENSE`](LICENSE) for
the full text.

A separate [`NOTICE`](NOTICE) file contains:
- The required Apache 2.0 attribution.
- A **medical-device / clinical-use disclaimer** that goes beyond the standard
  Apache 2.0 warranty waiver (Sections 7 & 8). Skinrisk is research software, **not** a
  certified medical device, and must not be used as one. Anyone redistributing or building
  on Skinrisk is required by Apache 2.0 §4(d) to preserve the `NOTICE` file.

The training data referenced in this repository (HAM10000, ISIC 2019, ISIC 2020,
PAD-UFES-20, derm12345) is governed by each dataset's own license and is **not
redistributed** here.

## Acknowledgements

- DINOv2 — Meta AI, weights ported by [`timm`](https://github.com/huggingface/pytorch-image-models)
- HAM10000, ISIC, PAD-UFES-20 contributors
- `mlx-image` by Riccardo Musmeci

---

> ⚠️ Reminder — this is decision-support software, not a diagnostic device.
> Biopsy remains the reference standard for any definitive diagnosis.
