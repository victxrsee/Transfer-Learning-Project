# CSE 144 Final Project — Transfer Learning Image Classification

**Author:** Victor Chen (CruzID: vchen44)
**Course:** UC Santa Cruz CSE 144 — Applied Machine Learning (Winter 2026)
**Kaggle public leaderboard:** **74%** accuracy

A 100-class image classification challenge solved with transfer learning. The
task: train on ~1,079 labeled images (~10 per class) and classify 1,036 unseen
test images, then submit predictions to a
[Kaggle competition](https://www.kaggle.com/competitions/ucsc-cse-144-winter-2026-final-project/).
The grading floor is 60% test accuracy; everything above that earns bonus points.

---

## Why transfer learning

With only ~10 images per class, training a deep CNN from scratch is hopeless —
there isn't enough data to learn good low-level features. Instead we start from a
backbone pretrained on ImageNet (which already knows edges, textures, and object
parts) and adapt it to the new 100-class task.

## Approach

A **two-phase** training pipeline on a **ConvNeXt-Tiny** (ImageNet1K) backbone:

1. **Phase 1 — head-only warmup (30 epochs).** The backbone is frozen and only a
   new classifier head is trained. Freezing prevents large gradients from the
   randomly-initialized head from corrupting the pretrained features early on.
   - Head: `LayerNorm2d(768) → Flatten → Dropout(0.3) → Linear(768, 256) → ReLU → Dropout(0.2) → Linear(256, 100)`
   - Loss: cross-entropy with label smoothing (ε = 0.1)
   - Optimizer: Adam, lr = 1e-3, CosineAnnealingLR

2. **Phase 2 — full fine-tuning (35 epochs).** The whole network is unfrozen and
   trained with **differential learning rates** — a small rate on the backbone to
   avoid overwriting ImageNet features, a 10× larger rate on the head.
   - Optimizer: AdamW (backbone lr = 5e-5, head lr = 5e-4), weight decay = 2e-4
   - 3-epoch linear warmup → CosineAnnealingLR, gradient clipping (max norm 1.0)
   - **Mixup** augmentation (α = 0.2)
   - **Stochastic Weight Averaging (SWA)** over the final 10 epochs

At inference, predictions are averaged over **11 passes** (10 augmented TTA + 1
clean) to reduce variance.

## Dataset

| | |
|---|---|
| Classes | 100 (labels 0–99) |
| Train images | ~1,079 (~10 per class) |
| Test images | 1,036 |

- `data/train/` holds subfolders `"0"`–`"99"`, one per class. **Label gotcha:**
  `ImageFolder` sorts class folders alphabetically, which mis-orders numeric
  names — the code rebuilds `class_to_idx` with integer sorting and a runtime
  sanity check asserts folder `"k"` → label `k`.
- All images resized to **224×224** and normalized with ImageNet statistics.
- Training augmentations: random horizontal/vertical flips, rotation (30°),
  color jitter, grayscale, perspective, resized crop (scale 0.6–1.0), and random
  erasing. Validation/test use resize + normalize only.

## Results — score progression

| Score | Configuration |
|------:|---------------|
| ~53% | EfficientNet-B0 baseline (80/20 split) |
| 61% | EfficientNet-B2 + differential LRs + Mixup + TTA |
| 68% | Train on full dataset + SWA |
| **74%** | **ConvNeXt-Tiny** (final, best) |

The single largest gain (+6%) came from switching the backbone to ConvNeXt-Tiny
(stronger ImageNet features transfer better in this few-shot setting). Removing
the validation split to train on all 1,079 images gave a consistent +7% — with
only 10 images per class, every example matters.

**What didn't work:** Mixup α = 0.4 (unstable), higher dropout (hurt Phase 1),
label smoothing ε = 0.15 (no benefit), and RandAugment (too aggressive for ~10
images/class). Over-regularizing consistently hurt more than under-regularizing.

## Reproducibility

- Global seed `SEED = 42`; `set_seed()` seeds Python/NumPy/Torch, disables cuDNN
  benchmarking, and enables deterministic algorithms. `CUBLAS_WORKSPACE_CONFIG=:4096:8`
  is set before any CUDA call. Each TTA run uses `SEED + run_index`.
- Environment: Python 3.10+, PyTorch 2.x (CUDA build), TorchVision, Pillow, NumPy.
  Trained on an NVIDIA RTX 3070 (8 GB), ~20–30 min per run.

```bash
# Install dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install pillow numpy

# Place data at data/train/<0..99>/*.jpg and data/test/*.jpg, then:
python CSE144_Final_Project.py
```

The script runs Phase 1, saves `checkpoints/best_model.pt`, runs Phase 2, saves
the SWA model, then runs TTA inference and writes `submission.csv`.

## Repository contents

| File | Description |
|------|-------------|
| [CSE144_Final_Project.py](CSE144_Final_Project.py) | Training + inference script |
| [CSE144_Transfer_Learning_Project_Report_Victor_Chen.pdf](CSE144_Transfer_Learning_Project_Report_Victor_Chen.pdf) | Full project report |

> **Note on the included script.** The committed `CSE144_Final_Project.py` is the
> earlier **EfficientNet-B0 baseline** (the two-phase frozen-head → fine-tune
> pipeline with 5-pass TTA). The report documents the final **ConvNeXt-Tiny + SWA
> + Mixup** model that reached 74%. Trained model weights are not included here —
> per the assignment they are delivered via a separate Google Drive link.

## References

1. Liu et al., "A ConvNet for the 2020s," CVPR 2022 (ConvNeXt).
2. Tan & Le, "EfficientNet," ICML 2019.
3. Zhang et al., "mixup: Beyond Empirical Risk Minimization," ICLR 2018.
4. Izmailov et al., "Averaging Weights Leads to Wider Optima," UAI 2018.
