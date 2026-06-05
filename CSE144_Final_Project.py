"""
Usage:
    python CSE144_Final_Project.py

Outputs:
    ./checkpoints/best_model.pt   – best validation checkpoint
    ./submission.csv              – Kaggle submission file
"""

import os
import csv
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split, Dataset, Subset
from torchvision import datasets, transforms, models
from PIL import Image

# ─────────────────────────────────────────────
# CONFIG  –  change DATA_ROOT to your dataset path
# ─────────────────────────────────────────────
DATA_ROOT   = "./data"          # must contain train/ and test/ subdirs
CKPT_PATH   = "./checkpoints/best_model.pt"
SUBMIT_PATH = "./submission.csv"

BATCH_SIZE  = 64    # 16 for CPU; 64 for RTX 3060
NUM_WORKERS = 4     # 0 for CPU/Windows; 4 for Linux GPU
NUM_CLASSES = 100
IMG_SIZE    = 224

# Phase 1 – head-only training
P1_EPOCHS   = 25
P1_LR       = 1e-3

# Phase 2 – full fine-tuning
P2_EPOCHS   = 15
P2_LR       = 1e-5

SEED        = 42

# ─────────────────────────────────────────────
# REPRODUCIBILITY
# ─────────────────────────────────────────────
def set_seed(seed: int = 42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark     = False
    torch.backends.cudnn.deterministic = True
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass

set_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"torch {torch.__version__} | device: {device}")

# ─────────────────────────────────────────────
# TRANSFORMS
# ─────────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(p=0.1),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
    transforms.RandomGrayscale(p=0.05),
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.2)),
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# TTA: multiple augmented views averaged at inference
tta_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# ─────────────────────────────────────────────
# DATASET HELPERS
# ─────────────────────────────────────────────
class SubsetWithTransform(Dataset):
    """Wrap a Subset so we can swap its transform independently."""
    def __init__(self, subset: Subset, transform):
        self.subset    = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        img, label = self.subset.dataset.samples[self.subset.indices[idx]]
        img = Image.open(img).convert("RGB")
        return self.transform(img), label


class TestDataset(Dataset):
    """Loads test images sorted numerically (0.jpg, 1.jpg, …, 999.jpg)."""
    def __init__(self, test_dir, transform):
        self.transform = transform
        self.paths     = sorted(
            [os.path.join(test_dir, f) for f in os.listdir(test_dir)
             if f.lower().endswith(".jpg")],
            key=lambda p: int(os.path.splitext(os.path.basename(p))[0])
        )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), int(os.path.splitext(os.path.basename(self.paths[idx]))[0])


# ─────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────
train_dir = os.path.join(DATA_ROOT, "train")
test_dir  = os.path.join(DATA_ROOT, "test")

# Load full training set (transform will be applied per-subset below)
full_train = datasets.ImageFolder(root=train_dir)

# ── Label sanity check ────────────────────────
print("\nVerifying label order:")
for folder_name, idx in full_train.class_to_idx.items():
    if int(folder_name) != idx:
        raise ValueError(
            f"Label mismatch: folder '{folder_name}' mapped to index {idx}. "
            "Fix the dataset or sorting before training."
        )
print("  OK – folder names match indices 0–99")

# 80/20 train/val split
n_total = len(full_train)
n_val   = int(0.2 * n_total)
n_train = n_total - n_val
generator = torch.Generator().manual_seed(SEED)
train_subset, val_subset = random_split(full_train, [n_train, n_val], generator=generator)

train_dataset = SubsetWithTransform(train_subset, train_transform)
val_dataset   = SubsetWithTransform(val_subset,   val_transform)
test_dataset  = TestDataset(test_dir, val_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=NUM_WORKERS)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

print(f"\nDataset sizes  train={n_train}  val={n_val}  test={len(test_dataset)}")

# ─────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────
def build_model(num_classes=NUM_CLASSES):
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)

    # Freeze entire backbone
    for param in model.parameters():
        param.requires_grad = False

    # Replace classifier head
    in_features = model.classifier[1].in_features  # 1280 for B0
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.2),
        nn.Linear(256, num_classes),
    )
    return model

model = build_model().to(device)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total     = sum(p.numel() for p in model.parameters())
print(f"\nModel: EfficientNet-B0  |  trainable params: {trainable:,} / {total:,}")

# ─────────────────────────────────────────────
# TRAINING FUNCTIONS  (reused from HW2)
# ─────────────────────────────────────────────
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

def train_one_epoch(model, loader, optimizer):
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        out  = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()
        bs = yb.size(0)
        total_loss    += loss.item() * bs
        total_correct += (out.argmax(1) == yb).sum().item()
        total_samples += bs
    return total_loss / total_samples, total_correct / total_samples


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        out  = model(xb)
        loss = criterion(out, yb)
        bs = yb.size(0)
        total_loss    += loss.item() * bs
        total_correct += (out.argmax(1) == yb).sum().item()
        total_samples += bs
    return total_loss / total_samples, total_correct / total_samples


# ─────────────────────────────────────────────
# PHASE 1 – HEAD-ONLY TRAINING
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("PHASE 1 – Training classifier head (backbone frozen)")
print("="*60)

optimizer1 = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()), lr=P1_LR
)
scheduler1 = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer1, mode="max", patience=3, factor=0.5, verbose=True
)

os.makedirs(os.path.dirname(CKPT_PATH), exist_ok=True)
best_val_acc = 0.0

for epoch in range(1, P1_EPOCHS + 1):
    tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer1)
    va_loss, va_acc = evaluate(model, val_loader)
    scheduler1.step(va_acc)

    improved = ""
    if va_acc > best_val_acc:
        best_val_acc = va_acc
        torch.save({"model_state_dict": model.state_dict(), "epoch": epoch}, CKPT_PATH)
        improved = "  ← saved"

    print(f"  Epoch {epoch:02d}/{P1_EPOCHS}  "
          f"train {tr_loss:.4f}/{tr_acc:.3f}  "
          f"val {va_loss:.4f}/{va_acc:.3f}{improved}")

print(f"\nPhase 1 best val acc: {best_val_acc:.3f}")

# ─────────────────────────────────────────────
# PHASE 2 – FULL FINE-TUNING
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("PHASE 2 – Fine-tuning entire backbone")
print("="*60)

# Load best Phase-1 weights, then unfreeze everything
ckpt = torch.load(CKPT_PATH, map_location=device)
model.load_state_dict(ckpt["model_state_dict"])

for param in model.parameters():
    param.requires_grad = True

optimizer2 = torch.optim.Adam(model.parameters(), lr=P2_LR, weight_decay=1e-4)
scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer2, T_max=P2_EPOCHS)

for epoch in range(1, P2_EPOCHS + 1):
    tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer2)
    va_loss, va_acc = evaluate(model, val_loader)
    scheduler2.step()

    improved = ""
    if va_acc > best_val_acc:
        best_val_acc = va_acc
        torch.save({"model_state_dict": model.state_dict(), "epoch": P1_EPOCHS + epoch}, CKPT_PATH)
        improved = "  ← saved"

    print(f"  Epoch {epoch:02d}/{P2_EPOCHS}  "
          f"train {tr_loss:.4f}/{tr_acc:.3f}  "
          f"val {va_loss:.4f}/{va_acc:.3f}{improved}")

print(f"\nOverall best val acc: {best_val_acc:.3f}")

# ─────────────────────────────────────────────
# GENERATE SUBMISSION  (with TTA)
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("Generating submission.csv (TTA x5)")
print("="*60)

# Reload best checkpoint
ckpt = torch.load(CKPT_PATH, map_location=device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

TTA_RUNS = 5
test_dataset_tta = TestDataset(test_dir, tta_transform)
test_loader_tta  = DataLoader(test_dataset_tta, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

# Accumulate softmax logits over TTA runs
all_ids     = []
accumulated = None  # will be list of tensors

with torch.no_grad():
    for run in range(TTA_RUNS):
        set_seed(SEED + run)  # different crop/flip each run
        run_logits = []
        run_ids    = []
        for xb, ids in test_loader_tta:
            xb = xb.to(device)
            out = torch.softmax(model(xb), dim=1).cpu()
            run_logits.append(out)
            if run == 0:
                run_ids.extend(ids.tolist())
        run_logits = torch.cat(run_logits, dim=0)
        if accumulated is None:
            accumulated = run_logits
            all_ids = run_ids
        else:
            accumulated += run_logits

# Clean predictions using standard val transform (for test images in order)
test_dataset_clean = TestDataset(test_dir, val_transform)
test_loader_clean  = DataLoader(test_dataset_clean, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

clean_logits = []
clean_ids    = []
with torch.no_grad():
    for xb, ids in test_loader_clean:
        out = torch.softmax(model(xb.to(device)), dim=1).cpu()
        clean_logits.append(out)
        clean_ids.extend(ids.tolist())
clean_logits = torch.cat(clean_logits, dim=0)

# Average TTA + clean pass
final_logits = (accumulated + clean_logits) / (TTA_RUNS + 1)
predictions  = final_logits.argmax(dim=1).tolist()

with open(SUBMIT_PATH, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["ID", "Label"])
    for img_id, pred in zip(clean_ids, predictions):
        writer.writerow([img_id, pred])

print(f"Saved {len(predictions)} predictions → {SUBMIT_PATH}")
print("\nDone! Submit submission.csv to Kaggle.")
