"""
PLO8: Reproducible Training Pipeline for DenseNet-121 CXR Classifier
- Trains strictly on the patient-disjoint training split.
- Selects best checkpoint strictly on validation macro-AUROC.
- Logs full training curves and saves best model weights + predictions for val & test.
"""

import json
import platform
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

from model import CXRDataset, DenseNet121CXR, TARGET_CLASSES, get_transforms, seed_everything

SEED = 42
EPOCHS = 12
BATCH_SIZE = 32
LR = 1.5e-4
WEIGHT_DECAY = 1e-4
IMG_SIZE = 224
PATIENCE = 4

BASE_DIR = Path(__file__).resolve().parent  # repository root (this folder)
PROC_DIR = BASE_DIR / "data_cache" / "nih_processed"
CKPT_DIR = BASE_DIR / "checkpoints"
RES_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "figures"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def predict_loader(model, loader, device):
    model.eval()
    all_logits, all_targets, all_ids = [], [], []
    for x, y, img_ids in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = model(x)
        all_logits.append(logits.float().cpu().numpy())
        all_targets.append(y.numpy())
        all_ids.extend(img_ids)
    logits = np.concatenate(all_logits, axis=0)
    probs = 1.0 / (1.0 + np.exp(-logits))
    targets = np.concatenate(all_targets, axis=0)
    return probs, logits, targets, all_ids


def compute_macro_auc(y_true, y_prob):
    aucs = {}
    for i, c in enumerate(TARGET_CLASSES):
        aucs[c] = float(roc_auc_score(y_true[:, i], y_prob[:, i]))
    return float(np.mean(list(aucs.values()))), aucs


def main():
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training DenseNet-121 on device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    df = pd.read_csv(PROC_DIR / "nih_manifest_splits.csv")
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    # Verify zero patient leakage before training
    assert len(set(train_df["patient_id"]) & set(val_df["patient_id"])) == 0
    assert len(set(train_df["patient_id"]) & set(test_df["patient_id"])) == 0
    assert len(set(val_df["patient_id"]) & set(test_df["patient_id"])) == 0

    train_tf, eval_tf = get_transforms(IMG_SIZE)
    train_loader = DataLoader(CXRDataset(train_df, train_tf), batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(CXRDataset(val_df, eval_tf), batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(CXRDataset(test_df, eval_tf), batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))

    # Clamped class-imbalance pos_weight on training split ONLY
    pos_counts = train_df[TARGET_CLASSES].sum(axis=0).values.astype(np.float32)
    neg_counts = len(train_df) - pos_counts
    pos_weight_raw = neg_counts / np.maximum(pos_counts, 1.0)
    # Softened sqrt/clamped positive weight preserves calibration while mitigating minority under-prediction
    pos_weight = np.clip(np.sqrt(pos_weight_raw), 1.0, 5.0)
    print("Training positive counts:", dict(zip(TARGET_CLASSES, pos_counts.astype(int).tolist())))
    print("Clamped sqrt pos_weight:", dict(zip(TARGET_CLASSES, np.round(pos_weight, 3).tolist())))

    model = DenseNet121CXR(num_classes=len(TARGET_CLASSES), dropout=0.2, pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    best_val_auc = -1.0
    best_epoch = -1
    no_improve = 0
    history = []
    ckpt_path = CKPT_DIR / "densenet121_cxr_best.pt"
    t0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for x, y, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        train_loss = running_loss / max(n_batches, 1)
        val_probs, _, val_targets, _ = predict_loader(model, val_loader, device)
        val_macro_auc, val_aucs = compute_macro_auc(val_targets, val_probs)

        rec = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": round(train_loss, 4),
            "val_macro_auroc": round(val_macro_auc, 4),
            "val_auroc_per_class": {k: round(v, 4) for k, v in val_aucs.items()},
        }
        history.append(rec)
        print(f"Epoch {epoch:02d}/{EPOCHS} | loss={train_loss:.4f} | val_macro_AUC={val_macro_auc:.4f} | {rec['val_auroc_per_class']}")

        if val_macro_auc > best_val_auc:
            best_val_auc = val_macro_auc
            best_epoch = epoch
            no_improve = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_macro_auroc": val_macro_auc,
                "target_classes": TARGET_CLASSES,
                "pos_weight": pos_weight.tolist(),
                "seed": SEED,
            }, ckpt_path)
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"Early stopping triggered at epoch {epoch} (best epoch {best_epoch}, val_macro_AUC={best_val_auc:.4f}).")
                break

    elapsed_sec = round(time.time() - t0, 1)

    # Load best checkpoint and export validation & held-out test predictions
    best = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model_state_dict"])

    for split_name, loader, sub_df in [("val", val_loader, val_df), ("test", test_loader, test_df)]:
        probs, logits, _, img_ids = predict_loader(model, loader, device)
        out_df = sub_df.drop(columns=["image_path"]).copy()  # no local paths in shared results
        for i, c in enumerate(TARGET_CLASSES):
            out_df[f"prob_{c}"] = probs[:, i]
            out_df[f"logit_{c}"] = logits[:, i]
        out_df.to_csv(RES_DIR / f"PLO8_{split_name}_predictions.csv", index=False)

    # Save training log & plot learning curves
    train_summary = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "seed": SEED,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torchvision_version": __import__("torchvision").__version__,
        "architecture": "DenseNet-121 (ImageNet-1K pretrained, Dropout=0.2)",
        "img_size": IMG_SIZE,
        "batch_size": BATCH_SIZE,
        "optimizer": f"AdamW(lr={LR}, weight_decay={WEIGHT_DECAY})",
        "scheduler": f"CosineAnnealingLR(T_max={EPOCHS})",
        "pos_weight": dict(zip(TARGET_CLASSES, np.round(pos_weight, 3).tolist())),
        "best_epoch": best_epoch,
        "best_val_macro_auroc": round(best_val_auc, 4),
        "training_seconds": elapsed_sec,
        "history": history,
    }
    with open(RES_DIR / "PLO8_training_log.json", "w", encoding="utf-8") as f:
        json.dump(train_summary, f, indent=2)

    # Plot training dynamics
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=300)
    ep = [h["epoch"] for h in history]
    ax1.plot(ep, [h["train_loss"] for h in history], "o-", color="#1B365D", lw=2)
    ax1.set_title("(A) Training Loss (Weighted BCE)", fontweight="bold", color="#1B365D")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.grid(True, ls=":", alpha=0.5)

    ax2.plot(ep, [h["val_macro_auroc"] for h in history], "D-", color="#111827", lw=2.3, label="Macro Val AUROC")
    colors = ["#0F766E", "#1D4ED8", "#D97706"]
    for c, col in zip(TARGET_CLASSES, colors):
        ax2.plot(ep, [h["val_auroc_per_class"][c] for h in history], "--", color=col, lw=1.7, label=c.replace("_", "/"))
    ax2.axvline(best_epoch, color="#B91C1C", ls=":", lw=1.4, label=f"Best ckpt (Ep {best_epoch})")
    ax2.set_title("(B) Validation AUROC Trajectory", fontweight="bold", color="#1B365D")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("AUROC"); ax2.grid(True, ls=":", alpha=0.5)
    ax2.legend(fontsize=7.6, loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_PLO8_training_curves.png", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Training finished in {elapsed_sec}s. Best epoch={best_epoch}, Val Macro AUROC={best_val_auc:.4f}")


if __name__ == "__main__":
    main()
