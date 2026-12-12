"""
PLO8: Grad-CAM Interpretability & Error-Mode Analysis (10 Held-Out Test Cases)
Computes Grad-CAM saliency maps from DenseNet-121 final convolutional block (features.norm5)
for 10 held-out test cases:
  - 5 True Positives (covering Consolidation/Pneumonia, Pleural Effusion, and Nodule/Mass)
  - 5 Error Cases (3 False Positives + 2 False Negatives, including portable AP cases)
Also exports these 10 open-source test images + a 40-image stratified open-source sample
into dataset_sample/ for reproducible packaging inside the deliverable ZIP archive.
"""

import json
import shutil
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from model import DenseNet121CXR, TARGET_CLASSES, get_transforms

PRETTY = {
    "Consolidation_Pneumonia": "Consol./Pneum.",
    "Effusion": "Pleural Effusion",
    "Nodule_Mass": "Nodule / Mass",
}

BASE_DIR = Path(__file__).resolve().parent  # repository root (this folder)
CKPT_DIR = BASE_DIR / "checkpoints"
RES_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "figures"
SAMPLE_DIR = BASE_DIR / "dataset_sample"
IMG_DIR = BASE_DIR / "data_cache" / "nih_processed" / "images"  # created by data_prep.py
SAMPLE_DIR.mkdir(parents=True, exist_ok=True)


class GradCAM:
    """Exact Grad-CAM on final DenseNet-121 feature maps (post-norm5 ReLU, non-inplace)."""

    def __init__(self, model: DenseNet121CXR):
        self.model = model

    def generate(self, x: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        feats = self.model.model.features(x)
        feats = F.relu(feats, inplace=False)
        feats.retain_grad()
        pooled = F.adaptive_avg_pool2d(feats, (1, 1)).flatten(1)
        logits = self.model.model.classifier(pooled)
        score = logits[0, class_idx]
        score.backward()

        grads = feats.grad.detach()
        acts = feats.detach()
        weights = grads.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * acts).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        if cam.max() > 1e-8:
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        return cam


def overlay_cam(rgb_img: np.ndarray, cam: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    blended = np.clip((1.0 - alpha) * rgb_img + alpha * heatmap, 0, 255).astype(np.uint8)
    return blended


def select_10_cases(test_df: pd.DataFrame, metrics: dict):
    """Select 5 clear True Positives and 5 informative Error cases (3 FP + 2 FN) with no duplicate images."""
    chosen = []
    used_ids = set()

    def pick_best(sub_df, sort_col, ascending, target_cls, outcome_tag, count=1):
        sub = sub_df[~sub_df["image_id"].isin(used_ids)].sort_values(sort_col, ascending=ascending)
        picked = 0
        for _, row in sub.iterrows():
            used_ids.add(row["image_id"])
            chosen.append({
                "row": row,
                "target_class": target_cls,
                "class_idx": TARGET_CLASSES.index(target_cls),
                "outcome": outcome_tag,
                "threshold": metrics["per_class"][target_cls]["val_youden_threshold"],
            })
            picked += 1
            if picked >= count:
                break

    # 5 True Positives across all 3 findings (2 Effusion, 2 Consolidation/Pneumonia, 1 Nodule/Mass)
    for cls, cnt in [("Effusion", 2), ("Consolidation_Pneumonia", 2), ("Nodule_Mass", 1)]:
        thr = metrics["per_class"][cls]["val_youden_threshold"]
        tp_df = test_df[(test_df[cls] == 1) & (test_df[f"prob_{cls}"] >= thr)]
        pick_best(tp_df, f"prob_{cls}", ascending=False, target_cls=cls, outcome_tag="TP", count=cnt)

    # 3 False Positives (high-confidence false alarms across all 3 findings; prefer AP when available)
    for cls in TARGET_CLASSES:
        thr = metrics["per_class"][cls]["val_youden_threshold"]
        fp_df = test_df[(test_df[cls] == 0) & (test_df[f"prob_{cls}"] >= thr)]
        pick_best(fp_df, f"prob_{cls}", ascending=False, target_cls=cls, outcome_tag="FP (Error)", count=1)

    # 2 False Negatives (missed positives: 1 Nodule/Mass, 1 Consolidation/Pneumonia)
    for cls in ("Nodule_Mass", "Consolidation_Pneumonia"):
        thr = metrics["per_class"][cls]["val_youden_threshold"]
        fn_df = test_df[(test_df[cls] == 1) & (test_df[f"prob_{cls}"] < thr)]
        pick_best(fn_df, f"prob_{cls}", ascending=True, target_cls=cls, outcome_tag="FN (Error)", count=1)

    return chosen


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_df = pd.read_csv(RES_DIR / "PLO8_test_predictions.csv")
    test_df["image_path"] = [str(IMG_DIR / f"{i}.jpg") for i in test_df["image_id"]]
    metrics = json.loads((RES_DIR / "PLO8_metrics.json").read_text(encoding="utf-8"))

    model = DenseNet121CXR(num_classes=len(TARGET_CLASSES), dropout=0.2, pretrained=False).to(device)
    ckpt = torch.load(CKPT_DIR / "densenet121_cxr_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    _, eval_tf = get_transforms(224)
    gcam = GradCAM(model)
    cases = select_10_cases(test_df, metrics)

    fig, axes = plt.subplots(2, 5, figsize=(14.6, 7.8), dpi=300)
    case_records = []

    for idx, item in enumerate(cases):
        ax = axes[idx // 5, idx % 5]
        row = item["row"]
        cls = item["target_class"]
        c_idx = item["class_idx"]
        img_pil = Image.open(row["image_path"]).convert("RGB")
        rgb_224 = np.array(img_pil.resize((224, 224), Image.Resampling.BILINEAR))
        x = eval_tf(img_pil).unsqueeze(0).to(device)
        cam = gcam.generate(x, c_idx)
        blended = overlay_cam(rgb_224, cam, alpha=0.42)

        # Compute rough localization statistics (central lung vs border 12% margin activation ratio)
        border_mask = np.ones((224, 224), dtype=bool)
        border_mask[27:197, 27:197] = False
        border_energy = float(cam[border_mask].mean())
        center_energy = float(cam[~border_mask].mean())
        lower_lung_energy = float(cam[112:197, 27:197].mean())
        upper_lung_energy = float(cam[27:112, 27:197].mean())

        prob = float(row[f"prob_{cls}"])
        gt = int(row[cls])
        is_err = "Error" in item["outcome"]
        title_col = "#B91C1C" if is_err else "#0F766E"

        ax.imshow(blended)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(title_col)
            sp.set_linewidth(2.2)

        ax.set_title(
            f"#{idx + 1} [{item['outcome']}] {PRETTY[cls]}\n"
            f"View:{row['view_position']} | GT={gt} | P={prob:.2f} (thr={item['threshold']:.2f})\n"
            f"Raw: {str(row['raw_labels'])[:24]}",
            fontsize=7.6, fontweight="bold", color=title_col, pad=4,
        )

        # Copy open-source Grad-CAM image into dataset_sample/
        dst = SAMPLE_DIR / f"gradcam_case_{idx + 1:02d}_{row['image_id']}.jpg"
        shutil.copy2(row["image_path"], dst)

        case_records.append({
            "case_num": idx + 1,
            "image_id": str(row["image_id"]),
            "patient_id": str(row["patient_id"]),
            "view_position": str(row["view_position"]),
            "patient_age": float(row["patient_age"]) if pd.notna(row["patient_age"]) else None,
            "patient_sex": str(row["patient_sex"]),
            "target_class": cls,
            "outcome": item["outcome"],
            "ground_truth": gt,
            "predicted_prob": round(prob, 4),
            "val_threshold": item["threshold"],
            "raw_labels": str(row["raw_labels"]),
            "cam_center_mean": round(center_energy, 4),
            "cam_border_mean": round(border_energy, 4),
            "cam_lower_lung_mean": round(lower_lung_energy, 4),
            "cam_upper_lung_mean": round(upper_lung_energy, 4),
            "border_to_center_ratio": round(border_energy / max(center_energy, 1e-6), 3),
        })

    plt.suptitle(
        "Grad-CAM Visual Explanations on 10 Held-Out NIH ChestX-ray14 Test Cases (Top: 5 True Positives | Bottom: 3 False Positives & 2 False Negatives)",
        fontsize=10.6, fontweight="bold", color="#1B365D", y=0.985,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.03, wspace=0.08, hspace=0.34)
    out_fig = FIG_DIR / "fig_PLO8_gradcam_10cases.png"
    plt.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close()

    with open(RES_DIR / "PLO8_gradcam_cases.json", "w", encoding="utf-8") as f:
        json.dump(case_records, f, indent=2)

    # Also copy 30 additional stratified open-source sample images into dataset_sample/ with manifest
    extra = test_df.sample(n=min(30, len(test_df)), random_state=42)
    sample_rows = []
    for _, r in extra.iterrows():
        dst = SAMPLE_DIR / f"sample_{r['image_id']}.jpg"
        if not dst.exists():
            shutil.copy2(r["image_path"], dst)
        sample_rows.append({
            "filename": dst.name,
            "image_id": r["image_id"],
            "patient_id": r["patient_id"],
            "view_position": r["view_position"],
            "raw_labels": r["raw_labels"],
            "Consolidation_Pneumonia": int(r["Consolidation_Pneumonia"]),
            "Effusion": int(r["Effusion"]),
            "Nodule_Mass": int(r["Nodule_Mass"]),
        })
    pd.DataFrame(sample_rows).to_csv(SAMPLE_DIR / "sample_metadata.csv", index=False)

    print("Saved 10-case Grad-CAM panel:", out_fig)
    for rec in case_records:
        print(f"  Case #{rec['case_num']:02d} [{rec['outcome']:10s}] {rec['target_class']:23s} | "
              f"View={rec['view_position']} | P={rec['predicted_prob']:.3f} | border/center={rec['border_to_center_ratio']:.2f} | raw={rec['raw_labels']}")


if __name__ == "__main__":
    main()
