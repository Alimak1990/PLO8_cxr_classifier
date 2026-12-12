"""
PLO8 (Optional Bonus): Cross-Dataset External Validation on Indiana University Open-I CXR
Evaluates the frozen NIH-trained DenseNet-121 model (with frozen NIH validation thresholds)
on frontal radiographs from the open-access Indiana University Open-I dataset (Demner-Fushman et al., JAMIA 2016)
to quantify cross-institutional domain shift.
"""

import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader

from model import CXRDataset, DenseNet121CXR, TARGET_CLASSES, get_transforms
from evaluate import bootstrap_metric_ci, delong_auroc_ci, eval_at_threshold
from sklearn.metrics import average_precision_score, roc_auc_score

BASE_DIR = Path(__file__).resolve().parent  # repository root (this folder)
RAW_DIR = BASE_DIR / "data_cache" / "raw"
EXT_DIR = BASE_DIR / "data_cache" / "openi_processed"
EXT_IMG_DIR = EXT_DIR / "images"
CKPT_DIR = BASE_DIR / "checkpoints"
RES_DIR = BASE_DIR / "results"
EXT_IMG_DIR.mkdir(parents=True, exist_ok=True)


def map_openi_labels(problems_str: str, mesh_str: str):
    """Conservative clinical mapping from Open-I curated MeSH/Problems fields (excluding negated/normal tags)."""
    text = f"{problems_str or ''} ; {mesh_str or ''}".lower()
    if "normal" in text and len(text.replace("normal", "").replace(";", "").strip()) < 4:
        return 0, 0, 0
    y_cp = int(any(k in text for k in ["pneumonia", "consolidation", "airspace disease", "infiltrate"]))
    y_eff = int("pleural effusion" in text or "effusion" in text)
    y_nm = int(any(k in text for k in ["nodule", "mass", "granuloma"]))
    return y_cp, y_eff, y_nm


def main():
    pq_path = RAW_DIR / "openi_train_0000.parquet"
    if not pq_path.exists():
        print("Open-I parquet shard not found; skipping external validation.")
        return

    df_raw = pd.read_parquet(pq_path)
    print(f"Loaded Open-I external shard: {len(df_raw)} rows, cols={list(df_raw.columns)}")

    records = []
    for idx, row in df_raw.iterrows():
        img_obj = row.get("img_frontal") if "img_frontal" in df_raw.columns and row.get("img_frontal") is not None else row.get("image")
        if img_obj is None:
            continue
        uid = str(row.get("uid", idx))
        img_path = EXT_IMG_DIR / f"openi_{uid}_{idx}.jpg"
        if not img_path.exists():
            try:
                if isinstance(img_obj, dict) and "bytes" in img_obj and img_obj["bytes"] is not None:
                    im = Image.open(io.BytesIO(img_obj["bytes"])).convert("RGB")
                elif isinstance(img_obj, bytes):
                    im = Image.open(io.BytesIO(img_obj)).convert("RGB")
                elif hasattr(img_obj, "convert"):
                    im = img_obj.convert("RGB")
                else:
                    continue
                im.resize((320, 320), Image.Resampling.BILINEAR).save(img_path, format="JPEG", quality=92)
            except Exception:
                continue

        y0, y1, y2 = map_openi_labels(str(row.get("Problems", "")), str(row.get("MeSH", "")))
        records.append({
            "image_id": f"openi_{uid}_{idx}",
            "patient_id": f"openi_p_{uid}",
            "image_path": str(img_path),
            "Problems": str(row.get("Problems", "")),
            "Consolidation_Pneumonia": y0,
            "Effusion": y1,
            "Nodule_Mass": y2,
        })

    ext_df = pd.DataFrame(records).drop_duplicates(subset=["patient_id"]).reset_index(drop=True)
    print(f"Prepared {len(ext_df)} unique Open-I frontal patient exams. Positives:",
          {c: int(ext_df[c].sum()) for c in TARGET_CLASSES})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DenseNet121CXR(num_classes=len(TARGET_CLASSES), dropout=0.2, pretrained=False).to(device)
    ckpt = torch.load(CKPT_DIR / "densenet121_cxr_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    _, eval_tf = get_transforms(224)
    loader = DataLoader(CXRDataset(ext_df, eval_tf), batch_size=32, shuffle=False, num_workers=0)

    all_probs = []
    with torch.no_grad():
        for x, _, _ in loader:
            x = x.to(device)
            logits = model(x)
            all_probs.append(torch.sigmoid(logits).cpu().numpy())
    probs = np.concatenate(all_probs, axis=0)

    nih_metrics = json.loads((RES_DIR / "PLO8_metrics.json").read_text(encoding="utf-8"))
    ext_results = {
        "dataset": "Indiana University Open-I Chest X-ray Collection (Demner-Fushman et al., JAMIA 2016; ykumards/open-i shard 0000)",
        "license": "NLM Open-Access Research Collection (CC BY-NC-ND 4.0 / Public Research Use)",
        "n_unique_patients": int(len(ext_df)),
        "per_class": {},
    }

    aucs = []
    for i, c in enumerate(TARGET_CLASSES):
        yt = ext_df[c].values
        pt = probs[:, i]
        thr = nih_metrics["per_class"][c]["val_youden_threshold"]
        if yt.sum() >= 5 and (len(yt) - yt.sum()) >= 5:
            auc, lo, hi = bootstrap_metric_ci(yt, pt, roc_auc_score, n_boot=1000, seed=42)
            ap, ap_lo, ap_hi = bootstrap_metric_ci(yt, pt, average_precision_score, n_boot=1000, seed=42)
            op = eval_at_threshold(yt, pt, thr)
            aucs.append(auc)
            ext_results["per_class"][c] = {
                "positives": int(yt.sum()),
                "prevalence": round(float(yt.mean()), 4),
                "external_auroc": round(auc, 4),
                "external_auroc_ci95": [round(lo, 4), round(hi, 4)],
                "external_prauc": round(ap, 4),
                "nih_frozen_threshold": thr,
                "external_sensitivity": op["sensitivity"],
                "external_specificity": op["specificity"],
                "delta_auroc_vs_nih": round(auc - nih_metrics["per_class"][c]["test_auroc"], 4),
            }
        else:
            ext_results["per_class"][c] = {"positives": int(yt.sum()), "note": "Insufficient positives for stable AUROC"}

    ext_results["macro_external_auroc"] = round(float(np.mean(aucs)), 4) if aucs else None
    with open(RES_DIR / "PLO8_external_openi_metrics.json", "w", encoding="utf-8") as f:
        json.dump(ext_results, f, indent=2)

    print("=== PLO8 EXTERNAL VALIDATION (INDIANA OPEN-I) ===")
    print(json.dumps(ext_results, indent=2))


if __name__ == "__main__":
    main()
