"""
PLO8: Patient-Level Leakage-Free Dataset Preparation
Loads NIH ChestX-ray14 Parquet shards from the Hugging Face mirror (NIH Clinical Center; Wang et al., CVPR 2017)
and constructs a reproducible, strictly patient-disjoint Train / Validation / Test split
(70% / 15% / 15%) for three clinically relevant thoracic findings:
  0. Consolidation_Pneumonia (Consolidation | Pneumonia)
  1. Effusion (Pleural Effusion)
  2. Nodule_Mass (Nodule | Mass)
"""

import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

SEED = 42
TARGET_CLASSES = ["Consolidation_Pneumonia", "Effusion", "Nodule_Mass"]

BASE_DIR = Path(__file__).resolve().parent  # repository root (this folder)
RAW_DIR = BASE_DIR / "data_cache" / "raw"
PROC_DIR = BASE_DIR / "data_cache" / "nih_processed"
IMG_DIR = PROC_DIR / "images"
RES_DIR = BASE_DIR / "results"
IMG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)


def parse_target_vector(label_names):
    """Map NIH ChestX-ray14 multi-label list/string to 3 binary clinical targets."""
    if isinstance(label_names, str):
        tokens = {t.strip() for t in label_names.replace("|", ",").split(",") if t.strip()}
    elif isinstance(label_names, (list, tuple, np.ndarray)):
        tokens = {str(t).strip() for t in label_names}
    else:
        tokens = set()

    y_consol_pneum = int(("Consolidation" in tokens) or ("Pneumonia" in tokens))
    y_effusion = int("Effusion" in tokens)
    y_nodule_mass = int(("Nodule" in tokens) or ("Mass" in tokens))
    return y_consol_pneum, y_effusion, y_nodule_mass, "|".join(sorted(tokens)) if tokens else "No Finding"


def patient_level_split(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """
    Leakage-free 70/15/15 Train/Val/Test split strictly grouped by patient_id
    using StratifiedGroupKFold (20 folds -> 14 train, 3 val, 3 test).
    """
    # Composite stratification key capturing rare positive patterns
    strat_key = (
        df["Consolidation_Pneumonia"].astype(int) * 4
        + df["Effusion"].astype(int) * 2
        + df["Nodule_Mass"].astype(int)
    )
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    fold_ids = np.zeros(len(df), dtype=int)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, strat_key, groups=df["patient_id"])):
        fold_ids[val_idx] = fold_idx

    split = np.where(fold_ids < 14, "train", np.where(fold_ids < 17, "val", "test"))
    df = df.copy()
    df["split"] = split

    # Hard verification gate: ZERO patient overlap permitted across any pair of splits
    train_p = set(df.loc[df["split"] == "train", "patient_id"])
    val_p = set(df.loc[df["split"] == "val", "patient_id"])
    test_p = set(df.loc[df["split"] == "test", "patient_id"])

    assert len(train_p & val_p) == 0, f"Leakage train-val: {len(train_p & val_p)}"
    assert len(train_p & test_p) == 0, f"Leakage train-test: {len(train_p & test_p)}"
    assert len(val_p & test_p) == 0, f"Leakage val-test: {len(val_p & test_p)}"
    return df


def main():
    shards = sorted(RAW_DIR.glob("nih_train_*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No NIH parquet shards found in {RAW_DIR}. Run download_shards.py first.")

    records = []
    print(f"Processing {len(shards)} NIH ChestX-ray14 Parquet shards...")
    for shard_path in shards:
        df_raw = pd.read_parquet(shard_path)
        print(f"  Loaded {shard_path.name}: {len(df_raw)} rows, cols={list(df_raw.columns)}")
        for _, row in tqdm(df_raw.iterrows(), total=len(df_raw), desc=shard_path.name):
            img_id = str(row["image_id"]).replace(".png", "").replace(".jpg", "")
            img_path = IMG_DIR / f"{img_id}.jpg"
            if not img_path.exists():
                img_obj = row["image"]
                if isinstance(img_obj, dict) and "bytes" in img_obj:
                    im = Image.open(io.BytesIO(img_obj["bytes"])).convert("RGB")
                elif isinstance(img_obj, bytes):
                    im = Image.open(io.BytesIO(img_obj)).convert("RGB")
                else:
                    im = img_obj.convert("RGB")
                im = im.resize((320, 320), Image.Resampling.BILINEAR)
                im.save(img_path, format="JPEG", quality=92)

            y0, y1, y2, raw_str = parse_target_vector(row["label_names"])
            records.append({
                "image_id": img_id,
                "image_path": str(img_path),
                "patient_id": str(row["patient_id"]),
                "view_position": str(row.get("view_position", "UNK")).strip().upper(),
                "patient_age": float(row.get("patient_age", np.nan)) if pd.notna(row.get("patient_age", np.nan)) else np.nan,
                "patient_sex": str(row.get("patient_sex", "U")).strip().upper(),
                "raw_labels": raw_str,
                "Consolidation_Pneumonia": y0,
                "Effusion": y1,
                "Nodule_Mass": y2,
            })

    df = pd.DataFrame(records).drop_duplicates(subset=["image_id"]).reset_index(drop=True)
    df = patient_level_split(df, seed=SEED)

    manifest_path = PROC_DIR / "nih_manifest_splits.csv"
    df.to_csv(manifest_path, index=False)

    # Export clean relative manifest for reproducibility ZIP
    df_rel = df.drop(columns=["image_path"])
    df_rel.to_csv(RES_DIR / "PLO8_dataset_manifest.csv", index=False)

    # Summary audit JSON
    audit = {
        "dataset": "NIH ChestX-ray14 (Wang et al., CVPR 2017; timm/nih-chest-xray-14 Parquet shards 0000-0002)",
        "license": "No restrictions on use; link NIH download site, cite Wang et al. CVPR 2017, acknowledge NIH Clinical Center",
        "seed": SEED,
        "total_images": int(len(df)),
        "total_unique_patients": int(df["patient_id"].nunique()),
        "patient_overlap_train_val": 0,
        "patient_overlap_train_test": 0,
        "patient_overlap_val_test": 0,
        "view_position_counts": df["view_position"].value_counts().to_dict(),
        "sex_counts": df["patient_sex"].value_counts().to_dict(),
        "splits": {},
    }
    for sp in ("train", "val", "test"):
        sub = df[df["split"] == sp]
        audit["splits"][sp] = {
            "images": int(len(sub)),
            "unique_patients": int(sub["patient_id"].nunique()),
            "ap_fraction": round(float((sub["view_position"] == "AP").mean()), 4),
            "class_positives": {c: int(sub[c].sum()) for c in TARGET_CLASSES},
            "class_prevalence": {c: round(float(sub[c].mean()), 4) for c in TARGET_CLASSES},
        }

    with open(RES_DIR / "PLO8_split_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print("\n=== PLO8 DATASET SPLIT AUDIT (ZERO PATIENT LEAKAGE VERIFIED) ===")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
