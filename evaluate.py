"""
PLO8: Rigorous Statistical Evaluation & Subgroup Audit
1. Computes Test AUROC + 95% CIs (both 2,000-resample stratified bootstrap AND analytical DeLong).
2. Computes Test PR-AUC + 95% bootstrap CIs.
3. Selects operating threshold per finding strictly on the VALIDATION set (Youden's J),
   then applies those frozen thresholds to the untouched TEST set to compute
   Sensitivity, Specificity, PPV, NPV, F1 (with 95% Wilson CIs) and Confusion Matrices.
4. Performs stratified subgroup audit: PA vs. Portable AP, Sex (F vs. M), Age (<60 vs. >=60).
5. Saves publication-ready figures:
   - figures/fig_PLO8_roc_and_cm.png
   - figures/fig_PLO8_subgroup_audit.png
   - results/PLO8_metrics.json
"""

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt

TARGET_CLASSES = ["Consolidation_Pneumonia", "Effusion", "Nodule_Mass"]
PRETTY = {
    "Consolidation_Pneumonia": "Consolidation / Pneumonia",
    "Effusion": "Pleural Effusion",
    "Nodule_Mass": "Nodule / Mass",
}

BASE_DIR = Path(__file__).resolve().parent  # repository root (this folder)
RES_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "figures"
RES_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.3, "figure.dpi": 300})
NAVY, TEAL, AMBER, CRIMSON = "#1B365D", "#0F766E", "#D97706", "#B91C1C"


def wilson_ci(k: int, n: int, alpha: float = 0.05):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    z = stats.norm.ppf(1 - alpha / 2)
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    hw = (z / denom) * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)
    return p, max(0.0, center - hw), min(1.0, center + hw)


def delong_auroc_ci(y_true: np.ndarray, y_score: np.ndarray, alpha: float = 0.05):
    """Exact fast DeLong variance & 95% CI (Sun & Xu 2014 / DeLong et al. 1988)."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    m, n = len(pos), len(neg)
    if m < 2 or n < 2:
        return float("nan"), float("nan"), float("nan")
    # Structural components V10 and V01 via rank broadcasting
    diff = pos[:, None] - neg[None, :]
    psi = (diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)
    auc = float(psi.mean())
    v10 = psi.mean(axis=1)
    v01 = psi.mean(axis=0)
    s10 = float(np.var(v10, ddof=1))
    s01 = float(np.var(v01, ddof=1))
    var = s10 / m + s01 / n
    se = math.sqrt(max(var, 1e-12))
    z = stats.norm.ppf(1 - alpha / 2)
    return auc, max(0.0, auc - z * se), min(1.0, auc + z * se)


def bootstrap_metric_ci(y_true, y_score, fn, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        vals.append(fn(y_true[idx], y_score[idx]))
    vals = np.asarray(vals)
    return float(fn(y_true, y_score)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def select_val_threshold_youden(y_true, y_prob):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    return float(thresholds[best_idx]), float(tpr[best_idx]), float(1.0 - fpr[best_idx]), float(j_scores[best_idx])


def eval_at_threshold(y_true, y_prob, thr):
    y_pred = (y_prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    se, se_lo, se_hi = wilson_ci(int(tp), int(tp + fn))
    sp, sp_lo, sp_hi = wilson_ci(int(tn), int(tn + fp))
    ppv, ppv_lo, ppv_hi = wilson_ci(int(tp), int(tp + fp))
    npv, npv_lo, npv_hi = wilson_ci(int(tn), int(tn + fn))
    f1 = (2 * tp) / max(2 * tp + fp + fn, 1)
    return {
        "threshold": round(float(thr), 4),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "sensitivity": round(se, 4), "sensitivity_ci95": [round(se_lo, 4), round(se_hi, 4)],
        "specificity": round(sp, 4), "specificity_ci95": [round(sp_lo, 4), round(sp_hi, 4)],
        "ppv": round(ppv, 4), "ppv_ci95": [round(ppv_lo, 4), round(ppv_hi, 4)],
        "npv": round(npv, 4), "npv_ci95": [round(npv_lo, 4), round(npv_hi, 4)],
        "f1": round(float(f1), 4),
    }


def pa_ap_difference_ci(test_df, n_boot=2000, seed=42):
    """
    Is the PA vs AP gap real or chance? Resample PA and AP images separately
    (with replacement), recompute AUROC(PA) - AUROC(AP) each time, and take the
    middle 95%. If the interval contains 0, the gap may be due to chance.
    """
    rng = np.random.default_rng(seed)
    pa = test_df[test_df["view_position"] == "PA"].reset_index(drop=True)
    ap = test_df[test_df["view_position"] == "AP"].reset_index(drop=True)

    def aucs(df):
        return [roc_auc_score(df[c], df[f"prob_{c}"]) for c in TARGET_CLASSES]

    point = np.array(aucs(pa)) - np.array(aucs(ap))
    diffs = []
    for _ in range(n_boot):
        a = pa.iloc[rng.integers(0, len(pa), len(pa))]
        b = ap.iloc[rng.integers(0, len(ap), len(ap))]
        if any(a[c].nunique() < 2 or b[c].nunique() < 2 for c in TARGET_CLASSES):
            continue  # a resample without both classes has no AUROC
        diffs.append(np.array(aucs(a)) - np.array(aucs(b)))
    diffs = np.array(diffs)
    out = {}
    for i, c in enumerate(TARGET_CLASSES):
        lo, hi = np.percentile(diffs[:, i], [2.5, 97.5])
        out[c] = {"pa_minus_ap": round(float(point[i]), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
                  "ci_excludes_zero": bool(lo > 0 or hi < 0)}
    lo, hi = np.percentile(diffs.mean(axis=1), [2.5, 97.5])
    out["macro"] = {"pa_minus_ap": round(float(point.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
                    "ci_excludes_zero": bool(lo > 0 or hi < 0)}
    return out


def main():
    val_df = pd.read_csv(RES_DIR / "PLO8_val_predictions.csv")
    test_df = pd.read_csv(RES_DIR / "PLO8_test_predictions.csv")

    results = {
        "n_val": int(len(val_df)),
        "n_val_patients": int(val_df["patient_id"].nunique()),
        "n_test": int(len(test_df)),
        "n_test_patients": int(test_df["patient_id"].nunique()),
        "per_class": {},
        "subgroups": {},
    }

    # 1. Per-class ROC, PR-AUC, Val-chosen thresholds, Test operating metrics
    for c in TARGET_CLASSES:
        yv, pv = val_df[c].values, val_df[f"prob_{c}"].values
        yt, pt = test_df[c].values, test_df[f"prob_{c}"].values

        val_auc = float(roc_auc_score(yv, pv))
        thr_youden, val_se, val_sp, val_j = select_val_threshold_youden(yv, pv)

        auc_boot, auc_lo, auc_hi = bootstrap_metric_ci(yt, pt, roc_auc_score, n_boot=2000, seed=42)
        auc_dl, dl_lo, dl_hi = delong_auroc_ci(yt, pt)
        ap_boot, ap_lo, ap_hi = bootstrap_metric_ci(yt, pt, average_precision_score, n_boot=2000, seed=42)
        op_test = eval_at_threshold(yt, pt, thr_youden)

        results["per_class"][c] = {
            "test_positives": int(yt.sum()),
            "test_prevalence": round(float(yt.mean()), 4),
            "val_auroc": round(val_auc, 4),
            "val_youden_threshold": round(thr_youden, 4),
            "val_sensitivity_at_thr": round(val_se, 4),
            "val_specificity_at_thr": round(val_sp, 4),
            "test_auroc": round(auc_boot, 4),
            "test_auroc_ci95_bootstrap": [round(auc_lo, 4), round(auc_hi, 4)],
            "test_auroc_ci95_delong": [round(dl_lo, 4), round(dl_hi, 4)],
            "test_prauc": round(ap_boot, 4),
            "test_prauc_ci95_bootstrap": [round(ap_lo, 4), round(ap_hi, 4)],
            "test_operating_point": op_test,
        }

    results["macro_test_auroc"] = round(float(np.mean([results["per_class"][c]["test_auroc"] for c in TARGET_CLASSES])), 4)
    results["macro_test_prauc"] = round(float(np.mean([results["per_class"][c]["test_prauc"] for c in TARGET_CLASSES])), 4)

    # 2. Subgroup Audit on Test Set (PA vs AP, Sex F vs M, Age <60 vs >=60)
    subgroup_defs = {
        "View: Upright PA": test_df["view_position"] == "PA",
        "View: Portable/Supine AP": test_df["view_position"] == "AP",
        "Sex: Female": test_df["patient_sex"] == "F",
        "Sex: Male": test_df["patient_sex"] == "M",
        "Age: <60 years": test_df["patient_age"] < 60,
        "Age: >=60 years": test_df["patient_age"] >= 60,
    }
    for sg_name, mask in subgroup_defs.items():
        sub = test_df[mask]
        sg_entry = {"n_images": int(len(sub)), "n_patients": int(sub["patient_id"].nunique()), "classes": {}}
        aucs_valid = []
        for c in TARGET_CLASSES:
            yt, pt = sub[c].values, sub[f"prob_{c}"].values
            thr = results["per_class"][c]["val_youden_threshold"]
            if yt.sum() >= 3 and (len(yt) - yt.sum()) >= 3:
                auc, lo, hi = delong_auroc_ci(yt, pt)
                op = eval_at_threshold(yt, pt, thr)
                aucs_valid.append(auc)
            else:
                auc, lo, hi, op = float("nan"), float("nan"), float("nan"), {}
            sg_entry["classes"][c] = {
                "positives": int(yt.sum()),
                "auroc": round(auc, 4) if not math.isnan(auc) else None,
                "auroc_ci95": [round(lo, 4), round(hi, 4)] if not math.isnan(lo) else None,
                "sensitivity": op.get("sensitivity"),
                "specificity": op.get("specificity"),
            }
        sg_entry["macro_auroc"] = round(float(np.mean(aucs_valid)), 4) if aucs_valid else None
        results["subgroups"][sg_name] = sg_entry

    # 2b. Is the PA vs AP difference statistically meaningful?
    results["pa_vs_ap_difference"] = pa_ap_difference_ci(test_df)

    with open(RES_DIR / "PLO8_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # 3. Publication Figure A: ROC Curves + 3 Confusion Matrices
    fig = plt.figure(figsize=(12.4, 5.4))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.7, 1.0, 1.0, 1.0], wspace=0.34)

    ax_roc = fig.add_subplot(gs[0])
    colors = [NAVY, TEAL, AMBER]
    for c, col in zip(TARGET_CLASSES, colors):
        yt, pt = test_df[c].values, test_df[f"prob_{c}"].values
        fpr, tpr, _ = roc_curve(yt, pt)
        info = results["per_class"][c]
        lo, hi = info["test_auroc_ci95_bootstrap"]
        ax_roc.plot(fpr, tpr, color=col, lw=2.3,
                    label=f"{PRETTY[c]}\nAUC={info['test_auroc']:.3f} ({lo:.3f}-{hi:.3f})")
        op = info["test_operating_point"]
        ax_roc.scatter([1.0 - op["specificity"]], [op["sensitivity"]], color=col, s=55,
                       edgecolor="black", zorder=6)

    ax_roc.plot([0, 1], [0, 1], "k--", lw=1.1, alpha=0.6)
    ax_roc.set_title("(A) Held-Out Test ROC Curves\n(Markers = Val-Chosen Threshold)", fontweight="bold", color=NAVY)
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
    ax_roc.set_ylabel("True Positive Rate (Sensitivity)")
    ax_roc.set_xlim(-0.02, 1.02); ax_roc.set_ylim(-0.02, 1.02)
    ax_roc.grid(True, ls=":", alpha=0.5)
    ax_roc.legend(loc="lower right", fontsize=7.6, frameon=True)

    panel_lbls = ["(B)", "(C)", "(D)"]
    for idx, (c, p_lbl) in enumerate(zip(TARGET_CLASSES, panel_lbls)):
        ax = fig.add_subplot(gs[idx + 1])
        op = results["per_class"][c]["test_operating_point"]
        cm = np.array([[op["tn"], op["fp"]], [op["fn"], op["tp"]]])
        ax.imshow(cm, cmap="Blues", aspect="equal")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred -", "Pred +"], fontsize=8.4)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["True -", "True +"], fontsize=8.4)
        ax.set_title(f"{p_lbl} {PRETTY[c]}\nthr={op['threshold']:.3f} (Se={op['sensitivity']:.2f}, Sp={op['specificity']:.2f})",
                     fontweight="bold", color=NAVY, fontsize=8.8)
        for r in range(2):
            for col_i in range(2):
                val = cm[r, col_i]
                ax.text(col_i, r, f"{val}", ha="center", va="center",
                        color="white" if val > cm.max() * 0.5 else "#111827",
                        fontsize=11.0, fontweight="bold")

    plt.savefig(FIG_DIR / "fig_PLO8_roc_and_cm.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 4. Publication Figure B: Subgroup Audit (PA vs AP, Sex, Age)
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    sgs = list(subgroup_defs.keys())
    x = np.arange(len(sgs))
    w = 0.25
    for i, (c, col) in enumerate(zip(TARGET_CLASSES, [NAVY, TEAL, AMBER])):
        vals = [results["subgroups"][sg]["classes"][c]["auroc"] or 0.0 for sg in sgs]
        bars = ax.bar(x + (i - 1) * w, vals, width=w, color=col, edgecolor="#1E293B", lw=0.7, label=PRETTY[c])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{sg}\n(n={results['subgroups'][sg]['n_images']})" for sg in sgs], fontsize=8.2)
    ax.set_ylim(0.35, 1.05)
    ax.axhline(0.50, color="#64748B", ls="--", lw=1.0, alpha=0.7)
    ax.set_ylabel("Held-Out Test AUROC")
    ax.set_title("Subgroup Generalization & Fairness Audit on Held-Out Test Set (PA vs. AP, Sex, Age)", fontweight="bold", color=NAVY)
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.legend(loc="upper right", ncol=3, fontsize=8.0, frameon=True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_PLO8_subgroup_audit.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("=== PLO8 HELD-OUT TEST EVALUATION ===")
    print(f"Test N={results['n_test']} images ({results['n_test_patients']} unique patients) | Macro AUROC={results['macro_test_auroc']:.4f}")
    for c in TARGET_CLASSES:
        pc = results["per_class"][c]
        op = pc["test_operating_point"]
        print(f"  {c:24s}: AUROC={pc['test_auroc']:.4f} {pc['test_auroc_ci95_bootstrap']} | "
              f"PR-AUC={pc['test_prauc']:.4f} | thr(val)={op['threshold']:.3f} | "
              f"Se={op['sensitivity']:.3f} | Sp={op['specificity']:.3f} | TP={op['tp']} FP={op['fp']} FN={op['fn']} TN={op['tn']}")
    print("PA - AP AUROC difference (95% CI):", results["pa_vs_ap_difference"])
    print("Subgroup Macro AUROCs:", {k: v["macro_auroc"] for k, v in results["subgroups"].items()})


if __name__ == "__main__":
    main()
