#!/usr/bin/env python3
"""
Compute classification metrics for EuCanImage submissions.

**Inputs**
- predictions.csv: columns `image`, `predicted_probability`, `predicted_label`
- gt.csv: columns `image`, `label`

**Binary metrics** – Sensitivity, Specificity, Precision, NPV, Accuracy,
F1, Balanced Accuracy, Cohen’s κ, Weighted κ (quadratic), MCC, ROC-AUC, PR-AUC.

**Multiclass (3 classes: 0=Normal, 1=Benign, 2=Malignant)** –
Macro-averaged Sensitivity/Specificity/Precision/NPV and **per-class** (OvR)
Sensitivity/Specificity/Precision/NPV. Also compute **per-class ROC-AUC and
PR-AUC** using OvR *hard* scores (`predicted_label == class`) plus **macro AUCs**.

**Outputs** – JSON list via JSON_templates.write_assessment_dataset.
"""
from __future__ import annotations

import io
import json
import sys
from argparse import ArgumentParser
from pathlib import Path
from typing import Dict, Tuple, List
import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    matthews_corrcoef,
    roc_curve,
    precision_recall_curve,
    auc,
)

import JSON_templates  # provided by the evaluation environment

# -----------------------------------------------------------------------------
# CLI argument parsing
# -----------------------------------------------------------------------------
parser = ArgumentParser(
    description="Compute classification metrics for EuCanImage challenges.")
parser.add_argument("-i", "--input", required=True,
                    help="Predictions CSV file.")
parser.add_argument("-g", "--goldstandard_file", required=True,
                    help="Ground-truth CSV file.")
parser.add_argument("-c", "--challenges_ids", nargs='+', required=True,
                    help="Challenge id(s), space-separated.")
parser.add_argument("-p", "--participant_id", required=True,
                    help="Tool / model id (participant).")
parser.add_argument("-com", "--community_id", required=True,
                    help="Benchmarking community id (e.g. 'EuCanImage').")
parser.add_argument("-e", "--event_id", required=True,
                    help="Benchmarking event id.")
parser.add_argument("-o", "--outdir", required=True,
                    help="Path to metrics JSON (other artefacts share the same basename).")

args = parser.parse_args()

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def safe_div(num: float, denom: float) -> float:
    """Return *num/denom* or *np.nan* if the denominator is zero."""
    return float(num) / float(denom) if denom else np.nan


# -----------------------------------------------------------------------------
# Main routine
# -----------------------------------------------------------------------------

def main(cfg):
    pred_path = Path(cfg.input)
    gt_path = Path(os.path.join(cfg.goldstandard_file, "gt.csv"))

    if not pred_path.is_file():
        sys.exit(f"ERROR: Predictions file '{pred_path}' does not exist.")
    if not gt_path.is_file():
        sys.exit(f"ERROR: Ground-truth file '{gt_path}' does not exist.")

    # 1. Load and align CSVs ------------------------------------------------
    pred_df = pd.read_csv(pred_path)
    gt_df   = pd.read_csv(gt_path)

    required_pred_cols = {"image", "predicted_probability", "predicted_label"}
    required_gt_cols   = {"image", "label"}

    if not required_pred_cols.issubset(pred_df.columns):
        sys.exit(f"ERROR: Predictions CSV missing columns: {required_pred_cols - set(pred_df.columns)}")
    if not required_gt_cols.issubset(gt_df.columns):
        sys.exit(f"ERROR: Ground-truth CSV missing columns: {required_gt_cols - set(gt_df.columns)}")

    pred_df["image"] = pred_df["image"].astype(str).str.strip()
    gt_df["image"]   = gt_df["image"].astype(str).str.strip()

    df = gt_df.merge(pred_df, on="image", how="inner", validate="one_to_one")
    if len(df) != len(gt_df) or len(df) != len(pred_df):
        missing_pred = set(gt_df["image"]) - set(pred_df["image"])
        extra_pred   = set(pred_df["image"]) - set(gt_df["image"])
        if missing_pred:
            print(f"ERROR: {len(missing_pred)} image id(s) present in GT but missing in predictions.")
        if extra_pred:
            print(f"ERROR: {len(extra_pred)} extra image id(s) present in predictions but not in GT.")
        sys.exit(1)

    y_true  = df["label"].astype(int).to_numpy()
    y_pred  = df["predicted_label"].astype(int).to_numpy()
    y_score = df["predicted_probability"].astype(float).to_numpy()  # used for binary curves

    # Fixed 3-class mapping as requested
    classes = np.array([0, 1, 2])
    class_names = {0: "Normal", 1: "Benign", 2: "Malignant"}

    # 2. Per-class confusion-derived metrics (always computed OvR) ----------
    cm = confusion_matrix(y_true, y_pred, labels=classes).astype(float)
    TP = np.diag(cm)
    FP = cm.sum(axis=0) - TP
    FN = cm.sum(axis=1) - TP
    TN = cm.sum() - (TP + FP + FN)

    sens_c = np.divide(TP, TP + FN, out=np.full_like(TP, np.nan), where=(TP + FN) != 0)  # recall
    spec_c = np.divide(TN, TN + FP, out=np.full_like(TN, np.nan), where=(TN + FP) != 0)
    prec_c = np.divide(TP, TP + FP, out=np.full_like(TP, np.nan), where=(TP + FP) != 0)
    npv_c  = np.divide(TN, TN + FN, out=np.full_like(TN, np.nan), where=(TN + FN) != 0)

    # Macro averages across classes (ignore NaNs if a class is absent)
    sensitivity_macro = float(np.nanmean(sens_c))
    specificity_macro = float(np.nanmean(spec_c))
    precision_macro   = float(np.nanmean(prec_c))
    npv_macro         = float(np.nanmean(npv_c))

    # Store per-class (one-vs-rest) metrics
    per_class_metrics: Dict[str, float] = {}
    for idx, c in enumerate(classes):
        cname = class_names[c].lower()
        per_class_metrics[f"sensitivity_{cname}"] = float(sens_c[idx])
        per_class_metrics[f"specificity_{cname}"] = float(spec_c[idx])
        per_class_metrics[f"precision_{cname}"]   = float(prec_c[idx])
        per_class_metrics[f"npv_{cname}"]         = float(npv_c[idx])

    # 3. Other sklearn metrics ---------------------------------------------
    # Use macro F1 to treat classes equally if more than 2 classes are present
    unique_classes = np.unique(y_true)
    f1_avg = "binary" if len(unique_classes) == 2 and set(unique_classes).issubset({0,1}) else "macro"

    accuracy       = accuracy_score(y_true, y_pred)
    f1             = f1_score(y_true, y_pred, average=f1_avg)
    bal_accuracy   = balanced_accuracy_score(y_true, y_pred)
    kappa          = float(cohen_kappa_score(y_true, y_pred))
    weighted_kappa = float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))
    mcc            = matthews_corrcoef(y_true, y_pred)

    # 4. AUCs: per-class (OvR, hard scores) + macro; and binary curves if applicable
    roc_aucs: Dict[str, float] = {}
    pr_aucs: Dict[str, float] = {}
    for c in classes:
        cname = class_names[c].lower()
        y_true_c  = (y_true == c).astype(int)
        y_score_c = (y_pred == c).astype(int)  # hard OvR score
        if len(np.unique(y_true_c)) == 2:
            fpr_c, tpr_c, _ = roc_curve(y_true_c, y_score_c)
            roc_aucs[cname] = float(auc(fpr_c, tpr_c))
            prec_curve_c, rec_curve_c, _ = precision_recall_curve(y_true_c, y_score_c)
            pr_aucs[cname]  = float(auc(rec_curve_c, prec_curve_c))
        else:
            roc_aucs[cname] = np.nan
            pr_aucs[cname]  = np.nan

    roc_auc_macro = float(np.nanmean(list(roc_aucs.values())))
    pr_auc_macro  = float(np.nanmean(list(pr_aucs.values())))

    # Also compute binary AUCs with provided probabilities when the task is binary
    roc_auc = pr_auc = None
    if len(unique_classes) == 2 and set(unique_classes).issubset({0,1}):
        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = float(auc(fpr, tpr))
        precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_score)
        pr_auc = float(auc(recall_curve, precision_curve))

    # 5. Collect metrics ----------------------------------------------------
    metrics: Dict[str, Tuple[float | list, float]] = {
        # Macro (overall) confusion-derived metrics
        "sensitivity":          (sensitivity_macro, 0.0),
        "specificity":          (specificity_macro, 0.0),
        "precision":            (precision_macro,   0.0),
        "npv":                  (npv_macro,         0.0),

        "accuracy":             (accuracy,          0.0),
        "f1_score":             (f1,                0.0),
        "balanced_accuracy":    (bal_accuracy,      0.0),
        "cohen_kappa":          (kappa,             0.0),
        "weighted_cohen_kappa": (weighted_kappa,    0.0),
        "matthews_corrcoef":    (mcc,               0.0),

        # AUC macro (from OvR hard scores)
        "roc_auc_macro":        (roc_auc_macro,     0.0),
        "pr_auc_macro":         (pr_auc_macro,      0.0),
    }

    # Preserve original binary AUC keys when available; otherwise use macro
    if roc_auc is not None:
        metrics["roc_auc"] = (roc_auc, 0.0)
    else:
        metrics["roc_auc"] = (roc_auc_macro, 0.0)

    if pr_auc is not None:
        metrics["pr_auc"] = (pr_auc, 0.0)
    else:
        metrics["pr_auc"] = (pr_auc_macro, 0.0)

    # Append per-class confusion-derived metrics
    for k, v in per_class_metrics.items():
        metrics[k] = (v, 0.0)

    # Append per-class AUCs
    for cname, v in roc_aucs.items():
        metrics[f"roc_auc_{cname}"] = (v, 0.0)
    for cname, v in pr_aucs.items():
        metrics[f"pr_auc_{cname}"] = (v, 0.0)

    # 6. Write assessment JSON ---------------------------------------------
    challenge = cfg.challenges_ids[0] if isinstance(cfg.challenges_ids, list) else cfg.challenges_ids
    base_id   = f"{cfg.community_id}:{cfg.event_id}_{challenge}_{cfg.participant_id}:"

    assessments: List[dict] = []
    for name, (val, std) in metrics.items():
        assessments.append(
            JSON_templates.write_assessment_dataset(
                base_id + name,
                cfg.community_id,
                challenge,
                cfg.participant_id,
                name,
                val,
                std,
            )
        )

    out_json_path = Path(cfg.outdir)
    # If a simple filename was given, place it in the current directory
    if not out_json_path.is_absolute():
        out_json_path = Path.cwd() / out_json_path
    if out_json_path.parent != Path('.'):
        out_json_path.parent.mkdir(parents=True, exist_ok=True)

    with io.open(out_json_path, mode="w", encoding="utf-8") as fp:
        json.dump(assessments, fp, indent=4, sort_keys=True, separators=(",", ": "))

    print(f"INFO: Wrote metrics JSON → {out_json_path}")

    # 7. All done -----------------------------------------------------------
    sys.exit(0)


if __name__ == "__main__":
    main(args)
