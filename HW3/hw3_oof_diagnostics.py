#!/usr/bin/env python3
"""Bridge2AI-Voice Pediatric HW3: development-only out-of-fold diagnostics.

Reproduces the original picture-14 participant dataset, the original fixed
80/20 split (seed 42), and the 5-fold CV splits (seed 42). Compares the
previously selected rf_balanced_leaf3 model with the majority-class dummy.

IMPORTANT: the forest was chosen after comparing nine development models;
these OOF results are descriptive/selection-optimistic, NOT an unbiased
estimate of the model-selection process or an independent held-out test.
No participant IDs or individual predictions are exported.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

# Import the exact model/pipeline definitions from the earlier experiment.
from hw3_extended_development_only import DEFAULT_BASE, EXCLUDE, SEED, build_candidates


def metrics(y_true, y_pred, probabilities):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_yes": float(precision_score(y_true, y_pred, pos_label="Yes", zero_division=0)),
        "recall_yes": float(recall_score(y_true, y_pred, pos_label="Yes", zero_division=0)),
        "f1_yes": float(f1_score(y_true, y_pred, pos_label="Yes", zero_division=0)),
        "roc_auc": float(roc_auc_score((np.asarray(y_true) == "Yes").astype(int), probabilities)),
        "confusion_matrix_No_Yes": confusion_matrix(y_true, y_pred, labels=["No", "Yes"]).tolist(),
    }


def load_development(base: Path):
    features = pd.read_csv(base / "features/static_features.tsv", sep="\t")
    medical = pd.read_csv(base / "phenotype/pediatric/pediatric_medical_conditions.tsv", sep="\t")
    picture14 = features.loc[features["task_name"].eq("picture-14")].copy()
    valid = medical.loc[medical["peds_mc_a_therapy"].isin(["Yes", "No"])].copy()
    valid = (valid.sort_values(["participant_id", "peds_mc_completed_at"], na_position="last")
                  .drop_duplicates(subset="participant_id", keep="first"))
    joined = picture14.merge(valid, on="participant_id", how="inner")
    if joined["participant_id"].duplicated().any():
        raise ValueError("Duplicate participants: need group-based CV rather than ordinary stratified CV")
    columns = [c for c in features.columns if c not in EXCLUDE]
    X = joined[columns].apply(pd.to_numeric, errors="raise")
    X = X.replace([np.inf, -np.inf], np.nan)
    y = joined["peds_mc_a_therapy"]
    # The test rows are split away; no predictions or metrics are computed on them.
    X_dev, _X_test, y_dev, _y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    return joined, X_dev, y_dev


def main():
    p = argparse.ArgumentParser(description="5-fold out-of-fold diagnostics (development only)")
    p.add_argument("--base", type=Path, default=DEFAULT_BASE)
    p.add_argument("--out", type=Path, default=Path("hw3_oof_results"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    joined, X_dev, y_dev = load_development(args.base)
    print(f"Original matched participants: {len(joined)}")
    print(f"Development only: {len(X_dev)}; excluded holdout: {len(joined) - len(X_dev)}")
    print(f"Development labels: {y_dev.value_counts().to_dict()}")

    candidates = build_candidates()
    selected = ("dummy_majority", "rf_balanced_leaf3")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    # Fixed splits for both models; preserve the row order of X_dev.
    folds = list(cv.split(X_dev, y_dev))
    final_metrics = {}
    fold_rows = []

    for name in selected:
        model = candidates[name]
        predictions = np.empty(len(y_dev), dtype=object)
        yes_probabilities = np.empty(len(y_dev), dtype=float)
        n_validated = np.zeros(len(y_dev), dtype=int)

        print(f"\nModel: {name}")
        for fold, (train_idx, validation_idx) in enumerate(folds, start=1):
            pipeline = clone(model)
            pipeline.fit(X_dev.iloc[train_idx], y_dev.iloc[train_idx])
            predicted = pipeline.predict(X_dev.iloc[validation_idx])
            proba = pipeline.predict_proba(X_dev.iloc[validation_idx])
            yes_index = list(pipeline.classes_).index("Yes")
            predictions[validation_idx] = predicted
            yes_probabilities[validation_idx] = proba[:, yes_index]
            n_validated[validation_idx] += 1

            this_fold = metrics(y_dev.iloc[validation_idx], predicted, proba[:, yes_index])
            fold_rows.append({
                "model": name, "fold": fold, "validation_size": int(len(validation_idx)),
                "actual_yes": int((y_dev.iloc[validation_idx] == "Yes").sum()),
                **{k:v for k,v in this_fold.items() if not k.startswith("confusion_matrix")},
            })
            print(f"  Fold {fold}: balanced accuracy {this_fold['balanced_accuracy']:.3f}, "
                  f"Yes recall {this_fold['recall_yes']:.3f}")

        if not np.all(n_validated == 1):
            raise AssertionError("OOF validity failed: not every development row predicted exactly once")
        overall = metrics(y_dev, predictions, yes_probabilities)
        final_metrics[name] = overall
        print("  Overall OOF confusion matrix (rows=actual, columns=predicted; No then Yes):")
        print(np.asarray(overall["confusion_matrix_No_Yes"]))
        print(f"  OOF balanced accuracy: {overall['balanced_accuracy']:.4f}")
        print(f"  OOF Yes precision: {overall['precision_yes']:.4f}")
        print(f"  OOF Yes recall: {overall['recall_yes']:.4f}")
        print(f"  OOF Yes F1: {overall['f1_yes']:.4f}")
        print(f"  OOF ROC-AUC: {overall['roc_auc']:.4f}")

        if name == "rf_balanced_leaf3":
            fpr, tpr, thresholds = roc_curve((y_dev.to_numpy() == "Yes").astype(int), yes_probabilities)
            pd.DataFrame({"false_positive_rate": fpr, "true_positive_rate": tpr,
                          "probability_threshold": thresholds}).to_csv(
                args.out / "rf_balanced_leaf3_oof_roc_curve.csv", index=False)

    (args.out / "oof_summary.json").write_text(json.dumps({
        "data": {"development_participants": len(X_dev),
                 "development_labels": {str(k):int(v) for k,v in y_dev.value_counts().items()},
                 "holdout_evaluated": False},
        "five_fold_pooled_oof": final_metrics,
        "limitations": [
            "All 210 development records have one prediction from a model fitted without that record.",
            "Selected RF configuration was selected from nine candidate models on these same development data; OOF metrics are exploratory and can be selection-optimistic.",
            "The original 53-person test split was not evaluated by this script.",
            "Zero-divisions for Yes precision/F1 are reported as 0 rather than undefined.",
        ],
    }, indent=2), encoding="utf-8")
    pd.DataFrame(fold_rows).to_csv(args.out / "oof_per_fold_metrics.csv", index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cm = np.array(final_metrics["rf_balanced_leaf3"]["confusion_matrix_No_Yes"])
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.imshow(cm, cmap="Blues")
        for (r, c), value in np.ndenumerate(cm):
            ax.text(c, r, str(value), ha="center", va="center", fontsize=17)
        ax.set_xticks([0, 1], ["No", "Yes"])
        ax.set_yticks([0, 1], ["No", "Yes"])
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("Actual label")
        ax.set_title("OOF confusion matrix: class-weighted RF (leaf=3)")
        fig.tight_layout()
        fig.savefig(args.out / "oof_confusion_matrix.png", dpi=170)
        plt.close(fig)

        roc = pd.read_csv(args.out / "rf_balanced_leaf3_oof_roc_curve.csv")
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.plot(roc.false_positive_rate, roc.true_positive_rate,
                label=f"RF OOF AUC={final_metrics['rf_balanced_leaf3']['roc_auc']:.3f}")
        ax.plot([0,1], [0,1], linestyle="--", label="Chance reference")
        ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Development OOF ROC")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.out / "oof_roc_curve.png", dpi=170)
        plt.close(fig)
        print("Optional PNG figures saved.")
    except ImportError:
        print("Matplotlib not installed; JSON/CSV outputs are complete without plots.")
    print("\nSaved reports to:", args.out.resolve())
    print("Reminder: exploratory OOF results, not a second independent test.")


if __name__ == "__main__":
    main()
