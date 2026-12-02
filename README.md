# EE502 — Bridge2AI Pediatric Voice Classification

Course project (EE402/502, Machine Learning on Biomedical Signals, Clarkson University, Fall 2026).

## Research objective

This project investigates whether precomputed acoustic measurements from the Bridge2AI-Voice Pediatric dataset can classify reported speech-therapy history (`peds_mc_a_therapy`, Yes/No). The target is a historical questionnaire response, not a clinical diagnosis. The original baseline uses one picture-14 recording per child. The later workflow uses a participant-level development/holdout split, class-imbalance treatments, nested cross-validation and Random Forest (RF) and Support Vector Machine (SVM) comparisons.

## Data access and privacy

This repository contains source code and setup documentation only. No participant records, individual prediction files, raw audio, feature matrices, fitted models or experimental output files are distributed. The project used [Bridge2AI-Voice Pediatric v1.1.0](https://physionet.org/content/b2ai-voice-pediatric/1.1.0/), a credentialed-access resource. Obtain access independently and comply with its data use agreement. Do not commit the downloaded data or any generated outputs, even if participant identifiers have been removed. Some scripts print duplicate-record diagnostics or save individual predictions locally; keep terminal logs and all results private. The `.gitignore` is a defense-in-depth allowlist, not a substitute for checking staged files or web uploads.

Place the authorized local dataset in this directory layout (or provide `--base` to scripts that accept it):

```text
data/b2ai-voice-pediatric/1.1.0/
  features/static_features.tsv
  phenotype/pediatric/pediatric_medical_conditions.tsv
  phenotype/pediatric/pediatric_demographics.tsv  # optional diagnostics
  features/audio_quality_metrics.tsv             # optional diagnostics
  features/torchaudio_mfcc.parquet                # earlier exploratory C/D only
```

## Code roadmap

| Stage | Script | Purpose |
|---|---|---|
| HW3 | `HW3/load_data.py` | Initial data matching, split and RF baseline. |
| HW3 | `HW3/hw3_extended_27_questions.py` | Extended data and model diagnostics. |
| HW3 | `HW3/hw3_extended_development_only.py` | Adds a development-only analysis option. |
| HW3 | `HW3/hw3_oof_diagnostics.py` | Development-only out-of-fold diagnostics. |
| HW3 | `HW3/hw3_professor_one_file.py` | Consolidated diagnostics and model comparisons. |
| HW3 | `HW3/hw3_professor_one_file_revised.py` | Revised diagnostics, bootstrap and explicit reused-test safeguard. |
| HW4 | `HW4/HW4_optimization_SMOTE_ADASYN.py` | Nested RF optimization with unweighted, class-weighted, SMOTE and ADASYN approaches. |
| HW4 | `HW4/HW4_SVM_Additional_Model.py` | Nested SVM grid search and matched comparison. |
| HW5 | `HW5/HW4_followup_feature_representations.py` | Original matched A–D feature representation experiment and statistical comparisons. |

The original nine scripts are retained in chronological order. For public release, the only source changes replace the original machine-specific dataset path with a repository-relative path in eight files. The OOF diagnostic script imports its path from the development-only script and is unchanged. Training logic, seeds, metrics and original exploratory code are retained.

## Environment

Original environment: Python 3.10.12, scikit-learn 1.7.2 and imbalanced-learn 0.14.2. `requirements.txt` records the direct dependencies from the archived environment; it has not been tested on every OS.

From the repository root, in Linux/WSL or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell activation: `.venv\Scripts\Activate.ps1`. Keep the authorized dataset separate from the public repository contents.

## Example execution order

Run only on authorized local data. All `--out` directories below are local and must not be published. Historical scripts are included to show the research progression; do not rerun the exposed holdout merely to prepare for the discussion.

```bash
# Original HW3 baseline (historical split and evaluation)
python HW3/load_data.py

# Later development-only analysis; avoid historical holdout scoring
python HW3/hw3_extended_development_only.py --development-only --out local_results/hw3_extended
python HW3/hw3_oof_diagnostics.py --out local_results/hw3_oof
python HW3/hw3_professor_one_file_revised.py --out local_results/hw3_revised

# Full HW4 searches, excluding the reused test from development
python HW4/HW4_optimization_SMOTE_ADASYN.py --out local_results/hw4_rf --jobs 1
python HW4/HW4_SVM_Additional_Model.py --out local_results/hw4_svm --jobs 1

# HW5 data checks and original A–D follow-up
python HW5/HW4_followup_feature_representations.py --check-only
python HW5/HW4_followup_feature_representations.py --out local_results/hw5 --jobs 1
```

`--quick` in the HW4 scripts is for smoke tests only, not reportable research. The HW4 scripts have an explicit `--evaluate-reused-test` option for evaluating the frozen selected model in the same output directory; the held-out partition was already examined in earlier experiments and is not an independent prospective or external test. The revised HW3 script has a separate `--final-test` flag. Do not use these flags for hyperparameter selection.

## Final HW5 scope and statistics

The original follow-up code retains four representations: A (single-recording static features), B (within-child averages of static features), C (aggregated dynamic MFCC summaries), and D (B+C). Following the November 24 feedback, the final paper and presentation retain **A and B only**. C/D are historical exploratory analyses, not part of the final reported scope. The original script adjusts across four primary tests when all representations are available. The final static-only paper uses Holm correction across only the two B-versus-A comparisons. This is a reporting-scope change, not a new model fit.

For the final two-test adjustment, use the locally saved `followup_comparisons.csv` from the original experiment (after verifying the rows) and the existing `holm` function:

```python
import sys
import pandas as pd
sys.path.insert(0, "HW5")
from HW4_followup_feature_representations import holm
rows = pd.read_csv("local_results/hw5/followup_comparisons.csv")
rows = rows.loc[rows["comparison"].eq("B vs A")].copy()
assert sorted(rows["model"].tolist()) == ["RF", "SVM"]
rows["p_holm_static_only"] = holm(rows["p_value"].to_numpy())
print(rows[["model", "p_value", "p_holm_static_only"]])
```

The final report also compares RF and SVM on matched outer folds. Higher balanced accuracy and Yes recall for SVM during nested evaluation came with additional false positives; superiority was not statistically established. The study does not establish clinical utility or reliable independent generalization. Averaging static recordings did not improve mean balanced accuracy.

### RF versus SVM p-value (post hoc, exploratory)

The paper's RF-versus-SVM p = 0.5255 applies the same cross-validation-corrected paired t-test formula used in `compare()` to the five matched HW4 outer-fold balanced accuracies stored in the follow-up script as `HW4_FOLD_BA`. Run from the repository root after installing the dependencies. No dataset access or model fitting is required. This two-sided comparison is exploratory and unadjusted; the Holm adjustment above applies only to the two static B-versus-A comparisons.

```python
import math
import sys
import numpy as np
from scipy import stats
sys.path.insert(0, "HW5")
from HW4_followup_feature_representations import HW4_FOLD_BA

d = np.array(HW4_FOLD_BA["SVM"]) - np.array(HW4_FOLD_BA["RF"])
k = len(d)
correction = 1 / k + (1 / k) / (1 - 1 / k)  # 0.45
t = d.mean() / math.sqrt(correction * d.var(ddof=1))
p = 2 * stats.t.sf(abs(t), df=k - 1)
print(f"SVM - RF: {100 * d.mean():.2f} pp, t = {t:.3f}, p = {p:.4f}")
# SVM - RF: 5.95 pp, t = 0.695, p = 0.5255
```

The observed difference does not establish statistical superiority or equivalence.

## Dataset citation

Bensoussan, Y., et al. (2026). *Bridge2AI-Voice Pediatric Dataset*, version 1.1.0. PhysioNet. [doi:10.13026/h995-bt35](https://doi.org/10.13026/h995-bt35).

The code is provided for academic project review. No license to redistribute the underlying dataset is granted.
