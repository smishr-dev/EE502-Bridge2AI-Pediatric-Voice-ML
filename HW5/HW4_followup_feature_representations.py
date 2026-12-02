#!/usr/bin/env python3
"""HW4 follow-up: can better use of the existing recordings improve prediction?

Responds to Prof. Imtiaz's Nov 19, 2026 "Feature concern" email. Four feature
representations are compared on the SAME 210 development children, with the
SAME outer and inner folds and the SAME Random Forest and SVM tuning procedures
as HW4. Only the features change.

  A  HW4 baseline: 131 static features from the single picture-14 recording
  B  The same 131 static features, averaged over all of each child's picture
     recordings                                                   (primary)
  C  Mean and SD of each of the 60 MFCC coefficients over the frames of each
     picture recording (Section 5 of the email), averaged over each child's
     picture recordings                                           (primary)
  D  B and C together                                             (exploratory)

Pre-declared analysis: B vs A and C vs A, for RF and for SVM, on outer-fold
balanced accuracy, fold by fold on identical folds. D is exploratory. A gain
counts as consistent only if it appears in at least 4 of the 5 folds.
Statistical support uses the corrected paired t-test for cross-validation
(Nadeau & Bengio), Holm-adjusted over the four primary tests. Every result is
reported, including null results.

The historically reused 53-child test set is split off exactly as in HW4 and
is never used. Nothing here changes the submitted HW4 results.

Setup, once, in the WSL b2ai-check environment:
    pip install scikit-learn==1.7.2 imbalanced-learn==0.14.2
Run:
    python3 HW4_followup_feature_representations.py --check-only   # data checks only
    python3 HW4_followup_feature_representations.py --jobs 4       # full comparison
Options:
    --base PATH   dataset root (default: your v1.1.0 download)
    --out DIR     output folder (default: hw4_followup_features)
    --jobs N      parallel hyperparameter searches (same results, faster)

Outputs contain no participant IDs and no feature values.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
import sklearn
import imblearn
from scipy import stats
from imblearn.over_sampling import ADASYN, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, make_scorer, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42
LABEL = 'peds_mc_a_therapy'
BASE = Path(__file__).resolve().parents[1] / 'data' / 'b2ai-voice-pediatric' / '1.1.0'
NON_FEATURES = {'participant_id', 'session_id', 'task_name', 'transcription'}
TEXT_COLUMNS = {c: str for c in NON_FEATURES}
N_MFCC = 60
OUTER_FOLDS, INNER_FOLDS, RF_ITERATIONS = 5, 3, 12
RF_FAMILIES = ['unweighted', 'class_weight', 'SMOTE', 'ADASYN']
HW4_VERSIONS = {'scikit-learn': '1.7.2', 'imbalanced-learn': '0.14.2'}

# Outer-fold balanced accuracies from the submitted HW4 runs
# (nested_outer_fivefold_metrics.csv, svm_nested_outer_fold_metrics.csv).
# Representation A must reproduce these exactly.
HW4_FOLD_BA = {
    'RF': [0.5375, 0.50625, 0.5586510263929618, 0.4648093841642229, 0.5263929618768328],
    'SVM': [0.728125, 0.571875, 0.4134897360703812, 0.5146627565982405, 0.6627565982404692],
}
REPRESENTATIONS = {
    'A': 'HW4 baseline: static features, picture-14 only',
    'B': 'Static features averaged over all picture recordings',
    'C': 'MFCC mean + SD per coefficient, averaged over picture recordings',
    'D': 'B + C combined',
}
ROLE = {'A': 'baseline', 'B': 'primary', 'C': 'primary', 'D': 'exploratory'}

RF_SCORING = {
    'balanced_accuracy': 'balanced_accuracy',
    'accuracy': 'accuracy',
    'yes_recall': make_scorer(recall_score, pos_label='Yes', zero_division=0),
    'roc_auc': 'roc_auc',
}
SVM_SCORING = {
    'balanced_accuracy': 'balanced_accuracy',
    'accuracy': 'accuracy',
    'yes_recall': make_scorer(recall_score, pos_label='Yes', zero_division=0),
    'yes_f1': make_scorer(f1_score, pos_label='Yes', zero_division=0),
    'roc_auc': 'roc_auc',
}


def log(message):
    print(f'[{time.strftime("%H:%M:%S")}] {message}', flush=True)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str) + '\n', encoding='utf-8')


def clean_text(series):
    return series.astype(object).where(series.notna(), None).map(
        lambda v: v.strip() if isinstance(v, str) else v)


def numeric(frame, columns, errors):
    raw = frame[columns]
    values = raw.apply(pd.to_numeric, errors=errors)
    coerced = int((raw.notna() & values.isna()).sum().sum())
    return values.replace([np.inf, -np.inf], np.nan), coerced


# ----------------------------------------------------------------------------
# Data: A exactly as HW4, then B, C and D for the same development children
# ----------------------------------------------------------------------------

def load_static(base):
    path = base / 'features' / 'static_features.tsv'
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Use --base to point at the 1.1.0 folder.')
    static = pd.read_csv(path, sep='\t', dtype=TEXT_COLUMNS)
    for column in ['participant_id', 'session_id', 'task_name']:
        static[column] = clean_text(static[column])
    feature_columns = [c for c in static.columns if c not in NON_FEATURES]
    return static, feature_columns


def build_baseline(static, feature_columns, base):
    """Representation A, built with the same rules as both HW4 scripts."""
    path = base / 'phenotype' / 'pediatric' / 'pediatric_medical_conditions.tsv'
    medical = pd.read_csv(path, sep='\t', dtype={'participant_id': str})
    medical['participant_id'] = clean_text(medical['participant_id'])
    task = static.loc[static['task_name'].eq('picture-14')].copy()
    valid = medical.loc[medical[LABEL].isin(['No', 'Yes'])].copy()
    valid = (valid.sort_values(['participant_id', 'peds_mc_completed_at'], na_position='last')
                  .drop_duplicates('participant_id', keep='first'))
    joined = task.merge(valid, on='participant_id', how='inner')
    if joined.empty or joined['participant_id'].duplicated().any():
        raise ValueError('No matched rows or repeated participants. Stop and investigate.')
    X, _ = numeric(joined, feature_columns, errors='raise')
    y = joined[LABEL].copy()
    ids = joined['participant_id'].copy()
    counts = {str(k): int(v) for k, v in y.value_counts().items()}
    if len(X) != 263 or X.shape[1] != 131 or counts != {'No': 196, 'Yes': 67}:
        raise ValueError('Baseline differs from HW4 (expected 263 children, 131 features, '
                         f'196 No / 67 Yes); got {len(X)}, {X.shape[1]}, {counts}. STOP.')
    return X, y, ids


def development_split(X, y, ids):
    """The HW4 80/20 split. The 53-child test part is discarded here, unused."""
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=.20, stratify=y, random_state=SEED)
    dev_counts = {str(k): int(v) for k, v in y_dev.value_counts().items()}
    test_counts = {str(k): int(v) for k, v in y_test.value_counts().items()}
    if (len(X_dev) != 210 or dev_counts != {'No': 157, 'Yes': 53}
            or test_counts != {'No': 39, 'Yes': 14}):
        raise ValueError(f'HW4 split not reproduced: dev {dev_counts}, test {test_counts}. STOP.')
    return X_dev, y_dev, ids.loc[X_dev.index], dev_counts, test_counts


def is_picture(task_name):
    return isinstance(task_name, str) and task_name.startswith('picture-')


def build_static_average(static, feature_columns, dev_ids, dev_index):
    """Representation B: per child, the mean of each static feature over all of
    that child's picture recordings. Uses only that child's own recordings."""
    wanted = set(dev_ids)
    rows = static.loc[static['task_name'].map(is_picture)
                      & static['participant_id'].isin(wanted)]
    values, coerced = numeric(rows, feature_columns, errors='coerce')
    values.insert(0, 'participant_id', rows['participant_id'].to_numpy())
    means = values.groupby('participant_id').mean()
    per_child = rows.groupby('participant_id').size()
    B = means.reindex(list(dev_ids))
    B.index = dev_index
    counts = per_child.reindex(list(dev_ids)).fillna(0).astype(int).to_numpy()
    info = {
        'static_picture_recordings_dev': int(len(rows)),
        'dev_children_with_picture_recordings': int((counts > 0).sum()),
        'picture_recordings_per_child_median': float(np.median(counts)),
        'picture_recordings_per_child_min': int(counts.min()),
        'picture_recordings_per_child_max': int(counts.max()),
        'non_numeric_values_set_missing': coerced,
        'children_with_all_features_missing': int(B.isna().all(axis=1).sum()),
    }
    return B, counts, info


def mfcc_matrix(cell, n_frames):
    """Return (60 x T matrix, layout) or (None, reason)."""
    if cell is None:
        return None, 'missing_tensor'
    try:
        arr = np.asarray(cell, dtype=float)
    except (TypeError, ValueError):
        return None, 'unreadable'
    if arr.ndim == 2 and arr.size:
        if arr.shape == (N_MFCC, N_MFCC):
            return arr, 'square'
        if arr.shape[0] == N_MFCC:
            return arr, '60xT'
        if arr.shape[1] == N_MFCC:
            return arr.T, 'Tx60'
        return None, 'unexpected_shape'
    if arr.ndim == 1 and n_frames and arr.size == N_MFCC * int(n_frames):
        return arr.reshape(N_MFCC, int(n_frames)), 'flat_60xT'
    return None, 'unexpected_shape'


def frame_stats(matrix):
    m = np.where(np.isfinite(matrix), matrix, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        return np.concatenate([np.nanmean(m, axis=1), np.nanstd(m, axis=1)])


def build_mfcc_average(base, dev_ids, dev_index):
    """Representation C: for each picture recording, mean and SD of each MFCC
    coefficient over its frames; then the per-child mean over recordings."""
    path = base / 'features' / 'torchaudio_mfcc.parquet'
    files = [path] if path.is_file() else sorted(path.glob('*.parquet'))
    if not files:
        raise FileNotFoundError(f'Missing {path}')
    need = ['participant_id', 'task_name', 'n_frames', 'mfcc']
    first = pq.ParquetFile(str(files[0]))
    names = first.schema_arrow.names
    missing = [c for c in need if c not in names]
    if missing:
        raise ValueError(f'MFCC file lacks columns {missing}; it has {names}')
    mtype = first.schema_arrow.field('mfcc').type
    log(f'  MFCC storage type: {mtype}')
    if not (pa.types.is_list(mtype) or pa.types.is_large_list(mtype)
            or pa.types.is_fixed_size_list(mtype)):
        raise ValueError(f'Unsupported MFCC storage type {mtype}. Send this line to Claude.')

    wanted = set(dev_ids)
    usable_ids, usable_stats, square_ids, square_stats = [], [], [], []
    layout = Counter()
    frame_mismatch = 0
    for file in files:
        # pre_buffer=False streams the file; the default loads the whole column into memory.
        reader = pq.ParquetFile(str(file), buffer_size=8 << 20, pre_buffer=False)
        for batch in reader.iter_batches(batch_size=64, columns=need):
            table = pa.Table.from_batches([batch])
            pids = [v.strip() if isinstance(v, str) else v
                    for v in table.column('participant_id').to_pylist()]
            tasks = [v.strip() if isinstance(v, str) else v
                     for v in table.column('task_name').to_pylist()]
            keep = [p in wanted and is_picture(t) for p, t in zip(pids, tasks)]
            if not any(keep):
                continue
            kept = table.filter(pa.array(keep))
            kept_ids = [p for p, k in zip(pids, keep) if k]
            cells = kept.column('mfcc').to_pylist()
            frames = kept.column('n_frames').to_pylist()
            for pid, cell, n in zip(kept_ids, cells, frames):
                matrix, kind = mfcc_matrix(cell, n)
                layout[kind] += 1
                if matrix is None:
                    continue
                if kind == 'square':
                    square_ids.append(pid)
                    square_stats.append((frame_stats(matrix), frame_stats(matrix.T)))
                    continue
                if n is not None and abs(matrix.shape[1] - int(n)) > 1:
                    frame_mismatch += 1
                usable_ids.append(pid)
                usable_stats.append(frame_stats(matrix))

    # 60 x 60 matrices are ambiguous; orient them like the majority of the others.
    time_last = layout['60xT'] + layout['flat_60xT']
    use_transposed = layout['Tx60'] > time_last
    for pid, (as_is, transposed) in zip(square_ids, square_stats):
        usable_ids.append(pid)
        usable_stats.append(transposed if use_transposed else as_is)

    columns = ([f'mfcc{k:02d}_mean' for k in range(1, N_MFCC + 1)]
               + [f'mfcc{k:02d}_sd' for k in range(1, N_MFCC + 1)])
    if usable_stats:
        per_recording = pd.DataFrame(np.vstack(usable_stats), columns=columns)
    else:
        per_recording = pd.DataFrame(columns=columns, dtype=float)
    per_recording.insert(0, 'participant_id', usable_ids)
    means = per_recording.groupby('participant_id')[columns].mean()
    per_child = per_recording.groupby('participant_id').size()
    C = means.reindex(list(dev_ids))
    C.index = dev_index
    counts = per_child.reindex(list(dev_ids)).fillna(0).astype(int).to_numpy()
    info = {
        'mfcc_storage_type': str(mtype),
        'mfcc_layouts_seen': dict(layout),
        'square_60x60_oriented_as': 'Tx60' if use_transposed else '60xT',
        'mfcc_recordings_used_dev': int(len(usable_stats)),
        'dev_children_with_mfcc': int((counts > 0).sum()),
        'mfcc_recordings_per_child_median': float(np.median(counts)) if len(counts) else 0.0,
        'frame_count_mismatches': int(frame_mismatch),
    }
    return C, counts, info


# ----------------------------------------------------------------------------
# Models: identical to HW4_optimization_SMOTE_ADASYN.py and HW4_SVM_Additional_Model.py
# ----------------------------------------------------------------------------

def scores(y, pred, score):
    cm = confusion_matrix(y, pred, labels=['No', 'Yes'])
    return {
        'accuracy': float(accuracy_score(y, pred)),
        'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
        'yes_recall': float(recall_score(y, pred, pos_label='Yes', zero_division=0)),
        'yes_precision': float(precision_score(y, pred, pos_label='Yes', zero_division=0)),
        'yes_f1': float(f1_score(y, pred, pos_label='Yes', zero_division=0)),
        'roc_auc': float(roc_auc_score((np.asarray(y) == 'Yes').astype(int), score)),
        'tn': int(cm[0, 0]), 'fp': int(cm[0, 1]), 'fn': int(cm[1, 0]), 'tp': int(cm[1, 1]),
    }


def rf_pipeline(family):
    sampler, class_weight = 'passthrough', None
    if family == 'class_weight':
        class_weight = 'balanced'
    elif family == 'SMOTE':
        sampler = SMOTE(random_state=SEED)
    elif family == 'ADASYN':
        sampler = ADASYN(random_state=SEED)
    pipeline = ImbPipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('scale', StandardScaler()),
        ('sampler', sampler),
        ('model', RandomForestClassifier(random_state=SEED, n_jobs=1,
                                         class_weight=class_weight)),
    ])
    space = {
        'model__n_estimators': [75, 100, 150],
        'model__max_depth': [None, 8, 16],
        'model__min_samples_leaf': [1, 3, 5],
        'model__min_samples_split': [2, 5, 10],
        'model__max_features': ['sqrt', 'log2'],
    }
    if family == 'SMOTE':
        space['sampler__k_neighbors'] = [3, 5]
    if family == 'ADASYN':
        space['sampler__n_neighbors'] = [3, 5]
    return pipeline, space


def rf_predict(model, X):
    pred = model.predict(X)
    prob = model.predict_proba(X)
    return pred, prob[:, list(model.classes_).index('Yes')]


def svm_grid():
    cs = [0.01, 0.1, 1.0, 10.0]
    weights = [None, 'balanced']
    return [
        {'model__kernel': ['linear'], 'model__C': cs, 'model__class_weight': weights},
        {'model__kernel': ['rbf'], 'model__C': cs, 'model__gamma': ['scale', 0.01, 0.1],
         'model__class_weight': weights},
    ]


def choose_best_cv_index(cv_results):
    ba = np.nan_to_num(cv_results['mean_test_balanced_accuracy'], nan=-1)
    recall = np.nan_to_num(cv_results['mean_test_yes_recall'], nan=-1)
    auc = np.nan_to_num(cv_results['mean_test_roc_auc'], nan=-1)
    return int(sorted(range(len(ba)), key=lambda i: (-ba[i], -recall[i], -auc[i], i))[0])


def svm_predict(model, X):
    if list(model.classes_) != ['No', 'Yes']:
        raise ValueError(f'SVM class ordering changed: {list(model.classes_)}')
    return model.predict(X), np.asarray(model.decision_function(X), dtype=float)


def fit_rf_fold(X_tr, y_tr, fold, jobs, tag):
    inner = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=SEED + 100 + fold)
    choices = []
    for family in RF_FAMILIES:
        estimator, space = rf_pipeline(family)
        search = RandomizedSearchCV(
            estimator=estimator, param_distributions=space, n_iter=RF_ITERATIONS,
            scoring=RF_SCORING, refit='balanced_accuracy', cv=inner, n_jobs=jobs,
            random_state=SEED + fold, return_train_score=True, error_score=np.nan, verbose=0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                search.fit(X_tr, y_tr)
            except (ValueError, RuntimeError) as exc:
                log(f'    {tag} RF fold {fold}: {family} failed ({str(exc)[:100]})')
                continue
        j = search.best_index_
        res = search.cv_results_
        choices.append(({'family': family,
                         'cv_balanced_accuracy': float(res['mean_test_balanced_accuracy'][j]),
                         'cv_yes_recall': float(res['mean_test_yes_recall'][j]),
                         'cv_roc_auc': float(res['mean_test_roc_auc'][j]),
                         'best_params': search.best_params_}, search))
    if not choices:
        raise RuntimeError(f'{tag} RF fold {fold}: every family failed.')
    chosen = sorted((c for c, _ in choices), key=lambda r: (
        -r['cv_balanced_accuracy'], -r['cv_yes_recall'], -r['cv_roc_auc'],
        RF_FAMILIES.index(r['family'])))[0]
    model = next(s for c, s in choices if c['family'] == chosen['family']).best_estimator_
    selection = chosen['family'] + ' ' + json.dumps(chosen['best_params'], sort_keys=True)
    return model, selection, chosen['cv_balanced_accuracy']


def fit_svm_fold(X_tr, y_tr, fold, jobs, tag):
    inner = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=SEED + 100 + fold)
    pipe = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('scale', StandardScaler()),
        ('model', SVC(cache_size=256)),
    ])
    search = GridSearchCV(pipe, svm_grid(), scoring=SVM_SCORING, refit=choose_best_cv_index,
                          cv=inner, n_jobs=jobs, return_train_score=True, error_score='raise')
    search.fit(X_tr, y_tr)
    j = search.best_index_
    selection = json.dumps(search.best_params_, sort_keys=True)
    return search.best_estimator_, selection, float(search.cv_results_['mean_test_balanced_accuracy'][j])


def nested_cv(model_name, X_dev, y_dev, rep, jobs):
    fit = fit_rf_fold if model_name == 'RF' else fit_svm_fold
    predict = rf_predict if model_name == 'RF' else svm_predict
    outer = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED + 10)
    rows = []
    oof_pred = np.empty(len(y_dev), dtype=object)
    oof_score = np.empty(len(y_dev), dtype=float)
    seen = np.zeros(len(y_dev), dtype=int)
    for fold, (tr, va) in enumerate(outer.split(X_dev, y_dev), start=1):
        X_tr, y_tr = X_dev.iloc[tr], y_dev.iloc[tr]
        X_va, y_va = X_dev.iloc[va], y_dev.iloc[va]
        model, selection, inner_ba = fit(X_tr, y_tr, fold, jobs, rep)
        train = scores(y_tr, *predict(model, X_tr))
        pred, score = predict(model, X_va)
        held = scores(y_va, pred, score)
        oof_pred[va], oof_score[va] = pred, score
        seen[va] += 1
        row = {'representation': rep, 'model': model_name, 'outer_fold': fold,
               'n_features': int(X_dev.shape[1]), 'selected': selection,
               'inner_cv_balanced_accuracy': inner_ba,
               'train_accuracy': train['accuracy'],
               'train_balanced_accuracy': train['balanced_accuracy']}
        row.update(held)
        rows.append(row)
        log(f'  {rep} {model_name} fold {fold}: balanced accuracy {held["balanced_accuracy"]:.4f}, '
            f'Yes recall {held["yes_recall"]:.4f}, AUC {held["roc_auc"]:.4f}')
    if not np.all(seen == 1):
        raise RuntimeError('Outer folds do not cover each development child exactly once.')
    pooled = scores(y_dev, oof_pred, oof_score)
    pooled.update({'representation': rep, 'model': model_name})
    return rows, pooled


# ----------------------------------------------------------------------------
# Comparison against A on identical folds
# ----------------------------------------------------------------------------

def holm(pvalues):
    """Holm step-down adjustment; NaN p-values stay NaN."""
    p = np.asarray(pvalues, dtype=float)
    adjusted = np.full(p.shape, np.nan)
    finite = np.where(np.isfinite(p))[0]
    order = finite[np.argsort(p[finite])]
    running, m = 0.0, len(order)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def compare(folds, n_dev):
    test_share = 1 / OUTER_FOLDS
    correction = 1 / OUTER_FOLDS + test_share / (1 - test_share)
    rows = []
    for model_name in ['RF', 'SVM']:
        base = folds[(folds.model == model_name) & (folds.representation == 'A')]
        base = base.sort_values('outer_fold')
        for rep in ['B', 'C', 'D']:
            other = folds[(folds.model == model_name) & (folds.representation == rep)]
            if other.empty:
                continue
            other = other.sort_values('outer_fold')
            d = other.balanced_accuracy.to_numpy() - base.balanced_accuracy.to_numpy()
            d_auc = other.roc_auc.to_numpy() - base.roc_auc.to_numpy()
            sd = d.std(ddof=1)
            if sd > 0:
                t = d.mean() / math.sqrt(correction * sd ** 2)
                p = float(2 * stats.t.sf(abs(t), df=OUTER_FOLDS - 1))
            else:
                t, p = float('nan'), float('nan')
            rows.append({
                'model': model_name, 'comparison': f'{rep} vs A', 'role': ROLE[rep],
                'mean_delta_balanced_accuracy': float(d.mean()),
                'folds_better': int((d > 0).sum()), 'folds_worse': int((d < 0).sum()),
                'fold_deltas': ' '.join(f'{v:+.4f}' for v in d),
                'mean_delta_roc_auc': float(d_auc.mean()),
                'folds_auc_better': int((d_auc > 0).sum()),
                'corrected_t': float(t), 'p_value': p,
            })
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    primary = table.role.eq('primary')
    table['p_holm_primary'] = np.nan
    table.loc[primary, 'p_holm_primary'] = holm(table.loc[primary, 'p_value'])

    def verdict(r):
        consistent = r.mean_delta_balanced_accuracy > 0 and r.folds_better >= 4
        if r.role == 'exploratory':
            return 'exploratory: ' + ('gain in 4+ folds' if consistent else 'no clear gain')
        if consistent and r.p_holm_primary < 0.05:
            return 'improvement, consistent and statistically supported'
        if consistent:
            return 'consistent gain, not statistically confirmed'
        return 'no clear improvement'
    table['verdict'] = table.apply(verdict, axis=1)
    return table


def reproduction_check(folds):
    result = {}
    for model_name, expected in HW4_FOLD_BA.items():
        got = folds[(folds.model == model_name) & (folds.representation == 'A')]
        got = got.sort_values('outer_fold').balanced_accuracy.to_numpy()
        ok = len(got) == len(expected) and bool(np.allclose(got, expected, rtol=0, atol=1e-9))
        result[model_name] = {'reproduces_HW4': ok,
                              'hw4_fold_balanced_accuracy': expected,
                              'this_run': [float(v) for v in got]}
    return result


def summary_table(folds, pooled):
    rows = []
    for (model_name, rep), g in folds.groupby(['model', 'representation'], sort=False):
        p = pooled[(pooled.model == model_name) & (pooled.representation == rep)].iloc[0]
        rows.append({
            'model': model_name, 'representation': rep, 'role': ROLE[rep],
            'description': REPRESENTATIONS[rep], 'n_features': int(g.n_features.iloc[0]),
            'mean_balanced_accuracy': g.balanced_accuracy.mean(),
            'sd_balanced_accuracy': g.balanced_accuracy.std(ddof=0),
            'mean_yes_recall': g.yes_recall.mean(),
            'mean_roc_auc': g.roc_auc.mean(),
            'mean_train_balanced_accuracy': g.train_balanced_accuracy.mean(),
            'pooled_balanced_accuracy': p.balanced_accuracy,
            'pooled_roc_auc': p.roc_auc,
            'pooled_yes_found': f'{int(p.tp)}/{int(p.tp + p.fn)}',
            'pooled_false_positives': f'{int(p.fp)}/{int(p.fp + p.tn)}',
        })
    return pd.DataFrame(rows)


def write_report(out, info, summary, comparison, repro):
    pct = lambda v: f'{100 * v:.2f}%'
    lines = ['# HW4 follow-up: feature representations (development folds only)', '',
             'Same 210 development children, same outer and inner folds, same RF and SVM '
             'tuning as HW4; only the features change. The 53-child test set was not used.', '',
             '## Reproduction of HW4 (representation A)']
    for model_name, r in repro.items():
        lines.append(f'- {model_name}: ' + ('**matches HW4 fold by fold**' if r['reproduces_HW4']
                     else '**does NOT match HW4**; comparisons below are still on identical '
                          'folds within this run'))
    b, c = info['B'], info.get('C', {})
    lines += ['', '## Data used',
              f"- Picture recordings per development child: median "
              f"{b['picture_recordings_per_child_median']:.0f} "
              f"(range {b['picture_recordings_per_child_min']}–{b['picture_recordings_per_child_max']}); "
              f"{b['static_picture_recordings_dev']} recordings in total."]
    if c:
        lines.append(f"- MFCC: {c['mfcc_recordings_used_dev']} recordings used for "
                     f"{c['dev_children_with_mfcc']} of 210 children; layouts {c['mfcc_layouts_seen']}.")
    else:
        lines.append('- MFCC features could not be built, so C and D were skipped (see terminal).')
    for model_name in ['RF', 'SVM']:
        part = summary[summary.model == model_name]
        lines += ['', f'## {model_name}: mean of 5 outer folds',
                  '| Set | Role | Features | Balanced accuracy (SD) | Yes recall | ROC-AUC '
                  '| Yes found (pooled) | False positives (pooled) |',
                  '|---|---|---:|---:|---:|---:|---:|---:|']
        for _, r in part.iterrows():
            lines.append(f"| {r.representation} | {r.role} | {r.n_features} | "
                         f"{pct(r.mean_balanced_accuracy)} ({pct(r.sd_balanced_accuracy)}) | "
                         f"{pct(r.mean_yes_recall)} | {r.mean_roc_auc:.4f} | "
                         f"{r.pooled_yes_found} | {r.pooled_false_positives} |")
        part = comparison[comparison.model == model_name] if not comparison.empty else comparison
        if not part.empty:
            lines += ['', '| Comparison | Mean change in balanced accuracy | Folds better | '
                          'p (Holm, primary) | Verdict |', '|---|---:|---:|---:|---|']
            for _, r in part.iterrows():
                p = r.p_holm_primary if r.role == 'primary' else r.p_value
                p_text = ('n/a' if not np.isfinite(p) else '<0.001' if p < 0.001
                          else f'{p:.3f}')
                if r.role == 'exploratory':
                    p_text += ' (raw)'
                lines.append(f"| {r.comparison} | {100 * r.mean_delta_balanced_accuracy:+.2f} pts | "
                             f"{r.folds_better}/5 | {p_text} | {r.verdict} |")
    lines += ['', '## How to read this',
              '- B and C were declared as the primary comparisons before running; D is exploratory.',
              '- A gain counts as consistent only if it appears in at least 4 of 5 folds.',
              '- The corrected t-test accounts for overlapping training sets across folds; '
              'with five folds it can only confirm large, steady gains.',
              '- Averaging more recordings adds acoustic information, not more children: '
              'every set uses the same 210 development children.',
              '- These are development-fold estimates; no test-set result is claimed.']
    (out / 'FOLLOWUP_results_for_meeting.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


# ----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base', type=Path, default=BASE)
    parser.add_argument('--out', type=Path, default=Path('hw4_followup_features'))
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--check-only', action='store_true',
                        help='build the feature sets and print data checks; no model fitting')
    args = parser.parse_args()

    versions = {'python': sys.version.split()[0], 'scikit-learn': sklearn.__version__,
                'imbalanced-learn': imblearn.__version__, 'numpy': np.__version__,
                'pandas': pd.__version__, 'scipy': scipy.__version__, 'pyarrow': pa.__version__}
    log(f'Versions: {versions}')
    for name, wanted in HW4_VERSIONS.items():
        if versions[name] != wanted:
            log(f'WARNING: {name} {versions[name]} differs from HW4 ({wanted}); '
                f'A may not match HW4 exactly. Fix: pip install {name}=={wanted}')

    if not args.check_only:
        if (args.out / 'followup_summary.csv').exists():
            raise FileExistsError(f'{args.out} already has results. Use --out NEW_FOLDER.')
        args.out.mkdir(parents=True, exist_ok=True)

    log('Loading static features and labels')
    static, feature_columns = load_static(args.base)
    X, y, ids = build_baseline(static, feature_columns, args.base)
    X_dev, y_dev, dev_ids, dev_counts, test_counts = development_split(X, y, ids)
    del X, y
    log(f'  A: {X_dev.shape[0]} development children x {X_dev.shape[1]} features; '
        f'dev {dev_counts}; test {test_counts} set aside, unused')

    log('Building B: static features averaged over picture recordings')
    B, picture_counts, b_info = build_static_average(static, feature_columns, dev_ids, X_dev.index)
    log(f'  B: {B.shape[1]} features; {b_info}')
    info = {'versions': versions, 'development_counts': dev_counts,
            'test_counts_unused': test_counts, 'B': b_info}
    sets = {'A': X_dev, 'B': B}

    log('Building C: MFCC mean and SD per coefficient (reads the MFCC file; may take minutes)')
    try:
        C, mfcc_counts, c_info = build_mfcc_average(args.base, dev_ids, X_dev.index)
        log(f'  C: {C.shape[1]} features; {c_info}')
        if (mfcc_counts != picture_counts).any():
            c_info['children_where_mfcc_count_differs_from_static'] = int(
                (mfcc_counts != picture_counts).sum())
            log(f"  Note: MFCC and static recording counts differ for "
                f"{c_info['children_where_mfcc_count_differs_from_static']} children")
        info['C'] = c_info
        sets['C'] = C
        sets['D'] = pd.concat([B, C], axis=1)
        log(f"  D: {sets['D'].shape[1]} features")
    except Exception as exc:  # keep A and B even if the MFCC file is unusual
        log(f'  C and D SKIPPED: {type(exc).__name__}: {exc}')
        info['C_error'] = f'{type(exc).__name__}: {exc}'

    for name, frame in sets.items():
        if not frame.index.equals(X_dev.index):
            raise RuntimeError(f'{name} rows are not aligned with the development children.')
    if args.check_only:
        print(json.dumps(info, indent=2, default=str))
        log('Check complete. No models were fitted. Run again without --check-only.')
        return

    write_json(args.out / 'followup_data_checks.json', info)
    fold_rows, pooled_rows = [], []
    for rep, frame in sets.items():
        for model_name in ['RF', 'SVM']:
            log(f'Nested CV: {rep} ({REPRESENTATIONS[rep]}) with {model_name}')
            rows, pooled = nested_cv(model_name, frame, y_dev, rep, args.jobs)
            fold_rows += rows
            pooled_rows.append(pooled)
            pd.DataFrame(fold_rows).to_csv(args.out / 'followup_fold_metrics.csv', index=False)

    folds = pd.DataFrame(fold_rows)
    pooled = pd.DataFrame(pooled_rows)
    repro = reproduction_check(folds)
    summary = summary_table(folds, pooled)
    comparison = compare(folds, len(y_dev))
    summary.to_csv(args.out / 'followup_summary.csv', index=False)
    comparison.to_csv(args.out / 'followup_comparisons.csv', index=False)
    info['reproduction_check'] = repro
    write_json(args.out / 'followup_data_checks.json', info)
    write_report(args.out, info, summary, comparison, repro)

    print('\n=== REPRODUCTION OF HW4 (A) ===')
    for model_name, r in repro.items():
        print(f"{model_name}: {'MATCHES HW4' if r['reproduces_HW4'] else 'DOES NOT MATCH HW4'}")
    print('\n=== SUMMARY (mean of 5 outer folds) ===')
    cols = ['model', 'representation', 'role', 'n_features', 'mean_balanced_accuracy',
            'sd_balanced_accuracy', 'mean_yes_recall', 'mean_roc_auc',
            'pooled_yes_found', 'pooled_false_positives']
    print(summary[cols].to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    if not comparison.empty:
        print('\n=== COMPARISONS WITH A (same folds) ===')
        cols = ['model', 'comparison', 'role', 'mean_delta_balanced_accuracy', 'folds_better',
                'fold_deltas', 'p_value', 'p_holm_primary', 'verdict']
        print(comparison[cols].to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    log(f'Saved results to {args.out.resolve()}')
    log('Send Claude the printed summary or FOLLOWUP_results_for_meeting.md.')


if __name__ == '__main__':
    main()
