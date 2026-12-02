#!/usr/bin/env python3
"""
Bridge2AI-Voice Pediatric v1.1.0: extended HW3 diagnostics.

Addresses computable aspects of professor questions 1-27 WITHOUT claiming
raw audio was processed. Based on the user's October 2026 load_data.py.

Scientific safeguards:
 - Participant-level unique records; stops if duplicates remain.
 - Stratified 80/20 holdout, fixed before model selection.
 - 5-fold stratified CV only on the development set.
 - Imputation, scaling and feature reduction FIT WITHIN CV FOLDS.
 - Compare multiple models / transformations using balanced accuracy.
 - Retrain selected model on full development set, touch final test once.
 - Generated CSV/JSON summaries contain NO participant-level rows/IDs.

This does not access raw audio and cannot itself answer signal-processing
questions requiring audio access. Review dataset documentation separately.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    precision_score, recall_score, f1_score, roc_auc_score,
    make_scorer,
)
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, RepeatedStratifiedKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_BASE = Path(__file__).resolve().parents[1] / 'data' / 'b2ai-voice-pediatric' / '1.1.0'
EXCLUDE = ['participant_id', 'session_id', 'task_name', 'transcription']
SEED = 42


def eval_metrics(y, pred, proba=None):
    out = {
        'accuracy': float(accuracy_score(y, pred)),
        'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
        'yes_precision': float(precision_score(y, pred, pos_label='Yes', zero_division=0)),
        'yes_recall': float(recall_score(y, pred, pos_label='Yes', zero_division=0)),
        'yes_f1': float(f1_score(y, pred, pos_label='Yes', zero_division=0)),
        'confusion_matrix_No_Yes': confusion_matrix(y, pred, labels=['No', 'Yes']).tolist(),
    }
    if proba is not None and len(pd.unique(y)) == 2:
        out['roc_auc'] = float(roc_auc_score((np.asarray(y) == 'Yes').astype(int), proba))
    else:
        out['roc_auc'] = None
    return out


def forest(**kwargs):
    return RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1, **kwargs)


def build_candidates():
    # All feature transformations occur inside a scikit-learn Pipeline.
    return {
        'dummy_majority': Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('model', DummyClassifier(strategy='most_frequent')),
        ]),
        'rf_all_131': Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('model', forest()),
        ]),
        'rf_class_weight': Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('model', forest(class_weight='balanced')),
        ]),
        'rf_scaled_control': Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('scale', StandardScaler()),
            ('model', forest(class_weight='balanced')),
        ]),
        'rf_select_30': Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('select', SelectKBest(score_func=f_classif, k=30)),
            ('model', forest(class_weight='balanced')),
        ]),
        'rf_select_60': Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('select', SelectKBest(score_func=f_classif, k=60)),
            ('model', forest(class_weight='balanced')),
        ]),
        'rf_pca_95pct': Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('scale', StandardScaler()),
            ('pca', PCA(n_components=0.95, svd_solver='full')),
            ('model', forest(class_weight='balanced')),
        ]),
        'rf_balanced_leaf3': Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('model', forest(class_weight='balanced', min_samples_leaf=3)),
        ]),
        'rf_balanced_depth8': Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('model', forest(class_weight='balanced', max_depth=8)),
        ]),
    }


def write_json(path, val):
    with open(path, 'w', encoding='utf8') as f:
        json.dump(val, f, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, default=DEFAULT_BASE, help='Pediatric v1.1.0 dataset directory')
    parser.add_argument('--out', type=Path, default=Path('hw3_extended_results'))
    parser.add_argument('--quick', action='store_true', help='Only compare four basic pipelines; still uses 5 folds')
    parser.add_argument('--development-only', action='store_true', help='Run all CV comparisons and diagnostics without predicting or scoring on holdout test data')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    feat_path = args.base / 'features' / 'static_features.tsv'
    medical_path = args.base / 'phenotype' / 'pediatric' / 'pediatric_medical_conditions.tsv'
    if not feat_path.is_file() or not medical_path.is_file():
        raise FileNotFoundError('Required dataset files absent. Check --base path. Expected: '
                                f'{feat_path} and {medical_path}')

    features = pd.read_csv(feat_path, sep='\t')
    medical = pd.read_csv(medical_path, sep='\t')
    picture14 = features.loc[features['task_name'].eq('picture-14')].copy()
    medical_valid = medical.loc[medical['peds_mc_a_therapy'].isin(['Yes','No'])].copy()
    medical_valid = (medical_valid
                     .sort_values(['participant_id','peds_mc_completed_at'], na_position='last')
                     .drop_duplicates(subset='participant_id', keep='first'))
    working = pd.merge(picture14, medical_valid, how='inner', on='participant_id')
    duplicates = int(working['participant_id'].duplicated().sum())
    if duplicates:
        raise ValueError(f'{duplicates} duplicate participant rows after merge. Group-split '
                         'before using multiple recordings per person; do not run ordinary K-fold.')
    feature_columns = [x for x in features.columns if x not in EXCLUDE]
    X = working.loc[:, feature_columns].apply(pd.to_numeric, errors='raise')
    # Treat non-finite feature values as missing, but make that transformation transparent.
    inf_cells = int(np.isinf(X.to_numpy(dtype=float)).sum())
    X = X.replace([np.inf,-np.inf], np.nan)
    y = working['peds_mc_a_therapy'].copy()
    if y.nunique() != 2:
        raise ValueError('Expected Yes and No target labels, got: '+repr(y.value_counts().to_dict()))
    if len(X) < 30:
        raise ValueError('Insufficient participant data for the expected 5-fold experiment')
    unique_ids = int(working['participant_id'].nunique())

    quality_path = args.base / 'features' / 'audio_quality_metrics.tsv'
    if quality_path.is_file():
        audio_q = pd.read_csv(quality_path, sep='\t')
        quality_metadata = {'file_available': True, 'rows': int(len(audio_q)),
                            'columns': [str(v) for v in audio_q.columns]}
    else:
        quality_metadata = {'file_available': False, 'note': 'No raw audio was accessed'}

    # COUNT stats on entire selected data are descriptive checks, not feature-selection fits.
    feature_na = X.isna().sum()
    quality = {
        'feature_table_shape': list(features.shape),
        'medical_table_shape': list(medical.shape),
        'picture14_rows': int(len(picture14)),
        'picture14_unique_participants': int(picture14['participant_id'].nunique()),
        'medical_valid_unique_participants': int(medical_valid['participant_id'].nunique()),
        'working_shape': list(working.shape),
        'unique_participants': unique_ids,
        'duplicates_after_merge': duplicates,
        'target_counts': {str(k):int(v) for k,v in y.value_counts().items()},
        'feature_count': len(feature_columns),
        'feature_cols_with_missing': int((feature_na>0).sum()),
        'missing_cells': int(feature_na.sum()),
        'nonfinite_cells_converted_to_missing': inf_cells,
        'audio_quality_metrics': quality_metadata,
        'caveats': ['No raw audio analysis performed.',
                    'Signal sampling/windowing/denoising must be sourced from release docs, not claimed as new work.',
                    'One row per participant was confirmed BEFORE stratified subject-level splitting.'],
    }
    write_json(args.out/'data_quality_summary.json', quality)
    feature_na.rename_axis('feature').reset_index(name='missing_count').to_csv(
        args.out/'missing_by_feature.csv', index=False)
    print('Dataset loaded:',len(X),'unique participants,',X.shape[1],'input features')
    print('No/Yes:',quality['target_counts'])
    print('Number of missing cells:',int(feature_na.sum()),'; columns:',int((feature_na>0).sum()))

    # 80% development / 20% untouched test; one row == one subject verified.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED)
    assert set(X_dev.index).isdisjoint(set(X_test.index))
    print('Development:',len(X_dev),'Test:',len(X_test))
    print('Development classes:',y_dev.value_counts().to_dict())
    print('Test classes:',y_test.value_counts().to_dict())

    # Descriptive feature-scale, variance, and redundancy diagnostics based on development data only.
    # Fit imputer exclusively on the development portion. This is for DIAGNOSTICS, not CV scoring.
    diag_imputer = SimpleImputer(strategy='median')
    dev_imp = pd.DataFrame(diag_imputer.fit_transform(X_dev), columns=feature_columns, index=X_dev.index)
    scales = pd.DataFrame({
        'feature': feature_columns,
        'min_dev': dev_imp.min().to_numpy(),
        'max_dev': dev_imp.max().to_numpy(),
        'std_dev': dev_imp.std().to_numpy(),
        'iqr_dev': (dev_imp.quantile(.75)-dev_imp.quantile(.25)).to_numpy(),
    })
    scales.to_csv(args.out/'feature_ranges_development_only.csv', index=False)
    # Outliers are flagged, NOT automatically removed, because extreme values
    # could correspond to genuine voices and removal needs justification.
    q1, q3 = dev_imp.quantile(.25), dev_imp.quantile(.75)
    iqr = q3-q1
    outlier_flags = (dev_imp.lt(q1-1.5*iqr) | dev_imp.gt(q3+1.5*iqr))
    pd.DataFrame({'feature':feature_columns,
                  'iqr_outlier_count_development':outlier_flags.sum().to_numpy()})\
      .to_csv(args.out/'iqr_outlier_flags_development.csv', index=False)
    corr = dev_imp.corr(numeric_only=True).abs()
    arr = corr.to_numpy().copy()
    row,col = np.triu_indices_from(arr, k=1)
    pairs = pd.DataFrame({'feature_a':np.asarray(corr.columns)[row],
                          'feature_b':np.asarray(corr.columns)[col],
                          'abs_pearson_r':arr[row,col]})
    pairs.sort_values('abs_pearson_r',ascending=False).head(100).to_csv(
        args.out/'top_100_correlated_feature_pairs.csv', index=False)
    print('Highly correlated feature pairs |r| >= 0.90:', int((pairs.abs_pearson_r>=.90).sum()))

    # PCA variance diagnostics on development data alone (NOT selecting performance on the held-out test).
    standardized_dev = StandardScaler().fit_transform(dev_imp)
    pca_diag = PCA().fit(standardized_dev)
    expl_var = np.cumsum(pca_diag.explained_variance_ratio_)
    pd.DataFrame({'component': np.arange(1,len(expl_var)+1),
                  'cumulative_explained_variance': expl_var}).to_csv(
        args.out/'pca_explained_variance_development.csv',index=False)
    n95 = int(np.searchsorted(expl_var, .95)+1)
    print('Components for >=95% dev explained variance:',n95)
    # Optional plots. The analysis and CSV outputs still work if matplotlib
    # is not installed in the user's WSL virtual environment.
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8,5))
        ax.plot(np.arange(1,len(expl_var)+1),expl_var)
        ax.axhline(0.95,linestyle='--')
        ax.set(xlabel='Number of principal components',
               ylabel='Cumulative explained variance',
               title='PCA on development data only')
        fig.tight_layout()
        fig.savefig(args.out/'pca_scree_development.png',dpi=160)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(8,7))
        im = ax.imshow(dev_imp.corr(numeric_only=True).to_numpy(),vmin=-1,vmax=1,aspect='auto')
        ax.set(title='Feature correlation: development participants only',
               xlabel='Feature column index',ylabel='Feature column index')
        fig.colorbar(im,ax=ax,label='Pearson correlation')
        fig.tight_layout()
        fig.savefig(args.out/'feature_correlation_development.png',dpi=160)
        plt.close(fig)
    except ImportError:
        print('Matplotlib absent; CSV outputs were saved without plots.')

    scoring = {
        'accuracy': 'accuracy',
        'balanced_accuracy': 'balanced_accuracy',
        'precision_yes': make_scorer(precision_score, pos_label='Yes', zero_division=0),
        'recall_yes': make_scorer(recall_score, pos_label='Yes', zero_division=0),
        'f1_yes': make_scorer(f1_score, pos_label='Yes', zero_division=0),
        'roc_auc': 'roc_auc',
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = build_candidates()
    if args.quick:
        models = {k:models[k] for k in ('dummy_majority','rf_all_131','rf_class_weight','rf_select_30')}
    rows = []
    for name, model in models.items():
        print('5-fold cross-validation:', name,flush=True)
        # CV fits imputation, scaling, feature selection/PCA inside each TRAIN fold.
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Features .* are constant')
            scores = cross_validate(model, X_dev, y_dev, cv=cv,
                                    scoring=scoring, return_train_score=True,
                                    n_jobs=1, error_score='raise')
        row = {'candidate':name}
        for metric in scoring:
            row[f'cv_{metric}_mean'] = float(np.mean(scores['test_'+metric]))
            row[f'cv_{metric}_std'] = float(np.std(scores['test_'+metric]))
        row['cv_train_balanced_accuracy_mean'] = float(np.mean(scores['train_balanced_accuracy']))
        rows.append(row)
    results = pd.DataFrame(rows).sort_values(
        ['cv_balanced_accuracy_mean','cv_recall_yes_mean','cv_roc_auc_mean'],
        ascending=False).reset_index(drop=True)
    results.to_csv(args.out/'candidate_5fold_cv.csv',index=False)
    best_name = str(results.iloc[0]['candidate'])
    print('\nCV results (higher is better; choose balanced accuracy):')
    print(results[['candidate','cv_accuracy_mean','cv_balanced_accuracy_mean','cv_recall_yes_mean','cv_roc_auc_mean']].to_string(index=False))
    print('\nSelected using DEVELOPMENT CV only:', best_name)

    # Diagnostic performance across alternative random splits on development set.
    # Repeated CV is sensitivity evidence, NOT an independent external test.
    repeated = RepeatedStratifiedKFold(n_splits=5,n_repeats=3,random_state=123)
    repeat_scores = cross_validate(models[best_name],X_dev,y_dev,cv=repeated,
                                   scoring={'balanced_accuracy':'balanced_accuracy',
                                            'recall_yes':scoring['recall_yes']},
                                   n_jobs=1,error_score='raise')
    robustness = {
        'repeated_cv_folds':15,
        'repeat_cv_balanced_accuracy_mean':float(np.mean(repeat_scores['test_balanced_accuracy'])),
        'repeat_cv_balanced_accuracy_std':float(np.std(repeat_scores['test_balanced_accuracy'])),
        'repeat_cv_yes_recall_mean':float(np.mean(repeat_scores['test_recall_yes'])),
        'note':'Exploratory repeated CV within development subjects; not a new independent test.',
    }
    write_json(args.out/'repeat_cv_robustness.json',robustness)

    # Refit the CV-selected pipeline on development data for diagnostic plots / importance.
    # With --development-only, do NOT inspect labels or predictions for holdout subjects.
    final = models[best_name]
    final.fit(X_dev,y_dev)
    development_scores=eval_metrics(y_dev,final.predict(X_dev))
    if args.development_only:
        write_json(args.out/'development_selection.json',{
            'selected_model':best_name,
            'selection_metric':'5-fold development CV balanced accuracy',
            'development_size':int(len(X_dev)),
            'development_train_metrics_in_sample':development_scores,
            'note':'No holdout labels or predictions were scored. Use only development data for model exploration.',
        })
        print('\nDevelopment-only mode: holdout test NOT evaluated.')
        print('Selected candidate:',best_name)
    else:
        # Run heldout evaluation only once in final, pre-committed experiment.
        test_pred=final.predict(X_test)
        probabilities = None
        if hasattr(final,'predict_proba'):
            p=final.predict_proba(X_test)
            idx=list(final.classes_).index('Yes')
            probabilities=p[:,idx]
        final_scores=eval_metrics(y_test,test_pred,probabilities)
        write_json(args.out/'final_holdout_test.json',{
            'selected_model':best_name,
            'selection_metric':'CV balanced accuracy (5-fold, development data only)',
            'development_size':int(len(X_dev)),
            'test_size':int(len(X_test)),
            'development_train_metrics_in_sample':development_scores,
            'heldout_test_metrics':final_scores,
            'caution':'Test evaluated after model selection. If prior quick run evaluated the same test set, this is a repeated holdout evaluation, not an untouched independent test.',
        })
        print('\nHELD-OUT TEST results:')
        print(json.dumps(final_scores,indent=2))

    # Model inspection using DEVELOPMENT set alone. Train importance is descriptive,
    # not unbiased evidence for future participants.
    fitted_rf = final.named_steps['model']
    if hasattr(fitted_rf,'feature_importances_'):
        transformed_features = feature_columns
        if 'select' in final.named_steps:
            transformed_features = list(np.asarray(feature_columns)[final.named_steps['select'].get_support()])
        elif 'pca' in final.named_steps:
            transformed_features = [f'PC{i+1}' for i in range(len(fitted_rf.feature_importances_))]
        pd.DataFrame({'feature_or_component':transformed_features,
                      'rf_impurity_importance':fitted_rf.feature_importances_})\
          .sort_values('rf_impurity_importance',ascending=False)\
          .to_csv(args.out/'rf_feature_importance_exploratory.csv',index=False)
        # Pipeline-level permutation importance operates on original 131 features;
        # it's evaluated on the development data only and could be optimistic.
        perm = permutation_importance(final,X_dev,y_dev,n_repeats=4,
                                      scoring='balanced_accuracy',random_state=SEED,n_jobs=1)
        pd.DataFrame({'feature':feature_columns,
                      'permutation_importance_train_mean':perm.importances_mean,
                      'permutation_importance_train_std':perm.importances_std})\
          .sort_values('permutation_importance_train_mean',ascending=False)\
          .to_csv(args.out/'permutation_importance_development_exploratory.csv',index=False)

    print('\nReports saved in:',args.out.resolve())
    print('NOTE: 1-6 raw-audio questions need source documentation and/or approved audio access.')
    print('NOTE: one participant == one selected row; regular stratified folds are subject-disjoint here.')
    print('NOTE: LOSO has 1 subject per validation fold, so per-fold Yes-recall and ROC-AUC are not meaningful.')

if __name__ == '__main__':
    main()
