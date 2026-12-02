#!/usr/bin/env python3
"""HW3: ONE-FILE, professor-friendly Bridge2AI pediatric ML analysis.

Data: Bridge2AI-Voice Pediatric 1.1.0, task picture-14.
Target: peds_mc_a_therapy (history of speech therapy: Yes / No).

Run in WSL (after activating hw3-venv):
    python3 hw3_professor_one_file.py --quick
    python3 hw3_professor_one_file.py
    python3 hw3_professor_one_file.py --final-test  # optional, ONE deliberate use

This combines the core of load_data.py, the extended five-fold experiment,
participant/age/recording-quality checks, and out-of-fold evaluation.
It is SELF-CONTAINED: it does not import the old HW3 scripts.

Scientific limits:
- NO raw audio processed, denoised, segmented or resampled here.
- By DEFAULT the 53-person test set is excluded. The explicit --final-test
  flag evaluates the already-selected leaf3 model ONCE and saves the score.
  An earlier quick experiment examined these same test labels using a
  different model, so this holdout is NOT pristine/fully independent.
- Mean five-fold scores and OOF metrics are EXPLORATORY; nine candidate models
  were compared on these same development participants.
- Feature importance computed on training data is descriptive, not proof
  of generalization or clinical significance.
"""

# ================================================================
# 1. IMPORTS AND SETTINGS
# ================================================================
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
    roc_curve, make_scorer,
)
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, RepeatedStratifiedKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parents[1] / 'data' / 'b2ai-voice-pediatric' / '1.1.0'
SEED = 42
LABEL = 'peds_mc_a_therapy'
NON_FEATURES = {'participant_id', 'session_id', 'task_name', 'transcription'}


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def scores_for(y_true, predicted, p_yes):
    """Rows/columns for confusion matrix are in [No, Yes] order."""
    return {
        'accuracy': float(accuracy_score(y_true, predicted)),
        'balanced_accuracy': float(balanced_accuracy_score(y_true, predicted)),
        'yes_precision': float(precision_score(y_true, predicted, pos_label='Yes', zero_division=0)),
        'yes_recall': float(recall_score(y_true, predicted, pos_label='Yes', zero_division=0)),
        'yes_f1': float(f1_score(y_true, predicted, pos_label='Yes', zero_division=0)),
        'roc_auc': float(roc_auc_score((np.asarray(y_true) == 'Yes').astype(int), p_yes)),
        'confusion_matrix_No_Yes': confusion_matrix(y_true, predicted, labels=['No', 'Yes']).tolist(),
    }


# ================================================================
# 2. LOAD DATA, FILTER AND MERGE BY PARTICIPANT
# ================================================================
def load_data(base):
    features = pd.read_csv(base / 'features/static_features.tsv', sep='\t')
    medical = pd.read_csv(base / 'phenotype/pediatric/pediatric_medical_conditions.tsv', sep='\t')

    picture14 = features.loc[features['task_name'].eq('picture-14')].copy()
    valid_medical = medical.loc[medical[LABEL].isin(['No', 'Yes'])].copy()
    # Keep one valid medical record for each participant, as in original HW3.
    valid_medical = (valid_medical
        .sort_values(['participant_id', 'peds_mc_completed_at'], na_position='last')
        .drop_duplicates('participant_id', keep='first'))
    joined = picture14.merge(valid_medical, on='participant_id', how='inner')

    # There must be one selected example per participant to use ordinary
    # StratifiedKFold without participant leakage. Abort otherwise.
    if joined['participant_id'].duplicated().any():
        raise ValueError('Repeated participant IDs: use group-aware splitting first.')
    if joined.empty:
        raise ValueError('No matched picture-14 participants.')

    columns = [c for c in features.columns if c not in NON_FEATURES]
    X = joined[columns].apply(pd.to_numeric, errors='raise')
    n_infinite = int(np.isinf(X.to_numpy(dtype=float)).sum())
    X = X.replace([np.inf, -np.inf], np.nan)
    y = joined[LABEL]
    if set(y.unique()) != {'No', 'Yes'}:
        raise ValueError(f'Expected both No and Yes labels, got {y.unique()}')

    info = {
        'source_feature_rows': len(features), 'source_medical_rows': len(medical),
        'picture14_rows': len(picture14),
        'picture14_unique_participants': picture14.participant_id.nunique(),
        'matched_unique_participants': joined.participant_id.nunique(),
        'feature_count': len(columns), 'class_counts': y.value_counts().to_dict(),
        'missing_cells': int(X.isna().sum().sum()),
        'missing_feature_columns': int((X.isna().sum() > 0).sum()),
        'infinite_cells_replaced_by_missing': n_infinite,
    }
    return joined, X, y, columns, info


# ================================================================
# 3. OPTIONAL AGE / RECORDING-QUALITY AUDITS (NOT MODEL INPUTS)
# ================================================================
def audit_metadata(base, joined, out_dir):
    audit = {}
    demographics_path = base / 'phenotype/pediatric/pediatric_demographics.tsv'
    if demographics_path.exists():
        demographics = pd.read_csv(demographics_path, sep='\t')
        age_table = demographics[['participant_id', 'age']].copy()
        age_table['age'] = pd.to_numeric(age_table['age'], errors='coerce')
        if age_table['participant_id'].duplicated().any():
            raise ValueError('Duplicate IDs in demographics: review before age merge.')
        age_match = joined[['participant_id', LABEL]].merge(
            age_table, on='participant_id', how='left', validate='one_to_one')
        summary = age_match.groupby(LABEL)['age'].agg(['count','mean','std','min','median','max'])
        summary.to_csv(out_dir / 'age_summary_by_class.csv')
        audit['ages_missing'] = int(age_match['age'].isna().sum())
        audit['age_summary'] = summary.round(3).to_dict(orient='index')
        print('\nAge summary by class:\n', summary.round(2).to_string())

    quality_path = base / 'features/audio_quality_metrics.tsv'
    if quality_path.exists():
        quality = pd.read_csv(quality_path, sep='\t')
        q14 = quality.loc[quality['task_name'].eq('picture-14')]
        # Match the same recording SESSION, not just participant identity.
        merged = joined[['participant_id','session_id',LABEL]].merge(
            q14, on=['participant_id','session_id'], how='left', indicator=True,
            validate='one_to_one')
        availability = pd.crosstab(merged[LABEL], merged['_merge'])
        availability.to_csv(out_dir / 'quality_availability_by_class.csv')
        present = merged.loc[merged['_merge'].eq('both')]
        flags = [c for c in q14.columns if c.endswith('_check')]
        # Only treat explicitly true warning flags as warnings.
        warning_flags = present[flags].eq(True)
        counts = warning_flags.groupby(present[LABEL]).sum()
        counts.to_csv(out_dir / 'quality_warning_counts_by_class.csv')
        audit['quality_records_matched'] = len(present)
        audit['quality_records_unmatched'] = int(merged['_merge'].eq('left_only').sum())
        audit['matched_recordings_with_any_warning'] = int(warning_flags.any(axis=1).sum())
        print('\nQuality-record availability:\n', availability.to_string())
        print('\nQuality warnings by class:\n', counts.to_string())
    return audit


# ================================================================
# 4. FEATURE DIAGNOSTICS ON DEVELOPMENT DATA ONLY
# ================================================================
def feature_diagnostics(X_dev, out_dir):
    imputer = SimpleImputer(strategy='median')
    imputed = pd.DataFrame(imputer.fit_transform(X_dev),
                           columns=X_dev.columns, index=X_dev.index)
    q1, q3 = imputed.quantile(.25), imputed.quantile(.75)
    iqr = q3 - q1
    summary = pd.DataFrame({
        'feature': X_dev.columns,
        'min_dev': imputed.min().to_numpy(),
        'max_dev': imputed.max().to_numpy(),
        'std_dev': imputed.std().to_numpy(),
        'iqr_dev': iqr.to_numpy(),
        'iqr_outlier_count': (imputed.lt(q1-1.5*iqr) |
                              imputed.gt(q3+1.5*iqr)).sum().to_numpy(),
        'missing_count': X_dev.isna().sum().to_numpy(),
    })
    summary.to_csv(out_dir / 'development_feature_diagnostics.csv', index=False)

    correlation = imputed.corr().abs()
    upper = np.triu_indices(len(correlation.columns), 1)
    pairs = pd.DataFrame({
        'feature_a': np.asarray(imputed.columns)[upper[0]],
        'feature_b': np.asarray(imputed.columns)[upper[1]],
        'abs_pearson_r': correlation.to_numpy()[upper],
    }).sort_values('abs_pearson_r', ascending=False)
    pairs.head(100).to_csv(out_dir / 'top_correlated_pairs.csv', index=False)
    n_correlated = int((pairs.abs_pearson_r >= .90).sum())

    standardized = StandardScaler().fit_transform(imputed)
    cumulative = np.cumsum(PCA().fit(standardized).explained_variance_ratio_)
    pd.DataFrame({'component': np.arange(1,len(cumulative)+1),
                  'cumulative_explained_variance': cumulative}).to_csv(
                  out_dir / 'pca_variance.csv', index=False)
    components_95 = int(np.searchsorted(cumulative, .95) + 1)
    print(f'Highly correlated pairs (|r| >= 0.90): {n_correlated}')
    print(f'PCA components for >= 95% variance: {components_95}')
    return {'correlated_pairs_ge_0_90':n_correlated, 'pca_components_95pct':components_95}, cumulative


# ================================================================
# 5. MODELS: ALL PREPROCESSING IS INSIDE THE PIPELINES
# ================================================================
def random_forest(**settings):
    return RandomForestClassifier(n_estimators=100, random_state=SEED,
                                  n_jobs=-1, **settings)


def models():
    # Scaler / selector / PCA are refitted on each TRAINING fold only.
    return {
        'dummy_majority': Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('model', DummyClassifier(strategy='most_frequent'))]),
        'rf_all_131': Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('model', random_forest())]),
        'rf_class_weight': Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('model', random_forest(class_weight='balanced'))]),
        'rf_scaled_control': Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('scale', StandardScaler()),
            ('model', random_forest(class_weight='balanced'))]),
        'rf_select_30': Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('select', SelectKBest(f_classif, k=30)),
            ('model', random_forest(class_weight='balanced'))]),
        'rf_select_60': Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('select', SelectKBest(f_classif, k=60)),
            ('model', random_forest(class_weight='balanced'))]),
        'rf_pca_95pct': Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('scale', StandardScaler()),
            ('pca', PCA(n_components=.95, svd_solver='full')),
            ('model', random_forest(class_weight='balanced'))]),
        'rf_balanced_leaf3': Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('model', random_forest(class_weight='balanced', min_samples_leaf=3))]),
        'rf_balanced_depth8': Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('model', random_forest(class_weight='balanced', max_depth=8))]),
    }


# ================================================================
# 6. FIVE-FOLD CROSS-VALIDATION AND REPEATED CV
# ================================================================
def compare_models(X_dev, y_dev, candidates, out_dir):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    yes_p = make_scorer(precision_score, pos_label='Yes', zero_division=0)
    yes_r = make_scorer(recall_score, pos_label='Yes', zero_division=0)
    yes_f1 = make_scorer(f1_score, pos_label='Yes', zero_division=0)
    scoring = {'accuracy':'accuracy','balanced_accuracy':'balanced_accuracy',
               'precision_yes':yes_p,'recall_yes':yes_r,'f1_yes':yes_f1,
               'roc_auc':'roc_auc'}
    rows = []
    for name, pipeline in candidates.items():
        print('Five-fold CV:', name, flush=True)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Features .* are constant')
            evaluated = cross_validate(
                pipeline, X_dev, y_dev, cv=cv, scoring=scoring,
                return_train_score=True, n_jobs=1, error_score='raise')
        row = {'candidate':name}
        for metric in scoring:
            values = evaluated['test_'+metric]
            row[metric+'_mean'] = float(np.mean(values))
            row[metric+'_std'] = float(np.std(values))
        row['training_balanced_accuracy_mean'] = float(np.mean(
            evaluated['train_balanced_accuracy']))
        rows.append(row)
    table = pd.DataFrame(rows).sort_values(
        ['balanced_accuracy_mean','recall_yes_mean','roc_auc_mean'],
        ascending=False).reset_index(drop=True)
    table.to_csv(out_dir / 'model_comparison_5fold.csv', index=False)
    print('\nFive-fold comparison (development only):')
    print(table[['candidate','accuracy_mean','balanced_accuracy_mean',
                 'recall_yes_mean','roc_auc_mean']].to_string(index=False))

    # Repeated CV for the historically chosen leaf3 configuration.
    if 'rf_balanced_leaf3' in candidates:
        repeated = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=123)
        scored = cross_validate(candidates['rf_balanced_leaf3'], X_dev, y_dev,
            cv=repeated,
            scoring={'balanced_accuracy':'balanced_accuracy','recall_yes':yes_r},
            error_score='raise', n_jobs=1)
        rep = {'n_folds':15,
               'balanced_accuracy_mean':float(np.mean(scored['test_balanced_accuracy'])),
               'balanced_accuracy_std':float(np.std(scored['test_balanced_accuracy'])),
               'yes_recall_mean':float(np.mean(scored['test_recall_yes']))}
        save_json(out_dir / 'repeated_cv_leaf3.json', rep)
        print('Repeated CV leaf3: balanced accuracy',
              f"{rep['balanced_accuracy_mean']:.4f} +/- {rep['balanced_accuracy_std']:.4f}")
    return table


# ================================================================
# 7. OUT-OF-FOLD PREDICTIONS FOR A FIXED MODEL AND DUMMY BASELINE
# ================================================================
def oof_evaluate(X_dev, y_dev, candidates, out_dir):
    # Leaf3 was chosen AFTER examining nine CV candidates. Hence these are
    # exploratory out-of-fold scores, not unbiased nested-CV test estimates.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(cv.split(X_dev, y_dev))
    collected = {}
    roc_data = None
    for name in ['dummy_majority','rf_balanced_leaf3']:
        all_preds = np.empty(len(y_dev), dtype=object)
        all_probs = np.empty(len(y_dev), dtype=float)
        counts = np.zeros(len(y_dev), dtype=int)
        for train_idx, val_idx in folds:
            fitted = clone(candidates[name])
            fitted.fit(X_dev.iloc[train_idx],y_dev.iloc[train_idx])
            all_preds[val_idx] = fitted.predict(X_dev.iloc[val_idx])
            probs = fitted.predict_proba(X_dev.iloc[val_idx])
            yes_idx = list(fitted.classes_).index('Yes')
            all_probs[val_idx] = probs[:, yes_idx]
            counts[val_idx] += 1
        if not np.all(counts == 1):
            raise RuntimeError('Each development participant must be validated once.')
        metrics = scores_for(y_dev, all_preds, all_probs)
        collected[name] = metrics
        print('\nOOF:', name)
        print('Confusion matrix: actual rows No/Yes; predicted columns No/Yes')
        print(np.asarray(metrics['confusion_matrix_No_Yes']))
        print('Balanced accuracy:',round(metrics['balanced_accuracy'],4),
              '| Yes recall:',round(metrics['yes_recall'],4),
              '| Yes F1:',round(metrics['yes_f1'],4),
              '| ROC-AUC:',round(metrics['roc_auc'],4))
        if name == 'rf_balanced_leaf3':
            fpr,tpr,threshold = roc_curve((y_dev.to_numpy()=='Yes').astype(int), all_probs)
            roc_data = pd.DataFrame({'fpr':fpr,'tpr':tpr,'threshold':threshold})
            roc_data.to_csv(out_dir/'oof_roc_points.csv',index=False)
    save_json(out_dir/'oof_confusion_metrics.json',collected)
    return collected, roc_data


def bootstrap_oof_auc(X_dev, y_dev, candidates, out_dir, n_bootstrap=1000):
    """Conditional descriptive interval for FIXED out-of-fold probabilities.

    This resamples the observed validation predictions, NOT model training or
    model selection. It is not a nested-CV or independent-test confidence interval.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    p_yes = np.empty(len(y_dev), dtype=float)
    predicted = np.empty(len(y_dev), dtype=object)
    for train_idx, val_idx in cv.split(X_dev, y_dev):
        fitted = clone(candidates['rf_balanced_leaf3'])
        fitted.fit(X_dev.iloc[train_idx], y_dev.iloc[train_idx])
        yes_col = list(fitted.classes_).index('Yes')
        p_yes[val_idx] = fitted.predict_proba(X_dev.iloc[val_idx])[:, yes_col]
        predicted[val_idx] = fitted.predict(X_dev.iloc[val_idx])
    labels = (y_dev.to_numpy() == 'Yes').astype(int)
    # Save predictions without identifying fields for an auditable ROC analysis.
    pd.DataFrame({'actual_label':y_dev.to_numpy(),
                  'predicted_label':predicted,
                  'probability_yes':p_yes}).to_csv(
                  out_dir/'oof_predictions_for_review.csv', index=False)
    positive = np.where(labels == 1)[0]
    negative = np.where(labels == 0)[0]
    rng = np.random.default_rng(SEED)
    auc_values = np.empty(n_bootstrap)
    for k in range(n_bootstrap):
        rows = np.concatenate([rng.choice(positive, len(positive), replace=True),
                               rng.choice(negative, len(negative), replace=True)])
        auc_values[k] = roc_auc_score(labels[rows], p_yes[rows])
    report = {
        'oof_auc_observed': float(roc_auc_score(labels, p_yes)),
        'conditional_bootstrap_2_5_percent': float(np.percentile(auc_values, 2.5)),
        'conditional_bootstrap_97_5_percent': float(np.percentile(auc_values, 97.5)),
        'bootstrap_resamples': n_bootstrap,
        'warning': ('Exploratory participant-resampling interval conditional on '
                    'fixed OOF predictions. Does not account for model selection, '
                    'retraining variation, or reuse of folds. Not a definitive '
                    'population-performance confidence interval.'),
    }
    save_json(out_dir/'oof_auc_exploratory_bootstrap.json', report)
    print('OOF ROC-AUC:', round(report['oof_auc_observed'], 4),
          '| exploratory bootstrap range:',
          round(report['conditional_bootstrap_2_5_percent'],4), 'to',
          round(report['conditional_bootstrap_97_5_percent'],4))
    return report


def evaluate_preselected_model_on_reused_test(X_dev, y_dev, X_test, y_test,
                                                candidates, out_dir):
    """Optional, explicit historically reused holdout evaluation.

    Candidate and hyperparameters must remain locked regardless of its outcome.
    Do not use these test results to select new models or thresholds.
    """
    result_path = out_dir / 'historically_reused_test_leaf3_result.json'
    if result_path.exists():
        raise FileExistsError(
            f'{result_path} already exists. Do not repeat the test evaluation.')
    selected = clone(candidates['rf_balanced_leaf3'])
    selected.fit(X_dev, y_dev)
    predicted = selected.predict(X_test)
    yes_index = list(selected.classes_).index('Yes')
    p_yes = selected.predict_proba(X_test)[:, yes_index]
    result = scores_for(y_test, predicted, p_yes)
    result.update({
        'candidate_locked_before_this_test': 'rf_balanced_leaf3',
        'development_participants': len(y_dev),
        'holdout_participants': len(y_test),
        'prior_exposure': ('Same 53-person holdout previously evaluated with '
                           'rf_class_weight in a quick experiment. Therefore '
                           'this is not a pristine independent final test.'),
        'interpretation': ('Exploratory result on a historically reused holdout. '
                           'Do not tune any further settings based on it.'),
    })
    save_json(result_path, result)
    print('\nHISTORICALLY REUSED HOLDOUT (selected model; do not tune afterward):')
    print('Confusion matrix [No, Yes]:', result['confusion_matrix_No_Yes'])
    print('Accuracy:', round(result['accuracy'], 4),
          '| balanced accuracy:', round(result['balanced_accuracy'], 4),
          '| Yes recall:', round(result['yes_recall'], 4),
          '| ROC-AUC:', round(result['roc_auc'], 4))
    print('TEST DISCLOSURE: Holdout was already evaluated on an earlier different model.')
    return result


# ================================================================
# 8. EXPLORATORY FEATURE IMPORTANCE ON DEVELOPMENT DATA
# ================================================================
def feature_importance(X_dev, y_dev, candidates, out_dir):
    model = clone(candidates['rf_balanced_leaf3']).fit(X_dev,y_dev)
    importance = pd.DataFrame({'feature':X_dev.columns,
        'rf_impurity_importance':model.named_steps['model'].feature_importances_})
    importance.sort_values('rf_impurity_importance',ascending=False).to_csv(
        out_dir / 'feature_importance_training_only.csv', index=False)
    perm = permutation_importance(model,X_dev,y_dev,n_repeats=4,
        scoring='balanced_accuracy',random_state=SEED,n_jobs=1)
    pd.DataFrame({'feature':X_dev.columns,
        'permutation_importance_train_mean':perm.importances_mean,
        'permutation_importance_train_std':perm.importances_std}).sort_values(
        'permutation_importance_train_mean',ascending=False).to_csv(
        out_dir/'permutation_importance_training_only.csv',index=False)
    print('\nReminder: feature importance is from TRAINING data, not validated clinical predictors.')


def optional_plots(out_dir, cumulative, oof, roc_points):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('Matplotlib not installed; all numerical outputs are saved as CSV/JSON.')
        return
    fig,ax=plt.subplots(figsize=(6,4))
    ax.plot(np.arange(1,len(cumulative)+1), cumulative)
    ax.axhline(.95, linestyle='--', label='95% variance')
    ax.set(xlabel='Principal components',ylabel='Cumulative explained variance',
           title='PCA: development data only')
    ax.legend(); fig.tight_layout(); fig.savefig(out_dir/'pca_curve.png',dpi=160)
    plt.close(fig)
    cm=np.asarray(oof['rf_balanced_leaf3']['confusion_matrix_No_Yes'])
    fig,ax=plt.subplots(figsize=(4.5,4))
    ax.imshow(cm,cmap='Blues')
    for (r,c),value in np.ndenumerate(cm):
        ax.text(c,r,str(value),ha='center',va='center',fontsize=16)
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['No','Yes'],
           yticklabels=['No','Yes'],xlabel='Predicted',ylabel='Actual',
           title='Out-of-fold RF confusion matrix')
    fig.tight_layout();fig.savefig(out_dir/'oof_confusion_matrix.png',dpi=160)
    plt.close(fig)
    if roc_points is not None:
        fig,ax=plt.subplots(figsize=(5,4))
        ax.plot(roc_points.fpr,roc_points.tpr,label='RF OOF')
        ax.plot([0,1],[0,1],linestyle='--',label='Chance')
        ax.set(xlabel='False positive rate',ylabel='True positive rate',title='OOF ROC')
        ax.legend(); fig.tight_layout();fig.savefig(out_dir/'oof_roc.png',dpi=160)
        plt.close(fig)
    print('Figures saved to:',out_dir)


# ================================================================
# 9. MAIN: ONE COMMAND RUNS THE WHOLE DEVELOPMENT-ONLY ANALYSIS
# ================================================================
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=BASE)
    parser.add_argument('--out',type=Path,default=Path('hw3_one_file_results'))
    parser.add_argument('--quick',action='store_true',
        help='Compare four illustrative models instead of all nine; still runs OOF and audits')
    parser.add_argument('--final-test', action='store_true',
        help='Explicit optional evaluation of the previously exposed 53-person test split, ONCE')
    args=parser.parse_args()
    if args.quick and args.final_test:
        parser.error('--final-test requires the full nine-model run (omit --quick).')
    args.out.mkdir(parents=True,exist_ok=True)
    if args.final_test and (args.out/'historically_reused_test_leaf3_result.json').exists():
        parser.error('Final test result already saved in this output folder. Do not run it again.')
    joined,X,y,columns,info=load_data(args.base)
    print('Data:',len(X),'participants;',len(columns),'acoustic features')
    print('Label counts:',info['class_counts'])
    print('Missing cells:',info['missing_cells'],
          '| feature columns containing missing:',info['missing_feature_columns'])

    extra=audit_metadata(args.base,joined,args.out)
    # Recreate EXACTLY the earlier 80/20 split. Default leaves test untouched.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X,y,test_size=.20,stratify=y,random_state=SEED)
    print('\nDevelopment participants:',len(X_dev),
          '| excluded test participants:',len(X)-len(X_dev))
    print('Development classes:',y_dev.value_counts().to_dict())

    diagnostics,cumulative=feature_diagnostics(X_dev,args.out)
    all_models=models()
    if args.quick:
        chosen=['dummy_majority','rf_all_131','rf_select_30','rf_balanced_leaf3']
        compared={name:all_models[name] for name in chosen}
    else:
        compared=all_models
    compare_models(X_dev,y_dev,compared,args.out)
    oof,roc_points=oof_evaluate(X_dev,y_dev,all_models,args.out)
    bootstrap_report = bootstrap_oof_auc(X_dev,y_dev,all_models,args.out)
    if args.final_test:
        evaluate_preselected_model_on_reused_test(
            X_dev,y_dev,X_test,y_test,all_models,args.out)
    feature_importance(X_dev,y_dev,all_models,args.out)
    optional_plots(args.out,cumulative,oof,roc_points)

    save_json(args.out/'study_summary.json', {
        'dataset':info, 'age_and_quality_audits':extra,
        'development_size':len(X_dev),
        'test_size':len(X)-len(X_dev),
        'historically_reused_test_evaluated_in_this_run': bool(args.final_test),
        'oof_auc_conditional_bootstrap': bootstrap_report,
        'feature_diagnostics':diagnostics,
        'known_limitations':[
            'The test split was evaluated in an earlier quick experiment; it is not a pristine new holdout.',
            'Default run excludes holdout; --final-test explicitly scores it once.',
            'Out-of-fold metrics are exploratory because the RF configuration was chosen after model comparison.',
            'No raw waveform processing, noise reduction, windowing or resampling was performed.',
            'Training-only feature importances do not establish external predictive importance.',
        ],
    })
    print('\nDONE. One script; reports:',args.out.resolve())
    print('The model comparison is exploratory; near-dummy performance must not be overstated.')
    if args.final_test:
        print('FREEZE MODELS NOW: do not use the previously viewed test set to make further changes.')


if __name__=='__main__':
    main()
