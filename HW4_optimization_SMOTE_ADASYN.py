#!/usr/bin/env python3
"""HW4 extension: nested hyperparameter search + class imbalance experiments.

Original source: Bridge2AI-Voice Pediatric v1.1.0, picture-14, peds_mc_a_therapy.

This program deliberately keeps the historically inspected 53-participant test
partition OUT of model development. Run normal analysis first. Only after the
model/sampler selection is frozen should you run --evaluate-reused-test ONCE.

Main run:
    python HW4_optimization_SMOTE_ADASYN.py
Quick smoke-test ONLY (not reportable):
    python HW4_optimization_SMOTE_ADASYN.py --quick
Previously viewed holdout (only after full run is complete):
    python HW4_optimization_SMOTE_ADASYN.py --evaluate-reused-test

Requirements: pandas, numpy, scikit-learn, imbalanced-learn, joblib.
IMPORTANT: Never run SMOTE or ADASYN before splitting into CV training folds.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import imblearn
from imblearn.over_sampling import ADASYN, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, make_scorer)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     train_test_split, cross_validate)
from sklearn.preprocessing import StandardScaler

SEED = 42
LABEL = 'peds_mc_a_therapy'
BASE = Path(__file__).resolve().parents[1] / 'data' / 'b2ai-voice-pediatric' / '1.1.0'
NON_FEATURES = {'participant_id', 'session_id', 'task_name', 'transcription'}
FAMILIES = ['unweighted', 'class_weight', 'SMOTE', 'ADASYN']
YES_RECALL = make_scorer(recall_score, pos_label='Yes', zero_division=0)
SCORING = {
    'balanced_accuracy': 'balanced_accuracy',
    'accuracy': 'accuracy',
    'yes_recall': YES_RECALL,
    'roc_auc': 'roc_auc',
}


def json_save(path: Path, data: dict):
    path.write_text(json.dumps(data, indent=2, default=str, allow_nan=False), encoding='utf-8')


def load_dataset(base: Path):
    features_path = base / 'features/static_features.tsv'
    phenotype_path = base / 'phenotype/pediatric/pediatric_medical_conditions.tsv'
    if not features_path.is_file() or not phenotype_path.is_file():
        raise FileNotFoundError(
            f'Missing dataset TSV. Expected:\n{features_path}\n{phenotype_path}\n'
            'Use --base PATH if the dataset is in another location.')

    features = pd.read_csv(features_path, sep='\t')
    phenotype = pd.read_csv(phenotype_path, sep='\t')
    task = features.loc[features['task_name'].eq('picture-14')].copy()
    valid = phenotype.loc[phenotype[LABEL].isin(['No', 'Yes'])].copy()
    valid = (valid.sort_values(['participant_id', 'peds_mc_completed_at'],
                               na_position='last')
                  .drop_duplicates('participant_id', keep='first'))
    joined = task.merge(valid, on='participant_id', how='inner')
    if joined.empty or joined.participant_id.duplicated().any():
        raise ValueError('No matched records, or duplicate participants; inspect dataset before CV.')

    feature_columns = [c for c in features.columns if c not in NON_FEATURES]
    X = joined[feature_columns].apply(pd.to_numeric, errors='raise')
    X = X.replace([np.inf, -np.inf], np.nan)
    y = joined[LABEL].copy()
    if set(y.unique()) != {'No', 'Yes'}:
        raise ValueError(f'Expected labels No and Yes, got {set(y.unique())}')

    metadata = {
        'task': 'picture-14', 'target': LABEL,
        'feature_rows_public_release': int(len(features)),
        'all_matched_participants': int(len(y)),
        'feature_count': int(X.shape[1]),
        'label_counts': {str(k): int(v) for k, v in y.value_counts().items()},
        'missing_feature_values': int(X.isna().sum().sum()),
        'feature_columns_with_missing': int((X.isna().sum() > 0).sum()),
    }
    return X, y, metadata


def split_development(X, y):
    # EXACTLY preserves the HW4 80/20 split, including prior holdout exposure.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=.20, stratify=y, random_state=SEED)
    return X_dev, X_test, y_dev, y_test


def pipeline_and_search_space(family: str):
    if family not in FAMILIES:
        raise ValueError(f'Unknown family {family}')
    sampler = 'passthrough'
    class_weight = None
    if family == 'class_weight':
        class_weight = 'balanced'
    elif family == 'SMOTE':
        sampler = SMOTE(random_state=SEED)
    elif family == 'ADASYN':
        sampler = ADASYN(random_state=SEED)

    # Neighbor-based SMOTE/ADASYN depends on feature distances; standardize
    # using only TRAINING observations, then oversample inside the pipeline.
    pipeline = ImbPipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('scale', StandardScaler()),
        ('sampler', sampler),
        ('model', RandomForestClassifier(
            random_state=SEED, n_jobs=1, class_weight=class_weight)),
    ])
    param_distribution = {
        'model__n_estimators': [75, 100, 150],
        'model__max_depth': [None, 8, 16],
        'model__min_samples_leaf': [1, 3, 5],
        'model__min_samples_split': [2, 5, 10],
        'model__max_features': ['sqrt', 'log2'],
    }
    if family == 'SMOTE':
        param_distribution['sampler__k_neighbors'] = [3, 5]
    if family == 'ADASYN':
        param_distribution['sampler__n_neighbors'] = [3, 5]
    return pipeline, param_distribution


def make_search(family, cv, n_iter, jobs, seed):
    estimator, distribution = pipeline_and_search_space(family)
    return RandomizedSearchCV(
        estimator=estimator,
        param_distributions=distribution,
        n_iter=n_iter,
        scoring=SCORING,
        refit='balanced_accuracy',  # primary professor-relevant selection metric
        cv=cv,
        n_jobs=jobs,
        random_state=seed,
        return_train_score=True,
        error_score=np.nan,   # if ADASYN configuration fails, record the failure
        verbose=0,
    )


def metrics(model, X, y):
    pred = model.predict(X)
    prob = model.predict_proba(X)
    yes_index = list(model.classes_).index('Yes')
    yes_scores = prob[:, yes_index]
    result = {
        'accuracy': float(accuracy_score(y, pred)),
        'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
        'yes_recall': float(recall_score(y, pred, pos_label='Yes', zero_division=0)),
        'yes_precision': float(precision_score(y, pred, pos_label='Yes', zero_division=0)),
        'yes_f1': float(f1_score(y, pred, pos_label='Yes', zero_division=0)),
        'roc_auc': float(roc_auc_score((y.to_numpy() == 'Yes').astype(int), yes_scores)),
        'cm_actual_No_Yes__predicted_No_Yes': confusion_matrix(
            y, pred, labels=['No', 'Yes']).tolist(),
    }
    return result, pred, yes_scores


def cv_best_entry(search, family):
    j = search.best_index_
    scores = search.cv_results_
    return {
        'family': family,
        'cv_balanced_accuracy': float(scores['mean_test_balanced_accuracy'][j]),
        'cv_accuracy': float(scores['mean_test_accuracy'][j]),
        'cv_yes_recall': float(scores['mean_test_yes_recall'][j]),
        'cv_roc_auc': float(scores['mean_test_roc_auc'][j]),
        'cv_train_accuracy': float(scores['mean_train_accuracy'][j]),
        'cv_train_balanced_accuracy': float(scores['mean_train_balanced_accuracy'][j]),
        'best_params': search.best_params_,
    }


def choose_family(rows):
    # Balanced accuracy is the PRIMARY metric. Recall and AUC are tie breakers.
    # Use a stable preferring-unsampled order if all performance metrics tie.
    return sorted(rows, key=lambda row: (
        -row['cv_balanced_accuracy'],
        -row['cv_yes_recall'],
        -row['cv_roc_auc'],
        FAMILIES.index(row['family'])),
    )[0]


def summarize_outer_results(rows):
    keys = ['train_accuracy', 'train_balanced_accuracy',
            'outer_accuracy', 'outer_balanced_accuracy',
            'outer_yes_recall', 'outer_yes_precision', 'outer_yes_f1',
            'outer_roc_auc']
    summary = {}
    for key in keys:
        x = np.array([row[key] for row in rows], dtype=float)
        summary[key+'_mean'] = float(x.mean())
        summary[key+'_std'] = float(x.std())
    summary['selected_family_counts'] = dict(Counter(row['selected_family'] for row in rows))
    return summary


def build_report(out: Path, dataset, train_counts, test_counts,
                 outer_summary=None, full_choice=None, full_candidates=None,
                 train_metrics=None, reused_test=None, quick=False):
    def pct(v): return f'{100*v:.2f}%'
    lines = [
        '# HW4 Extension: RF Hyperparameter Optimization and Imbalance Handling',
        '',
        '> **QUICK SMOKE-TEST: NOT FOR REPORTING**' if quick else
        '> DEVELOPMENT ANALYSIS: frozen test results are separate; this section is reportable with the stated limitations.',
        '',
        '## Dataset and protocol',
        f"- Picture-14: **{dataset['all_matched_participants']} children**, "
        f"**{dataset['feature_count']} precomputed features**.",
        f"- Labels: {dataset['label_counts']}; 80/20 preserved from earlier HW4.",
        f'- Development labels: {train_counts}; historically inspected test labels: {test_counts}.',
        '- Missing features imputed by training-fold medians.',
        '- Four treatments: unweighted RF; class-weighted RF; SMOTE + RF; ADASYN + RF.',
        '- Scale and resampling reside in imbalanced-learn pipelines INSIDE CV training folds.',
        '- Hyperparameters tuned by inner stratified CV, selecting mean balanced accuracy.',
        '- Outer stratified CV evaluates the complete sampler + hyperparameter-selection procedure.',
        '- **No synthetic samples are created from held-out validation or test participants.**',
        '- The previously inspected 53-child holdout cannot be described as a pristine test.',
        '',
    ]
    if outer_summary:
        lines += ['## Nested cross-validation summary (outer held-out folds)',
                  '| Metric | Mean | Standard deviation |', '|---|---:|---:|']
        for key,label in [
            ('train_accuracy','Training accuracy (original distribution)'),
            ('train_balanced_accuracy','Training balanced accuracy'),
            ('outer_accuracy','Outer-fold held-out accuracy'),
            ('outer_balanced_accuracy','Outer-fold held-out balanced accuracy'),
            ('outer_yes_recall','Outer-fold Yes recall'),
            ('outer_roc_auc','Outer-fold ROC-AUC')]:
            lines.append(f"| {label} | {outer_summary[key+'_mean']:.4f} | "
                         f"{outer_summary[key+'_std']:.4f} |")
        lines += ['', f"- Sampler/model family chosen within outer folds: "
                     f"{outer_summary['selected_family_counts']}", '']
    if full_candidates:
        lines += ['## Five-fold tuned comparison on all development participants',
                  '| Class-imbalance approach | Inner-CV balanced accuracy | Yes recall | ROC-AUC |',
                  '|---|---:|---:|---:|']
        for item in full_candidates:
            lines.append(f"| {item['family']} | {item['cv_balanced_accuracy']:.4f} | "
                         f"{item['cv_yes_recall']:.4f} | {item['cv_roc_auc']:.4f} |")
        lines += ['', 'This table is for selecting the final development model. It is '
                     '**not an unbiased evaluation of the final selected winner**.', '']
    if full_choice:
        lines += ['## Best selected setting (development CV only)',
                  f"- Best family: **{full_choice['family']}**.",
                  f"- Best five-fold development CV balanced accuracy: "
                  f"**{full_choice['cv_balanced_accuracy']:.4f}**.",
                  '- Selected hyperparameters:']
        for key,val in full_choice['best_params'].items():
            lines.append(f'  - `{key}` = `{val}`')
        lines += ['', '## Accuracy after refitting the selected model on all 210 development children']
    if train_metrics:
        lines += [f"- Training accuracy: **{pct(train_metrics['accuracy'])}**.",
                  f"- Training balanced accuracy: **{pct(train_metrics['balanced_accuracy'])}**.",
                  f"- Training Yes recall: **{pct(train_metrics['yes_recall'])}**.",
                  '- Training results were evaluated on ORIGINAL development participants, '
                  'not on duplicated/synthetic oversampled rows.', '']
    if reused_test:
        lines += ['## Historically reused 53-child test (performed after model lock)',
                  f"- Test accuracy: **{pct(reused_test['accuracy'])}**.",
                  f"- Test balanced accuracy: **{pct(reused_test['balanced_accuracy'])}**.",
                  f"- Test Yes recall: **{pct(reused_test['yes_recall'])}**.",
                  f"- Test ROC-AUC: **{reused_test['roc_auc']:.4f}**.",
                  f"- Test confusion matrix, [actual No, actual Yes] rows: "
                  f"`{reused_test['cm_actual_No_Yes__predicted_No_Yes']}`.",
                  '- **Disclosure:** this partition was already used with another '
                  'model in earlier HW4 exploratory work and is NOT independent.', '']
    else:
        lines += ['## Historically reused 53-child test',
                  '- **Not evaluated in this run.** Use `--evaluate-reused-test` only '
                  'after the full development result and chosen model are fixed.', '']
    lines += [
        '## Interpretation safeguards',
        '- Whether SMOTE/ADASYN improves minority recall is an empirical result; '
        '**do not assume or fabricate an improvement**.',
        '- With 131 input dimensions and few Yes cases, interpolated synthetic '
        'vectors might not represent realistic pediatric recordings.',
        '- Outer CV is a more honest estimate of the tuning PROCEDURE than best '
        'inner CV; it still evaluates participants from the same dataset.',
        '- If a particular class has no positive predictions, Yes precision is '
        'defined as zero by convention, and recall is zero.',
        '- No new patients or externally collected recordings were evaluated.',
    ]
    (out/'HW4_results_for_report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def evaluate_saved_test(args):
    out = args.out or Path('hw4_hpo_full')
    final_file = out / 'locked_selected_model.joblib'
    output_file = out / 'historically_reused_test_optimized.json'
    if output_file.exists():
        raise FileExistsError(f'Test already evaluated. Do not repeat/test-tune: {output_file}')
    if not final_file.is_file():
        raise FileNotFoundError(f'Missing frozen full-development model: {final_file}. Run a FULL normal analysis first.')
    locked = joblib.load(final_file)
    if locked.get('quick_run', True):
        raise RuntimeError('Cannot evaluate the holdout for a quick smoke test.')
    X, y, metadata = load_dataset(args.base)
    X_dev, X_test, y_dev, y_test = split_development(X, y)
    if metadata['all_matched_participants'] != locked['dataset']['all_matched_participants'] or len(X_dev) != locked['n_dev']:
        raise ValueError('Dataset changed from frozen training run. Stop and investigate.')
    test, predictions, probabilities = metrics(locked['model'], X_test, y_test)
    test['disclosure'] = ('Historically reused 53-child holdout. An earlier model '
                          'had already been evaluated on these labels; the reported '
                          'optimized model was selected from development data only.')
    json_save(output_file, test)
    pd.DataFrame({'actual_label':y_test.to_numpy(),
                  'predicted_label':predictions,
                  'probability_yes':probabilities}).to_csv(out/'test_predictions_no_identifiers.csv', index=False)
    print('\nHISTORICALLY REUSED TEST, after model lock')
    print(json.dumps(test, indent=2))
    build_report(out, metadata, locked['dev_counts'], locked['test_counts'],
                 locked['outer_summary'], locked['full_choice'],
                 locked['full_candidates'], locked['training_metrics'],
                 reused_test=test, quick=False)
    print('\nUPDATED:', out/'HW4_results_for_report.md')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=BASE, help='PhysioNet 1.1.0 root')
    parser.add_argument('--out', type=Path, default=None, help='Output directory')
    parser.add_argument('--quick', action='store_true', help='Fast smoke test only; NOT reportable')
    parser.add_argument('--evaluate-reused-test', action='store_true',
                        help='Use only ONCE after final model is locked; no retuning')
    parser.add_argument('--jobs', type=int, default=1,
                        help='Concurrent hyperparameter-search jobs (default 1; low overhead)')
    parser.add_argument('--iterations', type=int, default=12,
                        help='Randomized configurations tried per family per search (default 12)')
    args=parser.parse_args()
    if args.quick and args.evaluate_reused_test:
        parser.error('--quick and --evaluate-reused-test cannot be combined')
    args.out = args.out or Path('hw4_hpo_quick' if args.quick else 'hw4_hpo_full')
    if args.evaluate_reused_test:
        evaluate_saved_test(args)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out/'locked_selected_model.joblib').exists():
        raise FileExistsError('A selected model already exists in this directory. '
                              'Do not replace the frozen model; choose a new --out for exploratory runs.')
    print('Using:', args.base)
    print('Quick:', args.quick, '| iterations/family/search:', 2 if args.quick else args.iterations)
    X,y,dataset=load_dataset(args.base)
    X_dev, X_test, y_dev, y_test = split_development(X,y)
    dev_counts = {str(k):int(v) for k,v in y_dev.value_counts().items()}
    test_counts = {str(k):int(v) for k,v in y_test.value_counts().items()}
    print('Dataset:', dataset, '| dev:',dev_counts,'| test excluded:',test_counts)
    json_save(args.out/'dataset_info.json', {**dataset,'development_counts':dev_counts,'excluded_test_counts':test_counts})
    json_save(args.out/'environment.json', {
        'python':sys.version.split()[0], 'sklearn':sklearn.__version__,
        'imblearn':imblearn.__version__, 'seed': SEED,
        'n_iterations_per_family':2 if args.quick else args.iterations,
        'outer_folds':2 if args.quick else 5,
        'inner_folds':2 if args.quick else 3,
        'final_tuning_folds':2 if args.quick else 5,
        'test_evaluated_in_normal_analysis': False,
    })

    outer_folds=2 if args.quick else 5
    inner_folds=2 if args.quick else 3
    n_iter=2 if args.quick else args.iterations
    outer = StratifiedKFold(n_splits=outer_folds,shuffle=True,random_state=SEED+10)
    outer_rows=[]
    inner_rows=[]
    outer_predictions=np.empty(len(y_dev),dtype=object)
    outer_scores=np.empty(len(y_dev),dtype=float)
    all_count=np.zeros(len(y_dev),dtype=int)
    print('\nNESTED CV: tuning sampler AND RF parameters on inner folds')
    for fold,(train_idx,val_idx) in enumerate(outer.split(X_dev,y_dev),start=1):
        X_tr,y_tr=X_dev.iloc[train_idx],y_dev.iloc[train_idx]
        X_val,y_val=X_dev.iloc[val_idx],y_dev.iloc[val_idx]
        inner=StratifiedKFold(n_splits=inner_folds,shuffle=True,random_state=SEED+100+fold)
        fold_choices=[]
        print(f'\nOuter fold {fold}/{outer_folds}: training {len(y_tr)}, validation {len(y_val)}')
        for family in FAMILIES:
            print('  Tuning',family,flush=True)
            search=make_search(family,inner,n_iter,args.jobs,seed=SEED+fold)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                try:
                    search.fit(X_tr,y_tr)
                    item=cv_best_entry(search,family)
                    item['outer_fold']=fold
                    fold_choices.append((item,search))
                    inner_rows.append(item)
                    print(f"    inner BA {item['cv_balanced_accuracy']:.4f}; "
                          f"Yes recall {item['cv_yes_recall']:.4f}")
                except ValueError as exc:
                    print(f'    FAILED: {type(exc).__name__}: {str(exc)[:250]}')
                    inner_rows.append({'outer_fold':fold, 'family':family,
                                       'error':str(exc)[:500]})
                if caught:
                    nw=sum('FitFailedWarning' in str(type(z.message)) for z in caught)
                    if nw:print(f'    Note: {nw} fit-failure warning(s); valid configurations were retained.')
        if not fold_choices:
            raise RuntimeError(f'No viable tuned model in outer fold {fold}.')
        chosen_item=choose_family([pair[0] for pair in fold_choices])
        selected_search=next(s for entry,s in fold_choices if entry['family']==chosen_item['family'])
        fitted=selected_search.best_estimator_
        train_m,_,_=metrics(fitted,X_tr,y_tr)
        val_m,pred,prob=metrics(fitted,X_val,y_val)
        outer_predictions[val_idx]=pred
        outer_scores[val_idx]=prob
        all_count[val_idx]+=1
        record={'outer_fold':fold,'selected_family':chosen_item['family'],
                'selected_inner_balanced_accuracy':chosen_item['cv_balanced_accuracy'],
                'best_params_json':json.dumps(chosen_item['best_params'],sort_keys=True),
                'train_accuracy':train_m['accuracy'],
                'train_balanced_accuracy':train_m['balanced_accuracy']}
        for key in ['accuracy','balanced_accuracy','yes_recall','yes_precision','yes_f1','roc_auc']:
            record['outer_'+key]=val_m[key]
        record['outer_confusion_matrix']=str(val_m['cm_actual_No_Yes__predicted_No_Yes'])
        outer_rows.append(record)
        print(f"  CHOSEN {chosen_item['family']}, "
              f"train accuracy {train_m['accuracy']:.3f}, "
              f"outer validation accuracy {val_m['accuracy']:.3f}, "
              f"balanced accuracy {val_m['balanced_accuracy']:.3f}, "
              f"Yes recall {val_m['yes_recall']:.3f}")

    if not np.all(all_count==1):
        raise RuntimeError('Nested CV outer validation does not cover each development participant exactly once.')
    pd.DataFrame(outer_rows).to_csv(args.out/'nested_outer_fivefold_metrics.csv',index=False)
    pd.DataFrame(inner_rows).to_csv(args.out/'nested_fold_tuning_choices.csv',index=False)
    outer_summary=summarize_outer_results(outer_rows)
    pooled_m={
        'accuracy': float(accuracy_score(y_dev,outer_predictions)),
        'balanced_accuracy': float(balanced_accuracy_score(y_dev,outer_predictions)),
        'yes_recall': float(recall_score(y_dev,outer_predictions,pos_label='Yes',zero_division=0)),
        'roc_auc': float(roc_auc_score((y_dev.to_numpy()=='Yes').astype(int),outer_scores)),
        'confusion_matrix_No_Yes': confusion_matrix(y_dev,outer_predictions,labels=['No','Yes']).tolist(),
    }
    json_save(args.out/'nested_outer_summary.json', {'mean_fold_metrics':outer_summary,
                                                       'pooled_outer_oof':pooled_m})
    pd.DataFrame({'actual_label':y_dev.to_numpy(),
                  'predicted_label':outer_predictions,
                  'probability_yes':outer_scores}).to_csv(
                  args.out/'nested_outer_predictions_no_identifiers.csv',index=False)

    print('\nFULL DEVELOPMENT TUNING: five-fold inner CV to lock final model')
    final_cv=StratifiedKFold(n_splits=2 if args.quick else 5,
                            shuffle=True,random_state=SEED+1000)
    full_options=[]
    trained_searches={}
    full_grid=[]
    for family in FAMILIES:
        print('  Tuning', family,flush=True)
        search=make_search(family,final_cv,n_iter,args.jobs,seed=SEED+999)
        try:
            search.fit(X_dev,y_dev)
            best=cv_best_entry(search,family)
            full_options.append(best)
            trained_searches[family]=search
            grid=pd.DataFrame(search.cv_results_)
            wanted=['params','mean_test_balanced_accuracy','std_test_balanced_accuracy',
                    'mean_train_accuracy','mean_test_accuracy','mean_test_yes_recall',
                    'mean_test_roc_auc','rank_test_balanced_accuracy']
            grid=grid[wanted].copy()
            grid['family']=family
            grid['params']=grid['params'].map(lambda v:json.dumps(v,sort_keys=True))
            full_grid.append(grid)
            print(f"    best BA {best['cv_balanced_accuracy']:.4f}, "
                  f"Yes recall {best['cv_yes_recall']:.4f}, params {best['best_params']}")
        except ValueError as exc:
            print('    FAILED:',str(exc)[:400])
    if not full_options:
        raise RuntimeError('All four full-development tuning families failed.')
    if full_grid:
        pd.concat(full_grid,ignore_index=True).to_csv(args.out/'all_hyperparameter_trials.csv',index=False)
    pd.DataFrame([{k:v for k,v in o.items() if k!='best_params'} | {
                    'best_params_json':json.dumps(o['best_params'],sort_keys=True)}
                  for o in full_options]).to_csv(args.out/'four_approaches_best_parameters.csv',index=False)

    selected=choose_family(full_options)
    final_model=trained_searches[selected['family']].best_estimator_
    tr_m,_,_=metrics(final_model,X_dev,y_dev)
    print('\nFINAL LOCKED SELECTION:',selected['family'])
    print('Best parameters:',selected['best_params'])
    print('Final development training metrics:',tr_m)
    print('Nested outer summary:',outer_summary)
    json_save(args.out/'full_development_selection.json', {
        'selection_rule':'highest five-fold development balanced accuracy; tie: Yes recall, AUC, family order',
        'selected':selected,
        'four_candidates':full_options,
        'training_original_distribution':tr_m,
        'nested_outer_summary':outer_summary,
        'nested_outer_pooled':pooled_m,
        'test_not_used_for_selection': True,
        'historically_reused_test': True,
    })
    if not args.quick:
        joblib.dump({
            'model':final_model,'family':selected['family'],'selected_params':selected['best_params'],
            'dataset':dataset,'n_dev':len(y_dev),'quick_run':False,
            'outer_summary':outer_summary,'full_choice':selected,
            'full_candidates':full_options,'dev_counts':dev_counts,
            'test_counts':test_counts,'training_metrics':tr_m,
        },args.out/'locked_selected_model.joblib',compress=3)
    build_report(args.out,dataset,dev_counts,test_counts,outer_summary,selected,
                 full_options,tr_m,quick=args.quick)
    print('\nSAVED RESULTS:',args.out.resolve())
    print('NEXT: inspect HW4_results_for_report.md and CSVs.')
    if not args.quick:
        print('ONLY after selection is frozen, optionally run --evaluate-reused-test ONCE.')
        print('Keep test limitations explicit in the HW4 revision.')


if __name__=='__main__':
    main()
