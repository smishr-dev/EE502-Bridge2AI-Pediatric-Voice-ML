#!/usr/bin/env python3
"""HW4 follow-up: a genuinely new ML classifier (SVM), requested by professor.

Dataset: Bridge2AI-Voice Pediatric v1.1.0, task picture-14,
         label peds_mc_a_therapy, 131 PRECOMPUTED acoustic features.

Keeps the same 80/20 participant-disjoint split as HW4, seed 42.
Within 210 development participants: nested 5 outer folds x 3 inner folds;
searches linear/RBF SVC, C/gamma, class weighting. Full development
5-fold CV selects final SVM before any test evaluation.

IMPORTANT:
- The 53-child holdout was ALREADY VIEWED for earlier RF models.
- Do not use it to choose SVM hyperparameters, kernel, or decision threshold.
- No extra SMOTE is necessary here: SVM is the new model family, and
  class_weight is tuned to address imbalance without synthetic examples.
- ROC-AUC comes from SVM decision FUNCTION, not calibrated probabilities.
- The test evaluation is separate, once, after SVM is locked.

Usage:
    python3 HW4_SVM_Additional_Model.py --quick     # smoke-test (NOT reportable)
    python3 HW4_SVM_Additional_Model.py             # actual nested/full CV
    python3 HW4_SVM_Additional_Model.py --evaluate-reused-test  # once; no retuning
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             make_scorer)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE = Path(__file__).resolve().parents[1] / 'data' / 'b2ai-voice-pediatric' / '1.1.0'
SEED = 42
LABEL = 'peds_mc_a_therapy'
NON_FEATURES = {'participant_id', 'session_id', 'task_name', 'transcription'}
SCORING = {
    'balanced_accuracy': 'balanced_accuracy',
    'accuracy': 'accuracy',
    'yes_recall': make_scorer(recall_score, pos_label='Yes', zero_division=0),
    'yes_f1': make_scorer(f1_score, pos_label='Yes', zero_division=0),
    'roc_auc': 'roc_auc',
}


def write_json(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str) + '\n', encoding='utf-8')


def load_dataset(base: Path):
    feat_path = base / 'features/static_features.tsv'
    label_path = base / 'phenotype/pediatric/pediatric_medical_conditions.tsv'
    if not feat_path.is_file() or not label_path.is_file():
        raise FileNotFoundError(f'Dataset files not found:\n{feat_path}\n{label_path}')
    features = pd.read_csv(feat_path, sep='\t')
    medical = pd.read_csv(label_path, sep='\t')
    data = features.loc[features.task_name.eq('picture-14')].copy()
    valid = medical.loc[medical[LABEL].isin(['No', 'Yes'])].copy()
    valid = (valid.sort_values(['participant_id', 'peds_mc_completed_at'], na_position='last')
                  .drop_duplicates('participant_id', keep='first'))
    joined = data.merge(valid, on='participant_id', how='inner')
    if joined.empty or joined.participant_id.duplicated().any():
        raise ValueError('No matched rows or repeated participants. Investigate before CV.')
    cols = [col for col in features.columns if col not in NON_FEATURES]
    X = joined[cols].apply(pd.to_numeric, errors='raise').replace([np.inf, -np.inf], np.nan)
    y = joined[LABEL].copy()
    if set(y.unique()) != {'No', 'Yes'}:
        raise ValueError('Expected No/Yes target labels.')
    metadata = {
        'participants': int(len(X)),
        'features': int(X.shape[1]),
        'labels': {str(k): int(v) for k,v in y.value_counts().items()},
        'task': 'picture-14', 'outcome': LABEL,
    }
    if metadata['participants'] != 263 or metadata['features'] != 131:
        raise ValueError(f'Dataset differs from earlier HW4: {metadata}. STOP and investigate.')
    return X, y, metadata


def split_existing(X, y):
    return train_test_split(X,y,test_size=.20,stratify=y,random_state=SEED)


def data_fingerprint(X, y):
    # Hash of original feature and label values, used solely for guard against
    # accidentally evaluating the frozen model on a changed dataset.
    h = hashlib.sha256()
    for frame in (X, y):
        h.update(pd.util.hash_pandas_object(frame, index=False).values.tobytes())
    return h.hexdigest()


def param_grid(quick=False):
    cs = [0.1, 1.0] if quick else [0.01, 0.1, 1.0, 10.0]
    weights = [None, 'balanced']
    gammas = ['scale'] if quick else ['scale', 0.01, 0.1]
    return [
        {'model__kernel':['linear'], 'model__C':cs, 'model__class_weight':weights},
        {'model__kernel':['rbf'], 'model__C':cs, 'model__gamma':gammas,
         'model__class_weight':weights},
    ]


def choose_best_cv_index(cv_results):
    # EXACT tie-breaking: mean BA, then mean Yes recall, then mean ROC-AUC.
    # The built-in model ranking is not used for the tie-break.
    ba = np.nan_to_num(cv_results['mean_test_balanced_accuracy'],nan=-1)
    recall = np.nan_to_num(cv_results['mean_test_yes_recall'],nan=-1)
    auc = np.nan_to_num(cv_results['mean_test_roc_auc'],nan=-1)
    return int(sorted(range(len(ba)), key=lambda i: (-ba[i],-recall[i],-auc[i],i))[0])


def new_search(cv, jobs, quick=False):
    pipe = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('scale', StandardScaler()),
        ('model', SVC(cache_size=256)),
    ])
    return GridSearchCV(pipe,param_grid(quick),scoring=SCORING,
                        refit=choose_best_cv_index,cv=cv,n_jobs=jobs,
                        return_train_score=True,error_score='raise')


def metric_bundle(model, X, y):
    predictions = model.predict(X)
    scores = np.asarray(model.decision_function(X), dtype=float)
    if list(model.classes_) != ['No','Yes']:
        raise ValueError(f'SVM class ordering changed: {list(model.classes_)}')
    result = {
        'accuracy': float(accuracy_score(y,predictions)),
        'balanced_accuracy': float(balanced_accuracy_score(y,predictions)),
        'yes_recall': float(recall_score(y,predictions,pos_label='Yes',zero_division=0)),
        'yes_precision': float(precision_score(y,predictions,pos_label='Yes',zero_division=0)),
        'yes_f1': float(f1_score(y,predictions,pos_label='Yes',zero_division=0)),
        'roc_auc': float(roc_auc_score((y.to_numpy() == 'Yes').astype(int),scores)),
        'confusion_matrix_No_Yes': confusion_matrix(y,predictions,labels=['No','Yes']).tolist(),
    }
    return result,predictions,scores


def fold_stats(rows):
    names = ['train_accuracy','train_balanced_accuracy','accuracy','balanced_accuracy',
             'yes_recall','yes_precision','yes_f1','roc_auc']
    result = {}
    for name in names:
        v = np.array([row[name] for row in rows],dtype=float)
        result[name+'_mean']=float(np.mean(v))
        result[name+'_std']=float(np.std(v))  # population convention, n=5
    return result


def tex_escape(value):
    value = str(value)
    return value.replace('_',r'\_')


def make_report(out, summary, full_choice, train, test=None):
    mean=summary['outer_fold_means']
    pooled=summary['pooled_oof']
    def p(v):return f'{v*100:.2f}\\%'
    def fmt(v):return f'{v:.4f}'
    selected=full_choice['best_params']
    lines=[
        '# Additional HW4 classifier: Support Vector Machine (SVM)',
        '',
        '- Dataset: same 263 children, picture-14, 131 features; development 210, reused holdout 53.',
        '- Method: median imputation -> standard scaling -> SVC, all fitted inside training folds.',
        '- Two SVC kernels: linear and radial-basis-function (RBF).',
        '- Tuned C = [0.01, 0.1, 1, 10], class_weight = [None, balanced];',
        '  for RBF, gamma = [scale, 0.01, 0.1], 32 grid configurations.',
        '- Nested outer 5-fold, inner 3-fold CV; final tuning 5-fold CV.',
        '- Model selection: highest balanced accuracy, then Yes recall, then ROC-AUC.',
        '- Scores for ROC-AUC are SVM decision scores (not probabilities).',
        '- Predictions are made with the default SVM decision boundary (decision score 0).',
        '- The reused 53-child test is excluded from tuning and was already viewed with RF.',
        '',
        '## Full-development selected SVM',
        f'- Best tuning CV balanced accuracy: {full_choice["best_cv_balanced_accuracy"]:.4f}',
        f'- Best tuning CV Yes recall: {full_choice["best_cv_yes_recall"]:.4f}',
        f'- Best tuning CV ROC-AUC: {full_choice["best_cv_roc_auc"]:.4f}',
        f'- Best parameters: `{selected}`',
        '',
        '## Nested evaluation (mean of 5 outer folds)',
        '| Metric | Training (mean) | Held-out nested CV (mean) |',
        '|---|---:|---:|',
        f'| Accuracy | {mean["train_accuracy_mean"]:.4f} | {mean["accuracy_mean"]:.4f} |',
        f'| Balanced accuracy | {mean["train_balanced_accuracy_mean"]:.4f} | {mean["balanced_accuracy_mean"]:.4f} |',
        f'| Yes recall | — | {mean["yes_recall_mean"]:.4f} |',
        f'| ROC-AUC | — | {mean["roc_auc_mean"]:.4f} |',
        '',
        '## Pooled out-of-fold (210 development children)',
        f'- Confusion matrix (actual/predicted No,Yes): `{pooled["confusion_matrix_No_Yes"]}`',
        f'- Accuracy {pooled["accuracy"]:.4f}; balanced accuracy {pooled["balanced_accuracy"]:.4f};',
        f'  Yes recall {pooled["yes_recall"]:.4f}; ROC-AUC {pooled["roc_auc"]:.4f}.',
        f'- Final SVM training accuracy {train["accuracy"]:.4f}; balanced accuracy {train["balanced_accuracy"]:.4f}.',
        '',
    ]
    if test:
        lines += [
            '## Historically reused test, evaluated only after SVM selection was frozen',
            f'- Accuracy {test["accuracy"]:.4f}, balanced accuracy {test["balanced_accuracy"]:.4f},',
            f'  Yes recall {test["yes_recall"]:.4f}, ROC-AUC {test["roc_auc"]:.4f}.',
            f'- Confusion matrix: `{test["confusion_matrix_No_Yes"]}`',
            '- This is a historically reused test partition previously examined by earlier RF models,',
            '  and cannot establish independent generalization.',
        ]
    else:
        lines += ['## Historically reused test',
                  '- NOT YET SCORED BY THIS SVM. Run --evaluate-reused-test only after full model is locked.']
    (out/'SVM_results_for_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

    # Insert-ready LaTeX section. Existing paper already loads booktabs.
    latex=[
        '% ADD AFTER Section IV-D and BEFORE Discussion and Limitations.',
        r'\subsection{Additional Support Vector Machine Experiment}',
        r'To evaluate a second classifier beyond Random Forest, a support vector machine (SVM) was trained on the same 131 acoustic features and the same 210-person development partition. Median imputation and $z$-score standardization were fitted exclusively on each training fold. Linear and radial-basis-function (RBF) SVM kernels were compared by grid search across $C\in\{0.01,0.1,1,10\}$ and class weights (none versus balanced); RBF models additionally used $\gamma\in\{\mathrm{scale},0.01,0.1\}$, for 32 combinations. Nested stratified five-fold cross-validation (three inner folds per outer split) assessed the entire SVM tuning procedure; a separate five-fold search on all development children selected the final SVM. Balanced accuracy was the primary selection criterion, followed by Yes-class recall and ROC--AUC. ROC--AUC used uncalibrated SVM decision scores; predictions used the default zero decision boundary.',
        '',
        r'\begin{table}[t]',
        r'\centering',
        r'\caption{Additional SVM: Training, Nested Cross-Validation and Historically Reused Test}',
        r'\label{tab:svm_results}',
        r'\footnotesize',
        r'\begin{tabular}{lccc}',
        r'\toprule',
        r'Metric & Final train & Outer CV mean & Reused test \\',
        r'\midrule',
        'Accuracy & '+p(train['accuracy'])+' & '+p(mean['accuracy_mean'])+' & '+(p(test['accuracy']) if test else r'--')+r' \\',
        'Balanced accuracy & '+p(train['balanced_accuracy'])+' & '+p(mean['balanced_accuracy_mean'])+' & '+(p(test['balanced_accuracy']) if test else r'--')+r' \\',
        'Yes recall & '+p(train['yes_recall'])+' & '+p(mean['yes_recall_mean'])+' & '+(p(test['yes_recall']) if test else r'--')+r' \\',
        'ROC--AUC & '+fmt(train['roc_auc'])+' & '+fmt(mean['roc_auc_mean'])+' & '+(fmt(test['roc_auc']) if test else r'--')+r' \\',
        r'\bottomrule',
        r'\end{tabular}',
        r'\end{table}',
        '',
        'The best development-only SVM used '+tex_escape(selected.get('model__kernel','?'))+' kernel, '
          +'$C='+str(selected.get('model__C','?'))+'$, and class weight '
          +tex_escape(selected.get('model__class_weight','None'))
          +('. RBF $\\gamma='+str(selected.get('model__gamma'))+'$.' if 'model__gamma' in selected else '.')
          +' The final five-fold tuning balanced accuracy was '+p(full_choice['best_cv_balanced_accuracy'])
          +'. On pooled outer-fold predictions, the confusion matrix (actual No/Yes rows, predicted No/Yes columns) was '
          +r'$\bigl[\begin{smallmatrix}'
          +str(pooled['confusion_matrix_No_Yes'][0][0])+'&'+str(pooled['confusion_matrix_No_Yes'][0][1])+r'\\'
          +str(pooled['confusion_matrix_No_Yes'][1][0])+'&'+str(pooled['confusion_matrix_No_Yes'][1][1])
          +r'\end{smallmatrix}\bigr]$, with balanced accuracy '+p(pooled['balanced_accuracy'])+'.',
    ]
    if test:
        latex += [
            'The locked SVM was evaluated once on the historically reused 53-child test partition '
            '(previously inspected with Random Forest configurations). It obtained balanced accuracy '
            +p(test['balanced_accuracy'])+', Yes recall '+p(test['yes_recall'])
            +', and ROC--AUC '+fmt(test['roc_auc'])+'. These test results are exploratory and were not used to select SVM parameters.',
        ]
    else:
        latex += ['% Reused test not evaluated yet. Do not claim test performance without running the locked SVM.']
    latex += [
        'The SVM results provide an additional classifier-family comparison. Interpretation should emphasize balanced accuracy and minority-class recall rather than ordinary accuracy alone; a difference between nested CV estimates is descriptive and does not by itself establish a statistically significant advantage.',
    ]
    (out/'SVM_insert_into_Overleaf.tex').write_text('\n\n'.join(latex)+'\n',encoding='utf-8')


def evaluate_test(args):
    out = args.out or Path('hw4_svm_full')
    lock_path=out/'locked_svm_model.joblib'
    test_path=out/'svm_reused_test_metrics.json'
    if test_path.exists():
        raise FileExistsError('Existing test result detected: '+str(test_path)+' . Do NOT rerun or tune on this test.')
    if not lock_path.is_file():
        raise FileNotFoundError('Full SVM lock not found. Run without flags first: '+str(lock_path))
    saved=joblib.load(lock_path)
    if saved.get('quick_run'):
        raise ValueError('Quick smoke test cannot be used for holdout evaluation.')
    X,y,meta=load_dataset(args.base)
    if data_fingerprint(X,y)!=saved['dataset_hash']:
        raise ValueError('Dataset is not identical to frozen SVM training data. STOP.')
    X_dev,X_test,y_dev,y_test=split_existing(X,y)
    if len(X_dev)!=210 or len(X_test)!=53 or y_test.value_counts().to_dict() != {'No':39,'Yes':14}:
        raise ValueError('HW4 split changed. STOP.')
    model=saved['model']
    result,pred,scores=metric_bundle(model,X_test,y_test)
    result['disclosure']='Historically reused 53-child holdout; already inspected with earlier RF models. New SVM selected using development participants only.'
    write_json(test_path,result)
    pd.DataFrame({'actual_label':y_test.to_numpy(),'predicted_label':pred,
                  'svm_decision_score_yes':scores}).to_csv(out/'svm_test_predictions_no_ids.csv',index=False)
    make_report(out,saved['summary'],saved['full_choice'],saved['train_metrics'],result)
    print('\nHISTORICALLY REUSED TEST (SVM locked before evaluation)')
    print(json.dumps(result,indent=2))
    print('Updated:',out/'SVM_results_for_report.md')
    print('Updated:',out/'SVM_insert_into_Overleaf.tex')


def train(args):
    quick=args.quick
    out=args.out or Path('hw4_svm_quick' if quick else 'hw4_svm_full')
    out.mkdir(parents=True,exist_ok=True)
    lock_path=out/'locked_svm_model.joblib'
    if lock_path.exists():
        raise FileExistsError('Frozen SVM already exists; not overwriting: '+str(lock_path))
    X,y,meta=load_dataset(args.base)
    X_dev,X_test,y_dev,y_test=split_existing(X,y)
    if len(X_dev)!=210 or len(X_test)!=53:
        raise ValueError('Partition differs from existing HW4. STOP.')
    print('Dataset:',meta)
    print('Development class counts:',y_dev.value_counts().to_dict(),'; holdout excluded:',y_test.value_counts().to_dict())
    outer_n=2 if quick else 5
    inner_n=2 if quick else 3
    final_n=2 if quick else 5
    outer=StratifiedKFold(n_splits=outer_n,shuffle=True,random_state=SEED+10)
    fold_rows=[]
    all_predictions=np.empty(len(y_dev),dtype=object)
    all_scores=np.empty(len(y_dev),dtype=float)
    all_seen=np.zeros(len(y_dev),dtype=int)
    print(f'\nNESTED SVM CV: {outer_n} outer folds x {inner_n} inner folds; ' +
          f'{sum(len(g["model__C"])*len(g["model__class_weight"])*len(g.get("model__gamma",[None])) for g in param_grid(quick))} hyperparameter settings')
    for fold,(tr,va) in enumerate(outer.split(X_dev,y_dev),start=1):
        inner=StratifiedKFold(n_splits=inner_n,shuffle=True,random_state=SEED+100+fold)
        search=new_search(inner,args.jobs,quick)
        search.fit(X_dev.iloc[tr],y_dev.iloc[tr])
        best=search.best_estimator_
        train_m,_,_=metric_bundle(best,X_dev.iloc[tr],y_dev.iloc[tr])
        val_m,preds,score=metric_bundle(best,X_dev.iloc[va],y_dev.iloc[va])
        all_predictions[va]=preds
        all_scores[va]=score
        all_seen[va]+=1
        cvres=search.cv_results_
        j=search.best_index_
        row={
            'outer_fold':fold,
            'inner_cv_balanced_accuracy':float(cvres['mean_test_balanced_accuracy'][j]),
            'inner_cv_yes_recall':float(cvres['mean_test_yes_recall'][j]),
            'params_json':json.dumps(search.best_params_,sort_keys=True),
            'train_accuracy':train_m['accuracy'],
            'train_balanced_accuracy':train_m['balanced_accuracy'],
        }
        for k in ['accuracy','balanced_accuracy','yes_recall','yes_precision','yes_f1','roc_auc']:
            row[k]=val_m[k]
        row['confusion_matrix_No_Yes']=str(val_m['confusion_matrix_No_Yes'])
        fold_rows.append(row)
        print(f'Outer {fold}/{outer_n}: {search.best_params_}; '
              f'train acc={train_m["accuracy"]:.4f}; held-out BA={val_m["balanced_accuracy"]:.4f}; '
              f'Yes recall={val_m["yes_recall"]:.4f}; AUC={val_m["roc_auc"]:.4f}',flush=True)
    if not np.all(all_seen==1):
        raise ValueError('OOF validation coverage error.')
    means=fold_stats(fold_rows)
    pooled={
        'accuracy':float(accuracy_score(y_dev,all_predictions)),
        'balanced_accuracy':float(balanced_accuracy_score(y_dev,all_predictions)),
        'yes_recall':float(recall_score(y_dev,all_predictions,pos_label='Yes',zero_division=0)),
        'roc_auc':float(roc_auc_score((y_dev.to_numpy()=='Yes').astype(int),all_scores)),
        'confusion_matrix_No_Yes':confusion_matrix(y_dev,all_predictions,labels=['No','Yes']).tolist(),
    }
    pd.DataFrame(fold_rows).to_csv(out/'svm_nested_outer_fold_metrics.csv',index=False)
    pd.DataFrame({'actual_label':y_dev.to_numpy(),'predicted_label':all_predictions,
                  'svm_decision_score_yes':all_scores}).to_csv(out/'svm_outer_predictions_no_ids.csv',index=False)
    summary={'outer_fold_means':means,'pooled_oof':pooled,'outer_folds':outer_n,'inner_folds':inner_n}
    write_json(out/'svm_nested_cv_summary.json',summary)
    print('\nSVM NESTED OUTER SUMMARY:')
    print(json.dumps(summary,indent=2))

    print('\nFINAL DEVELOPMENT SVM SEARCH: '+str(final_n)+' stratified folds')
    final_cv=StratifiedKFold(n_splits=final_n,shuffle=True,random_state=SEED+1000)
    search=new_search(final_cv,args.jobs,quick)
    search.fit(X_dev,y_dev)
    cvres=search.cv_results_
    j=search.best_index_
    choice={
        'best_params':search.best_params_,
        'best_cv_balanced_accuracy':float(cvres['mean_test_balanced_accuracy'][j]),
        'best_cv_yes_recall':float(cvres['mean_test_yes_recall'][j]),
        'best_cv_roc_auc':float(cvres['mean_test_roc_auc'][j]),
        'n_candidates':int(len(cvres['params'])),
        'final_tuning_folds':final_n,
        'selection_rule':'BA descending; then Yes recall; then ROC-AUC; then candidate grid order',
    }
    cv_table=pd.DataFrame({
        'parameters':[json.dumps(p,sort_keys=True) for p in cvres['params']],
        'mean_cv_balanced_accuracy':cvres['mean_test_balanced_accuracy'],
        'sd_cv_balanced_accuracy':cvres['std_test_balanced_accuracy'],
        'mean_cv_yes_recall':cvres['mean_test_yes_recall'],
        'mean_cv_roc_auc':cvres['mean_test_roc_auc'],
        'mean_cv_accuracy':cvres['mean_test_accuracy'],
    })
    cv_table.to_csv(out/'svm_final_grid_search.csv',index=False)
    model=search.best_estimator_
    train_m,_,_=metric_bundle(model,X_dev,y_dev)
    write_json(out/'svm_final_selection.json',{'selected':choice,'training':train_m,
                                                 'test_previously_inspected_with_rf':True})
    write_json(out/'svm_environment.json',{'python':sys.version.split()[0],
                                            'scikit_learn':sklearn.__version__,
                                            'seed':SEED,'quick_run':quick,
                                            'outer_folds':outer_n,'inner_folds':inner_n,
                                            'final_folds':final_n})
    if not quick:
        joblib.dump({'model':model,'quick_run':False,'dataset_hash':data_fingerprint(X,y),
                     'summary':summary,'full_choice':choice,'train_metrics':train_m,
                     'dataset_metadata':meta},lock_path,compress=3)
    make_report(out,summary,choice,train_m,test=None)
    print('\nFINAL SELECTED SVM:',choice)
    print('SVM TRAIN ACCURACY:',train_m['accuracy'],'; BALANCED ACCURACY:',train_m['balanced_accuracy'])
    print('SAVED:',out.resolve())
    print('NEXT: after model is frozen, use --evaluate-reused-test ONCE, no tuning afterward.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=BASE)
    parser.add_argument('--out',type=Path,default=None)
    parser.add_argument('--jobs',type=int,default=1)
    parser.add_argument('--quick',action='store_true',help='FAST SMOKE TEST ONLY, not reportable')
    parser.add_argument('--evaluate-reused-test',action='store_true',help='Locked SVM; historically reused 53-child partition; once')
    args=parser.parse_args()
    if args.quick and args.evaluate_reused_test:
        parser.error('Cannot combine --quick with --evaluate-reused-test.')
    if args.evaluate_reused_test:
        evaluate_test(args)
    else:
        train(args)


if __name__=='__main__':
    main()
