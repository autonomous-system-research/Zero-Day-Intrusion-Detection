"""Controlled component ablations for IEEE TCE revision.
Run after the original notebook's Cell 11 (train_df, test_df,
select_top_features, build_preprocessor). No previous models are needed.
Preserve original split, classifier settings, conformal rule and official test.
"""
import gc
import json
import os
import platform
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import lightgbm
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score

ABL_SEED = 42
ABL_ALPHA = 0.05
ABL_MI_N = 200_000
ABL_TREES = 300
ABL_HOLDOUTS = ('DDoS', 'DoS', 'MQTT', 'Recon', 'Spoofing')
ABL_CLASSES = ('Benign', *ABL_HOLDOUTS)
# One identical schema-based list, chosen without computing a ranking on
# any attack-family data. Do NOT substitute the six-class MI list: that
# would use the held-out class in feature selection.
ABL_FIXED = ['IAT', 'Duration', 'Rate', 'Srate', 'Drate', 'Header_Length',
             'Protocol Type', 'Tot size', 'Tot sum', 'Min', 'Max', 'AVG',
             'Std', 'syn_count', 'rst_count']
ABL_OUT = Path('/content/iomt_component_ablation')


def abl_split(y, held):
    ids = np.flatnonzero(y != held)
    fit, cal = train_test_split(ids, test_size=0.20, random_state=ABL_SEED,
                                stratify=y[ids])
    return fit, cal


def abl_subset(ids, y, budget):
    if len(ids) == budget:
        return np.arange(len(ids))
    # Positions within the parent subset; nested and stratified.
    keep, _ = train_test_split(np.arange(len(ids)), train_size=budget,
                               random_state=ABL_SEED, stratify=y[ids])
    return np.sort(keep)


def abl_pvalues(prob, scores):
    p = np.empty(prob.shape, dtype=np.float32)
    for j, s in enumerate(scores):
        pos = np.searchsorted(s, 1.0 - prob[:, j], side='left')
        p[:, j] = (1.0 + len(s) - pos) / (len(s) + 1.0)
    return p


def abl_matched_recall(score, unknown, target):
    # Retrospective equal-expected-known-rejection diagnostic ONLY.
    # No diagnostic threshold is used for the fixed-alpha predictions.
    known = score[~unknown]
    novel = score[unknown]
    n = len(known)
    if target == 0:
        t, q = known.max(), 0.0
    elif target == n:
        t, q = known.min(), 1.0
    else:
        t = np.partition(known, n-target)[n-target]
        q = (target - np.count_nonzero(known > t)) / np.count_nonzero(known == t)
    assert 0 <= q <= 1
    expected = np.mean(known > t) + q * np.mean(known == t)
    assert np.isclose(expected, target/n)
    return float(np.mean(novel > t) + q * np.mean(novel == t))


def abl_metrics(held, variant, features, weight_mode, weights, y_fit, y_cal,
                y_test, classes, p_cal, p_test, ref_rejected, fit_n_full,
                cal_n_full):
    # p_cal and p_test here are model probabilities, not conformal p-values.
    mapping = {c: j for j,c in enumerate(classes)}
    k = len(classes)
    cal_ids = pd.Series(y_cal).map(mapping).to_numpy(dtype=int)
    test_ids = pd.Series(y_test).map(mapping).fillna(k).to_numpy(dtype=int)
    unk = test_ids == k
    known = ~unk
    assert np.array_equal(unk, y_test == held)
    true_scores = 1.0 - p_cal[np.arange(len(y_cal)), cal_ids]
    scores = [np.sort(true_scores[cal_ids == j]) for j in range(k)]
    assert all(len(s) > 0 for s in scores)
    p = abl_pvalues(p_test, scores)
    accepted = p > ABL_ALPHA
    sizes = accepted.sum(axis=1)
    rejected = sizes == 0
    pred = np.argmax(np.where(accepted, p_test, -1.0), axis=1)
    pred[rejected] = k
    coverage = accepted[np.flatnonzero(known), test_ids[known]]
    novelty = 1.0 - p.max(axis=1)
    raw_novelty = 1.0 - p_test.max(axis=1)
    raw_pred = p_test.argmax(axis=1)
    n_rej = int(rejected[known].sum())
    if ref_rejected is None:
        ref_rejected = n_rej
    row = dict(held_out=held, variant=variant, feature_count=len(features),
               features=json.dumps(features), weight_mode=weight_mode,
               fit_n=len(y_fit), calibration_n=len(y_cal), test_n=len(y_test),
               full_fit_n=fit_n_full, full_calibration_n=cal_n_full,
               open_accuracy=float(np.mean(pred == test_ids)),
               open_macro_f1=f1_score(test_ids,pred,labels=np.arange(k+1),average='macro',zero_division=0),
               known_macro_f1=f1_score(test_ids[known],pred[known],labels=np.arange(k),average='macro',zero_division=0),
               known_argmax_macro_f1=f1_score(test_ids[known],raw_pred[known],labels=np.arange(k),average='macro',zero_division=0),
               unknown_recall=float(rejected[unk].mean()),
               unknown_precision=float(rejected[unk].sum()/rejected.sum()) if rejected.any() else np.nan,
               known_rejection=float(rejected[known].mean()),
               known_coverage=float(coverage.mean()),
               known_mean_set=float(sizes[known].mean()), unknown_mean_set=float(sizes[unk].mean()),
               ood_auroc=roc_auc_score(unk,novelty), ood_ap=average_precision_score(unk,novelty),
               confidence_auroc=roc_auc_score(unk,raw_novelty),
               confidence_ap=average_precision_score(unk,raw_novelty),
               unknown_prevalence=float(unk.mean()),
               reference_known_rejection=float(ref_rejected/known.sum()),
               matched_unknown_recall=abl_matched_recall(novelty,unk,ref_rejected))
    detail = []
    for c in ABL_CLASSES:
        mask = y_test == c
        j = mapping.get(c)
        detail.append(dict(held_out=held,variant=variant,traffic_class=c,
                           fit_n=int(np.sum(y_fit==c)),calibration_n=int(np.sum(y_cal==c)),
                           test_n=int(mask.sum()),weight=weights.get(c,np.nan),
                           coverage=float(accepted[mask,j].mean()) if j is not None else np.nan,
                           rejection=float(rejected[mask].mean()),
                           mean_set=float(sizes[mask].mean()),
                           final_label_recall=float(np.mean(pred[mask]==(k if j is None else j))),
                           argmax_label_recall=float(np.mean(raw_pred[mask]==j)) if j is not None else np.nan))
    assert row['known_rejection'] <= 1-row['known_coverage']+1e-10
    return row, detail, n_rej


def abl_run(train, test, out=ABL_OUT, make_zip=True):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    y = train['label'].to_numpy()
    yt = test['label'].to_numpy()
    columns = [c for c in train.columns if c != 'label']
    assert set(y)==set(yt)==set(ABL_CLASSES), 'Unexpected class labels'
    assert set(columns)==set(test.columns)-{'label'}
    assert len(columns)==45, f'Expected original 45 features, found {len(columns)}'
    assert set(ABL_FIXED) <= set(columns), 'Original feature names not found'
    splits = {h: abl_split(y,h) for h in ABL_HOLDOUTS}
    budget = min(len(f) for f,c in splits.values())
    cal_budget = min(len(c) for f,c in splits.values())
    meta = dict(seed=ABL_SEED, alpha=ABL_ALPHA, mi_sample_size=ABL_MI_N,
                n_estimators=ABL_TREES, fixed_features=ABL_FIXED,
                matched_fit_budget=budget, matched_calibration_budget=cal_budget,
                training_shape=list(train.shape), test_shape=list(test.shape),
                training_counts=train['label'].value_counts().to_dict(),
                test_counts=test['label'].value_counts().to_dict(),
                python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                sklearn=sklearn.__version__, lightgbm=lightgbm.__version__)
    metadata_path=out/'metadata.json'
    if metadata_path.exists():
        assert json.loads(metadata_path.read_text())==meta, 'Output folder belongs to a different run; remove or rename it.'
    else:
        metadata_path.write_text(json.dumps(meta,indent=2))
    print(f'Common fitting budget: {budget:,}; common calibration budget: {cal_budget:,}',flush=True)
    records, details = [], []
    # Checkpoints are completed hold-outs only. No test-driven model selection.
    for held in ABL_HOLDOUTS:
        checkpoint=out/f'{held}_checkpoint.json'
        if checkpoint.exists():
            saved=json.loads(checkpoint.read_text())
            records.extend(saved['results']); details.extend(saved['class_metrics'])
            print(f'{held}: loaded completed checkpoint',flush=True)
            continue
        print(f'\n===== {held} =====',flush=True)
        start=time.time()
        fit,cal=splits[held]
        assert len(np.intersect1d(fit,cal))==0
        assert held not in y[fit] and held not in y[cal]
        smallfit=fit[abl_subset(fit,y,budget)]
        smallcal=abl_subset(cal,y,cal_budget)
        # Rank ONCE using the original fit subset; all sweep sets are nested.
        rawfit=train.iloc[fit, train.columns.get_indexer(columns)]
        ranked,mi=select_top_features(rawfit,train['label'].iloc[fit],k=len(columns),sample_size=ABL_MI_N,seed=ABL_SEED)
        del rawfit
        assert len(ranked)==len(columns) and set(ranked)==set(columns)
        mi.to_csv(out/f'{held}_mi_ranking.csv',index=False)
        known=sorted(set(y[fit])); assert len(known)==5
        # Freeze full-fit balanced weights for the budget comparison. This
        # avoids changing the weight values when subsampling. In the full-fit
        # model sklearn's balanced policy is exactly these weights.
        frozen={c:len(fit)/(len(known)*np.sum(y[fit]==c)) for c in known}
        unit={c:1.0 for c in known}
        configs=[('reference_mi15',ranked[:15],fit,'balanced','balanced',frozen),
                 ('fixed15',ABL_FIXED,fit,'balanced','balanced',frozen),
                 ('fixed15_matched_fit',ABL_FIXED,smallfit,'frozen_full_fit_balanced',frozen,frozen),
                 ('fixed15_unweighted',ABL_FIXED,fit,'unweighted',None,unit)]
        configs += [(f'mi{k}',ranked[:k],fit,'balanced','balanced',frozen) for k in (5,10,30,len(columns))]
        local,local_detail=[],[]
        ref=None
        for variant,features,ids,mode,weight_arg,weights in configs:
            if variant=='fixed15_matched_fit' and len(fit)==budget:
                continue  # identical full and matched fitting subsets; reuse fixed15
            print(f'{variant}: fitting {len(ids):,} rows, {len(features)} features',flush=True)
            assert held not in y[ids] and set(y[ids])==set(known)
            # Select columns before converting; all preprocessing fitted solely
            # on this model's fitting rows, including the reduced-budget model.
            fdf=train.iloc[ids,train.columns.get_indexer(features)]
            prep=build_preprocessor(fdf)
            xf=np.asarray(prep.fit_transform(fdf),dtype=np.float32)
            del fdf
            model=LGBMClassifier(n_estimators=ABL_TREES,learning_rate=0.05,num_leaves=31,
                                 subsample=0.9,colsample_bytree=0.9,class_weight=weight_arg,
                                 n_jobs=-1,random_state=ABL_SEED,verbosity=-1)
            model.fit(xf,y[ids]); del xf
            classes=np.asarray(model.classes_)
            assert list(classes)==known
            xc=np.asarray(prep.transform(train.iloc[cal,train.columns.get_indexer(features)]),dtype=np.float32)
            pc=model.predict_proba(xc); del xc
            # Batch test preprocessing to keep the 45-feature sweep tractable.
            pt=np.empty((len(test),len(classes)),dtype=np.float64)
            for lo in range(0,len(test),200_000):
                hi=min(lo+200_000,len(test))
                xt=np.asarray(prep.transform(test.iloc[lo:hi,test.columns.get_indexer(features)]),dtype=np.float32)
                pt[lo:hi]=model.predict_proba(xt); del xt
            del model,prep
            assert np.isfinite(pc).all() and np.isfinite(pt).all()
            assert np.allclose(pc.sum(axis=1),1) and np.allclose(pt.sum(axis=1),1)
            row,det,nrej=abl_metrics(held,variant,features,mode,weights,y[ids],y[cal],yt,classes,pc,pt,ref,len(fit),len(cal))
            if ref is None:
                ref=nrej
            local.append(row);local_detail.extend(det)
            print(f"  Recall={row['unknown_recall']:.6f}, known rejection={row['known_rejection']:.6f}, AUROC={row['ood_auroc']:.6f}",flush=True)
            if variant=='fixed15' and len(fit)==budget:
                # Identical fitting data and weights: reuse the fitted model.
                local.append(dict(row,variant='fixed15_matched_fit',weight_mode='frozen_full_fit_balanced'))
                local_detail.extend(dict(d,variant='fixed15_matched_fit') for d in det)
            if variant=='fixed15_matched_fit' or (variant=='fixed15' and len(fit)==budget):
                # Calibration-only sensitivity: same fitted model, same test
                # probabilities, a nested stratified calibration subset. No retraining.
                row,det,_=abl_metrics(held,'fixed15_matched_fit_cal',features,'frozen_full_fit_balanced',weights,y[ids],y[cal][smallcal],yt,classes,pc[smallcal],pt,ref,len(fit),len(cal))
                local.append(row);local_detail.extend(det)
                print(f"  matched calibration: recall={row['unknown_recall']:.6f}, rejection={row['known_rejection']:.6f}",flush=True)
            del pc,pt
            gc.collect()
        tmp=checkpoint.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(results=local,class_metrics=local_detail)))
        tmp.replace(checkpoint)
        records.extend(local);details.extend(local_detail)
        pd.DataFrame(records).to_csv(out/'ablation_results.csv',index=False)
        pd.DataFrame(details).to_csv(out/'ablation_class_metrics.csv',index=False)
        print(f'{held}: completed in {(time.time()-start)/60:.1f} minutes',flush=True)
    df=pd.DataFrame(records)
    assert len(df)==9*len(ABL_HOLDOUTS) and not df.duplicated(['held_out','variant']).any()
    df.to_csv(out/'ablation_results.csv',index=False)
    pd.DataFrame(details).to_csv(out/'ablation_class_metrics.csv',index=False)
    print(df[['held_out','variant','fit_n','calibration_n','unknown_recall','known_rejection','ood_auroc','known_macro_f1','matched_unknown_recall']].to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    if make_zip:
        path=out.parent/(out.name+'.zip')
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(out.iterdir()):
                if f.suffix=='.csv' or f.name=='metadata.json':
                    z.write(f,f.name)
        print(f'\nUpload {path}',flush=True)
    return df


if __name__ == '__main__':
    for name in ('train_df','test_df','select_top_features','build_preprocessor'):
        if name not in globals():
            raise RuntimeError(f'Missing {name}. Run original notebook through Cell 11 and use %run -i.')
    ablation_df=abl_run(train_df,test_df)
