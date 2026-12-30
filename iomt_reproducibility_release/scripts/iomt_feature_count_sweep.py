"""Extend the previous component ablation for DDoS and DoS only.

Run original notebook through Cell 11, upload the previous results archive
(iomt_component_ablation.zip) and this script to /content, then:
    %run -i /content/iomt_feature_count_sweep.py

Reuses actual 5/10/15-feature results and saved training-only MI rankings.
Fits only 25- and 40-feature models (four new fits). No test tuning.
"""
import gc
import hashlib
import json
import platform
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import lightgbm
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score
import matplotlib.pyplot as plt

ABL_SEED = 42
ABL_ALPHA = 0.05
ABL_MI_N = 200_000
ABL_TREES = 300
ABL_CLASSES = ('Benign', 'DDoS', 'DoS', 'MQTT', 'Recon', 'Spoofing')
SWEEP_HOLDOUTS = ('DDoS', 'DoS')
SWEEP_COUNTS = (5, 10, 15, 25, 40)
SWEEP_OLD = Path('/content/iomt_component_ablation.zip')
SWEEP_OUT = Path('/content/iomt_feature_count_sweep')

# The following scoring functions are identical to the previous ablation.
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


def sweep_run(train, test, archive=SWEEP_OLD, out=SWEEP_OUT):
    archive, out = Path(archive), Path(out)
    if not archive.is_file():
        raise FileNotFoundError(f'Upload the previous component-ablation ZIP to {archive}')
    with zipfile.ZipFile(archive) as z:
        meta = json.loads(z.read('metadata.json'))
        old = pd.read_csv(z.open('ablation_results.csv'))
        old_detail = pd.read_csv(z.open('ablation_class_metrics.csv'))
        rankings = {h: pd.read_csv(z.open(f'{h}_mi_ranking.csv')) for h in SWEEP_HOLDOUTS}
    for key, expected in [('seed', ABL_SEED), ('alpha', ABL_ALPHA),
                          ('mi_sample_size', ABL_MI_N), ('n_estimators', ABL_TREES)]:
        assert meta[key] == expected, f'Previous configuration mismatch: {key}'
    assert list(train.shape) == meta['training_shape']
    assert list(test.shape) == meta['test_shape']
    assert train['label'].value_counts().to_dict() == meta['training_counts']
    assert test['label'].value_counts().to_dict() == meta['test_counts']
    cols = [c for c in train.columns if c != 'label']
    assert len(cols) == 45 and set(cols) == set(test.columns)-{'label'}
    assert train.columns.is_unique and test.columns.is_unique
    y, yt = train['label'].to_numpy(), test['label'].to_numpy()
    assert set(y) == set(yt) == set(ABL_CLASSES)
    versions = dict(python=platform.python_version(), numpy=np.__version__,
                    pandas=pd.__version__, sklearn=sklearn.__version__,
                    lightgbm=lightgbm.__version__)
    version_differences = {k: [meta.get(k), v] for k,v in versions.items() if meta.get(k)!=v}
    if version_differences:
        print('WARNING: Software versions differ from the earlier run:', version_differences,
              '\nUse the original environment for strict comparability.', flush=True)
    print('Use the same original notebook data, including identical row order. '
          'Earlier archives do not contain row IDs to independently verify this.', flush=True)
    out.mkdir(parents=True, exist_ok=True)
    rows, detail, split_info = [], [], {}
    for held in SWEEP_HOLDOUTS:
        known_ids = np.flatnonzero(y != held)
        fit, cal = train_test_split(known_ids, test_size=.20, random_state=ABL_SEED,
                                    stratify=y[known_ids])
        assert len(np.intersect1d(fit,cal))==0 and held not in y[fit] and held not in y[cal]
        known = sorted(set(y[fit]))
        assert len(known) == 5 and set(y[cal]) == set(known)
        ranked = rankings[held]['Feature'].tolist()
        assert len(ranked)==45 and len(set(ranked))==45 and set(ranked)==set(cols)
        rankings[held].to_csv(out/f'{held}_mi_ranking.csv',index=False)
        split_info[held] = dict(fit_n=len(fit),calibration_n=len(cal),
            fitting_index_sha256=hashlib.sha256(np.asarray(fit,dtype='<i8').tobytes()).hexdigest(),
            calibration_index_sha256=hashlib.sha256(np.asarray(cal,dtype='<i8').tobytes()).hexdigest())
        # Reuse only the adaptive MI configurations (not the schema-fixed 15).
        for k, variant in [(5,'mi5'),(10,'mi10'),(15,'reference_mi15')]:
            rr = old[(old.held_out==held)&(old.variant==variant)]
            assert len(rr)==1, f'Missing or duplicated prior result: {held}/{variant}'
            row = rr.iloc[0].to_dict()
            assert row['feature_count']==k and json.loads(row['features'])==ranked[:k]
            assert row['weight_mode']=='balanced'
            assert row['fit_n']==len(fit) and row['calibration_n']==len(cal) and row['test_n']==len(test)
            d = old_detail[(old_detail.held_out==held)&(old_detail.variant==variant)]
            assert len(d)==6 and set(d.traffic_class)==set(ABL_CLASSES)
            for _, r in d.iterrows():
                c = r.traffic_class
                assert r.fit_n==np.sum(y[fit]==c) and r.calibration_n==np.sum(y[cal]==c)
                assert r.test_n==np.sum(yt==c)
            rows.append(dict(row,source='previous_component_ablation'))
            detail.extend(dict(r,source='previous_component_ablation',feature_count=k)
                          for r in d.to_dict('records'))
            print(f'{held}, MI-{k}: reused earlier experiment',flush=True)
            if k==15:
                ref_rejected=int(round(row['known_rejection']*np.sum(yt!=held)))
        weights={c:len(fit)/(len(known)*np.sum(y[fit]==c)) for c in known}
        for k in (25,40):
            features=ranked[:k]
            print(f'{held}, MI-{k}: fitting {len(fit):,} observations',flush=True)
            fdf=train.iloc[fit,train.columns.get_indexer(features)]
            prep=build_preprocessor(fdf)
            xf=np.asarray(prep.fit_transform(fdf),dtype=np.float32)
            del fdf
            # Same model and hyperparameters as iomt_component_ablation.py.
            model=LGBMClassifier(n_estimators=ABL_TREES,learning_rate=.05,num_leaves=31,
                subsample=.9,colsample_bytree=.9,class_weight='balanced',
                n_jobs=-1,random_state=ABL_SEED,verbosity=-1)
            model.fit(xf,y[fit]); del xf
            classes=np.asarray(model.classes_)
            assert list(classes)==known
            xc=np.asarray(prep.transform(train.iloc[cal,train.columns.get_indexer(features)]),dtype=np.float32)
            pc=model.predict_proba(xc); del xc
            pt=np.empty((len(test),len(classes)),dtype=np.float64)
            for lo in range(0,len(test),200_000):
                hi=min(lo+200_000,len(test))
                xt=np.asarray(prep.transform(test.iloc[lo:hi,test.columns.get_indexer(features)]),dtype=np.float32)
                pt[lo:hi]=model.predict_proba(xt); del xt
            del model,prep
            assert np.isfinite(pc).all() and np.isfinite(pt).all()
            assert np.allclose(pc.sum(axis=1),1) and np.allclose(pt.sum(axis=1),1)
            row,det,_=abl_metrics(held,f'mi{k}',features,'balanced',weights,y[fit],y[cal],yt,
                                     classes,pc,pt,ref_rejected,len(fit),len(cal))
            rows.append(dict(row,source='new_fit'))
            detail.extend(dict(r,source='new_fit',feature_count=k) for r in det)
            del pc,pt
            gc.collect()
            print(f"  Recall={row['unknown_recall']:.6f}, rejection={row['known_rejection']:.6f}, AUROC={row['ood_auroc']:.6f}",flush=True)
            # Save partial results for inspection in case a later fit fails.
            pd.DataFrame(rows).to_csv(out/'feature_count_results.csv',index=False)
            pd.DataFrame(detail).to_csv(out/'feature_count_class_metrics.csv',index=False)
    df=pd.DataFrame(rows).sort_values(['held_out','feature_count']).reset_index(drop=True)
    assert len(df)==10 and not df.duplicated(['held_out','feature_count']).any()
    assert all(set(df.loc[df.held_out==h,'feature_count'])==set(SWEEP_COUNTS) for h in SWEEP_HOLDOUTS)
    assert (df.source=='new_fit').sum()==4
    df.to_csv(out/'feature_count_results.csv',index=False)
    pd.DataFrame(detail).sort_values(['held_out','feature_count','traffic_class']).to_csv(out/'feature_count_class_metrics.csv',index=False)
    (out/'metadata.json').write_text(json.dumps(dict(seed=ABL_SEED,alpha=ABL_ALPHA,
        feature_counts=SWEEP_COUNTS,holdouts=SWEEP_HOLDOUTS,new_fits=4,reused_results=6,
        n_estimators=ABL_TREES,mi_sample_size=ABL_MI_N,
        source_archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        original_versions={k:meta.get(k) for k in versions},current_versions=versions,
        version_differences=version_differences,splits=split_info,
        note='Original row order required; prior archive does not contain row IDs. Retrospective sensitivity only.'),indent=2))
    # Three panels on a common 0--1 scale; no smoothing or threshold selection.
    fig,axes=plt.subplots(1,3,figsize=(10.0,3.1),sharey=True)
    for ax,(col,title) in zip(axes,[('unknown_recall','Unknown recall'),('known_rejection','Known rejection'),('ood_auroc','OOD AUROC')]):
        for h,marker,style in [('DDoS','o','-'),('DoS','s','--')]:
            d=df[df.held_out==h]
            ax.plot(d.feature_count,d[col],marker=marker,linestyle=style,label=h,linewidth=1.5,markersize=4.5)
        ax.set_xticks(SWEEP_COUNTS)
        ax.set_ylim(-.025,1.025)
        ax.set_title(title,fontsize=10)
        ax.set_xlabel('Number of features')
        ax.axvline(15,color='0.6',linestyle=':',linewidth=.9)
        ax.grid(axis='y',alpha=.25)
    axes[0].set_ylabel('Metric value')
    axes[2].legend(title='Held-out',loc='center right',fontsize=8)
    fig.tight_layout()
    fig.savefig(out/'feature_count_sweep.pdf',bbox_inches='tight')
    fig.savefig(out/'feature_count_sweep.png',dpi=300,bbox_inches='tight')
    plt.close(fig)
    path=out.parent/(out.name+'.zip')
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ('feature_count_results.csv','feature_count_class_metrics.csv','metadata.json',
                     'DDoS_mi_ranking.csv','DoS_mi_ranking.csv','feature_count_sweep.pdf','feature_count_sweep.png'):
            z.write(out/name,name)
    print(df[['held_out','feature_count','unknown_recall','known_rejection','ood_auroc','source']].to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print(f'\nUpload {path}',flush=True)
    return df

if __name__=='__main__':
    for name in ('train_df','test_df','build_preprocessor'):
        if name not in globals():
            raise RuntimeError(f'Missing {name}. Run the original notebook through Cell 11, then use %run -i.')
    feature_count_df=sweep_run(train_df,test_df)
