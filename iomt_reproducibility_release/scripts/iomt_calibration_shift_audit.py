"""Repeated class-conditional conformal audit and development-only calibration study.
Run after Cell 11 of multi_IoMT(1).ipynb with %run -i.
No candidate improvement is evaluated on or selected using the official test set.
Only the original LAC/CCR rule is evaluated there for the requested shift diagnosis.
"""
import gc
import json
import platform
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import ks_2samp, wasserstein_distance
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score
import lightgbm
from lightgbm import LGBMClassifier

SHIFT_SEEDS = (42, 43, 44)
SHIFT_CLASSES = ('Benign', 'DDoS', 'DoS', 'MQTT', 'Recon', 'Spoofing')
SHIFT_ALPHA = .05
SHIFT_ALPHA_GRID = (.05, .025, .01)  # largest feasible alpha selected per class
SHIFT_TREES = 300
SHIFT_MI_N = 200_000
SHIFT_BATCH = 200_000
SHIFT_OUT = Path('/content/iomt_calibration_shift_audit')
SHIFT_Q = (0, .25, .50, .75, .90, .95, .99, 1)
# Published supplementary Table I: audit coverage, official-test coverage.
# The seed-42 audit reconstruction is checked, NOT assumed to reproduce it.
SHIFT_PUBLISHED = {
 'Benign': {'DDoS':(.9505,.6341),'DoS':(.9505,.9423),'MQTT':(.9499,.9330),'Recon':(.9494,.9483),'Spoofing':(.9495,.8028)},
 'DDoS': {'Benign':(.9489,.9096),'DoS':(.9495,.9114),'MQTT':(.9495,.9577),'Recon':(.9507,.9383),'Spoofing':(.9464,.9214)},
 'DoS': {'Benign':(.9500,.9109),'DDoS':(.9504,.9841),'MQTT':(.9486,.9540),'Recon':(.9508,.9435),'Spoofing':(.9501,.7139)},
 'MQTT': {'Benign':(.9501,.9101),'DDoS':(.9629,.6288),'DoS':(.9506,.9174),'Recon':(.9505,.9483),'Spoofing':(.9564,.9243)},
 'Recon': {'Benign':(.9488,.9067),'DDoS':(.9958,.6692),'DoS':(.9512,.8663),'MQTT':(.9495,.9517),'Spoofing':(.9526,.8825)},
 'Spoofing': {'Benign':(.9501,.9324),'DDoS':(.9809,.6374),'DoS':(.9486,.9042),'MQTT':(.9495,.9649),'Recon':(.9516,.9431)}
}


def shift_split(y, held, seed):
    """Same audit-first split as previous integrity audit; audit split in two only for development."""
    ids = np.flatnonzero(y != held)
    rem, audit = train_test_split(ids, test_size=.20, stratify=y[ids], random_state=seed)
    fit, cal = train_test_split(rem, test_size=.25, stratify=y[rem], random_state=seed)
    # Positions within full audit preserve its exact membership for baseline.
    tune, val = train_test_split(np.arange(len(audit)), test_size=.50,
                                stratify=y[audit], random_state=seed)
    assert len(fit)+len(cal)+len(audit)==len(ids)
    assert len(np.unique(np.concatenate([fit,cal,audit])))==len(ids)
    assert len(np.unique(np.concatenate([tune,val])))==len(audit)
    return fit, cal, audit, tune, val


def shift_prob(model, prep, df, ids, features):
    """Batched predictions using only fitted transformations."""
    col = df.columns.get_indexer(features)
    p = np.empty((len(ids),len(model.classes_)), dtype=np.float64)
    for lo in range(0,len(ids),SHIFT_BATCH):
        hi=min(lo+SHIFT_BATCH,len(ids))
        x=np.asarray(prep.transform(df.iloc[ids[lo:hi],col]),dtype=np.float32)
        p[lo:hi]=model.predict_proba(x)
    assert np.isfinite(p).all() and np.allclose(p.sum(axis=1),1)
    return p


def shift_score(p, method):
    if method=='LAC':
        return 1.-p
    if method=='APS':
        # Deterministic cumulative probability through candidate's rank,
        # including its probability. Stable class-index order breaks ties.
        order=np.argsort(-p,axis=1,kind='stable')
        cum=np.cumsum(np.take_along_axis(p,order,axis=1),axis=1)
        score=np.empty_like(p)
        np.put_along_axis(score,order,np.clip(cum,0.,1.),axis=1)
        return score
    raise ValueError(method)


def shift_calibrate(score, yid, k):
    out=[np.sort(score[yid==j,j]) for j in range(k)]
    assert all(len(s)>0 for s in out)
    return out


def shift_pvalues(score, cal):
    p=np.empty_like(score,dtype=np.float64)
    for j,s in enumerate(cal):
        pos=np.searchsorted(s,score[:,j],side='left')
        p[:,j]=(1.+len(s)-pos)/(len(s)+1.)
    return p


def shift_cutoff(s, alpha):
    # Largest included nonconformity score; with p > alpha and >= ties.
    i=len(s)-int(np.floor((len(s)+1)*alpha))
    return float(s[i]) if i<len(s) else float('inf')


def shift_evaluate(prob,pv,yid,classes,alpha,base):
    k=len(classes)
    alpha=np.broadcast_to(np.asarray(alpha,dtype=float),(k,))
    accepted=pv>alpha[None,:]
    sizes=accepted.sum(axis=1)
    rej=sizes==0
    pred=np.argmax(np.where(accepted,prob,-1.),axis=1)
    pred[rej]=k
    known=yid<k
    unknown=~known
    ki=np.flatnonzero(known)
    cov=accepted[ki,yid[known]]
    detail=[]
    for j,c in enumerate(classes):
        mask=yid==j
        coverage=float(accepted[mask,j].mean())
        rejection=float(rej[mask].mean())
        assert rejection<=1-coverage+1e-12
        detail.append(dict(base,traffic_class=c,n=int(mask.sum()),alpha=float(alpha[j]),
                           coverage=coverage,coverage_shortfall=max(0.,.95-coverage),
                           rejection=rejection,mean_set_size=float(sizes[mask].mean()),
                           final_label_recall=float((pred[mask]==j).mean())))
    cv=np.array([r['coverage'] for r in detail])
    row=dict(base,known_n=int(known.sum()),unknown_n=int(unknown.sum()),
             aggregate_coverage=float(cov.mean()),macro_coverage=float(cv.mean()),
             min_class_coverage=float(cv.min()),max_class_shortfall=float(max(0.,.95-cv.min())),
             mean_class_shortfall=float(np.maximum(0.,.95-cv).mean()),
             classes_below_95=int((cv<.95).sum()),known_rejection=float(rej[known].mean()),
             known_mean_set=float(sizes[known].mean()),
             known_singleton=float((sizes[known]==1).mean()),known_multiple=float((sizes[known]>=2).mean()),
             known_accuracy=float((pred[known]==yid[known]).mean()),
             known_macro_f1=float(f1_score(yid[known],pred[known],labels=np.arange(k),average='macro',zero_division=0)))
    if unknown.any():
        # Only used for nominal original CCR on official test data.
        novelty=1.-pv.max(axis=1)
        row.update(unknown_recall=float(rej[unknown].mean()),
                   unknown_precision=float(rej[unknown].sum()/rej.sum()) if rej.any() else np.nan,
                   unknown_mean_set=float(sizes[unknown].mean()),
                   ood_auroc=float(roc_auc_score(unknown,novelty)),
                   ood_ap=float(average_precision_score(unknown,novelty)),
                   open_accuracy=float((pred==yid).mean()),
                   open_macro_f1=float(f1_score(yid,pred,labels=np.arange(k+1),average='macro',zero_division=0)))
    return row,detail


def shift_distribution(s, evaluation, cutoff, base):
    """True-label score distributions, not maximum-confidence distributions."""
    e=np.sort(evaluation)
    ks=ks_2samp(s,e,method='asymp')
    # Only descriptive distances; no iid p-values are exported.
    row=dict(base,calibration_n=len(s),evaluation_n=len(e),
             ks_d=float(ks.statistic),ks_sign=int(ks.statistic_sign),
             ks_location=float(ks.statistic_location),
             wasserstein_1=float(wasserstein_distance(s,e)),
             calibration_mean=float(s.mean()),evaluation_mean=float(e.mean()),
             mean_shift=float(e.mean()-s.mean()),
             calibration_std=float(s.std()),evaluation_std=float(e.std()),
             cutoff_05=cutoff,calibration_above_cutoff=float((s>cutoff).mean()),
             evaluation_above_cutoff=float((e>cutoff).mean()),
             calibration_at_cutoff=float((s==cutoff).mean()),evaluation_at_cutoff=float((e==cutoff).mean()))
    row['tail_excess']=row['evaluation_above_cutoff']-row['calibration_above_cutoff']
    for q,a,b in zip(SHIFT_Q,np.quantile(s,SHIFT_Q),np.quantile(e,SHIFT_Q)):
        key=f'q{int(round(q*100)):02d}'
        row['cal_'+key]=float(a); row['eval_'+key]=float(b); row['delta_'+key]=float(b-a)
    # Compact ECDF data for plots, quantile-adaptive grid captures concentrated scores.
    q=np.linspace(0,1,501)
    grid=np.unique(np.r_[np.quantile(s,q),np.quantile(e,q),0.,1.,cutoff])
    grid=grid[np.isfinite(grid)]
    fc=np.searchsorted(s,grid,side='right')/len(s)
    fe=np.searchsorted(e,grid,side='right')/len(e)
    # Left limits retained so jumps/ties can be plotted faithfully at sampled points.
    flc=np.searchsorted(s,grid,side='left')/len(s)
    fle=np.searchsorted(e,grid,side='left')/len(e)
    ecdf=pd.DataFrame(dict(base,score=grid,calibration_cdf=fc,evaluation_cdf=fe,
                           calibration_cdf_left=flc,evaluation_cdf_left=fle))
    return row,ecdf


def shift_run_one(train,test,held,seed):
    y=train['label'].to_numpy()
    fit,cal,audit,tune,val=shift_split(y,held,seed)
    known=sorted(set(y[fit])); k=len(known)
    mapping={c:j for j,c in enumerate(known)}
    encode=lambda arr: pd.Series(arr).map(mapping).fillna(k).to_numpy(dtype=int)
    yc,ya=encode(y[cal]),encode(y[audit])
    assert k==len(SHIFT_CLASSES)-1 and held not in known
    assert np.all(yc<k) and np.all(ya<k)
    columns=[c for c in train.columns if c!='label']
    raw=train.iloc[fit,train.columns.get_indexer(columns)]
    features,mi=select_top_features(raw,train['label'].iloc[fit],k=15,sample_size=SHIFT_MI_N,seed=seed)
    assert len(features)==15
    del raw
    fdf=train.iloc[fit,train.columns.get_indexer(features)]
    prep=build_preprocessor(fdf)
    xf=np.asarray(prep.fit_transform(fdf),dtype=np.float32)
    del fdf
    model=LGBMClassifier(n_estimators=SHIFT_TREES,learning_rate=.05,num_leaves=31,
                         subsample=.9,colsample_bytree=.9,class_weight='balanced',
                         n_jobs=-1,random_state=seed,verbosity=-1)
    model.fit(xf,y[fit]); del xf
    assert list(model.classes_)==known
    pc=shift_prob(model,prep,train,cal,features)
    pa=shift_prob(model,prep,train,audit,features)
    base=dict(held_out=held,seed=seed)
    records={name:[] for name in ('baseline_metrics','baseline_class','development_metrics','development_class',
                                'development_alpha_selection','score_shift','partitions','features')}
    records['features']=[dict(base,features=json.dumps(features))]
    def add_metrics(group,prob,pv,labels,alphas,method,partition):
        row,det=shift_evaluate(prob,pv,labels,known,alphas,dict(base,method=method,partition=partition))
        records[group+'_metrics'].append(row); records[group+'_class'].extend(det)
        return row,det
    # --------- DEVELOPMENT ONLY: no test data used below this line ---------
    sc=shift_score(pc,'LAC'); sa=shift_score(pa,'LAC')
    lac_cal=shift_calibrate(sc,yc,k)
    pva=shift_pvalues(sa,lac_cal)
    # Full 20% audit for baseline replication, never for candidate selection.
    _,audit_detail=add_metrics('baseline',pa,pva,ya,SHIFT_ALPHA,'LAC_05','full_audit')
    # Candidate 1: deterministic APS, nominal alpha, same fit and calibration rows.
    aps_cal=shift_calibrate(shift_score(pc,'APS'),yc,k)
    aps_pva=shift_pvalues(shift_score(pa,'APS'),aps_cal)
    # Candidate 2: conservative class-specific alpha, selected on tuning rows only.
    # Largest alpha giving >= 95% empirical true-label coverage on tuning class.
    # If all fail, use smallest predefined alpha; never enlarge above .05.
    alpha_vec=[]
    for j,c in enumerate(known):
        p_true=pva[tune[ya[tune]==j],j]
        assert len(p_true)>0
        grid_cov={a:float((p_true>a).mean()) for a in SHIFT_ALPHA_GRID}
        feasible=[a for a in SHIFT_ALPHA_GRID if grid_cov[a]>=.95]
        chosen=max(feasible) if feasible else min(SHIFT_ALPHA_GRID)
        alpha_vec.append(chosen)
        for a in SHIFT_ALPHA_GRID:
            records['development_alpha_selection'].append(dict(base,traffic_class=c,alpha=a,
                    tuning_n=len(p_true),tuning_coverage=grid_cov[a],selected=a==chosen,
                    any_feasible=bool(feasible),calibration_cutoff=shift_cutoff(lac_cal[j],a)))
    # All candidates are fixed at this point. Report performance on independent
    # 10% development validation. No tuning or selection from validation results.
    for method,pv,alpha in [('LAC_05',pva,SHIFT_ALPHA),('APS_05',aps_pva,SHIFT_ALPHA),
                             ('LAC_dev_conservative',pva,alpha_vec)]:
        add_metrics('development',pa[val],pv[val],ya[val],alpha,method,'dev_validation')
    del aps_pva,aps_cal,pva,pc,pa,sc
    # --------- OFFICIAL TEST: baseline shift diagnosis ONLY ---------
    yt=test['label'].to_numpy(); ytid=encode(yt)
    assert np.array_equal(ytid==k,yt==held)
    pt=shift_prob(model,prep,test,np.arange(len(test)),features)
    st=shift_score(pt,'LAC'); pvt=shift_pvalues(st,lac_cal)
    test_row,test_detail=add_metrics('baseline',pt,pvt,ytid,SHIFT_ALPHA,'LAC_05','official_test')
    del model,prep,pt,pvt
    ecdfs=[]
    for j,c in enumerate(known):
        s=lac_cal[j]; cutoff=shift_cutoff(s,SHIFT_ALPHA)
        for partition,score,labels,det in [('full_audit',sa,ya,audit_detail),('official_test',st,ytid,test_detail)]:
            row,curve=shift_distribution(s,score[labels==j,j],cutoff,
                                        dict(base,traffic_class=c,evaluation_partition=partition))
            # True-label miscoverage must equal score mass beyond the cutoff.
            assert abs(row['evaluation_above_cutoff']-(1.-det[j]['coverage']))<1e-10
            records['score_shift'].append(row); ecdfs.append(curve)
    for name,labels in [('fit',y[fit]),('calibration',y[cal]),('full_audit',y[audit]),
                        ('dev_tuning',y[audit[tune]]),('dev_validation',y[audit[val]]),('official_test',yt)]:
        for c in SHIFT_CLASSES:
            records['partitions'].append(dict(base,partition=name,traffic_class=c,n=int((labels==c).sum())))
    print(f"  official test baseline: coverage={test_row['aggregate_coverage']:.4f}, "
          f"known rejection={test_row['known_rejection']:.4f}, Unknown recall={test_row['unknown_recall']:.4f}",flush=True)
    return records,pd.concat(ecdfs,ignore_index=True)


def shift_summary(df,keys,metrics):
    # Descriptive variation across seeds, NOT independent-test confidence intervals.
    out=df.groupby(keys,dropna=False)[metrics].agg(['mean','std','min','max'])
    out.columns=['_'.join(c) for c in out.columns]
    return out.reset_index()


def shift_run(train,test,out=SHIFT_OUT,make_zip=True):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    assert set(train['label'])==set(test['label'])==set(SHIFT_CLASSES)
    assert set(train.columns)==set(test.columns) and len(train.columns)-1==45
    meta=dict(protocol='60/20/20 audit-first reconstruction; 20% audit split into 10% tuning and 10% validation for development candidates only',
              seeds=list(SHIFT_SEEDS),held_outs=list(SHIFT_CLASSES),alpha=SHIFT_ALPHA,alpha_grid=list(SHIFT_ALPHA_GRID),
              mi_sample_size=SHIFT_MI_N,features=15,n_estimators=SHIFT_TREES,
              lightgbm_params=dict(learning_rate=.05,num_leaves=31,subsample=.9,colsample_bytree=.9,class_weight='balanced'),
              test_policy='Original LAC_05 only on official test; no candidate improvements evaluated or selected there',
              training_counts=train['label'].value_counts().to_dict(),test_counts=test['label'].value_counts().to_dict(),
              columns=list(train.columns),python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
              sklearn=sklearn.__version__,scipy=scipy.__version__,lightgbm=lightgbm.__version__)
    m=out/'metadata.json'
    if m.exists():
        assert json.loads(m.read_text())==meta,'Existing output metadata differs; use a fresh folder.'
    else: m.write_text(json.dumps(meta,indent=2))
    all_records={}
    for seed in SHIFT_SEEDS:
        for held in SHIFT_CLASSES:
            start=time.time()
            print(f'\n=== seed {seed}, held out {held} ===',flush=True)
            checkpoint=out/f'checkpoint_{seed}_{held}.json'
            ecdf_path=out/f'ecdf_{seed}_{held}.csv.gz'
            if checkpoint.exists() and ecdf_path.exists():
                records=json.loads(checkpoint.read_text()); print('Loaded checkpoint',flush=True)
            else:
                records,ecdf=shift_run_one(train,test,held,seed)
                ecdf.to_csv(ecdf_path,index=False,compression='gzip')
                tmp=checkpoint.with_suffix('.tmp'); tmp.write_text(json.dumps(records)); tmp.replace(checkpoint)
                del ecdf
            for name,rows in records.items(): all_records.setdefault(name,[]).extend(rows)
            for name,rows in all_records.items(): pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
            gc.collect(); print(f'Completed in {(time.time()-start)/60:.1f} min',flush=True)
    b=pd.DataFrame(all_records['baseline_metrics']); bc=pd.DataFrame(all_records['baseline_class'])
    d=pd.DataFrame(all_records['development_metrics']); dc=pd.DataFrame(all_records['development_class'])
    s=pd.DataFrame(all_records['score_shift'])
    n=len(SHIFT_SEEDS)*len(SHIFT_CLASSES)
    assert len(b)==2*n and len(bc)==2*n*(len(SHIFT_CLASSES)-1)
    assert len(d)==3*n and len(dc)==3*n*(len(SHIFT_CLASSES)-1) and len(s)==len(bc)
    for df,keys,metrics,name in [
        (b,['held_out','partition'],['aggregate_coverage','macro_coverage','min_class_coverage','max_class_shortfall','known_rejection','known_mean_set','known_macro_f1','unknown_recall','ood_auroc','ood_ap'],'baseline_seed_summary'),
        (bc,['held_out','partition','traffic_class'],['coverage','rejection','mean_set_size'],'baseline_class_seed_summary'),
        (d,['held_out','method'],['aggregate_coverage','macro_coverage','min_class_coverage','max_class_shortfall','mean_class_shortfall','known_rejection','known_mean_set','known_macro_f1'],'development_seed_summary'),
        (dc,['held_out','method','traffic_class'],['coverage','coverage_shortfall','rejection','mean_set_size','alpha'],'development_class_seed_summary'),
        (s,['held_out','evaluation_partition','traffic_class'],['ks_d','wasserstein_1','mean_shift','delta_q95','tail_excess','evaluation_above_cutoff'],'score_shift_seed_summary')]:
        shift_summary(df,keys,metrics).to_csv(out/(name+'.csv'),index=False)
    # Compare the reconstructed seed-42 audit against published numbers. Differences
    # are retained, not used to search for a split or to adjust a model.
    ref=[]
    for r in bc[bc.seed==42].to_dict('records'):
        idx=0 if r['partition']=='full_audit' else 1
        reported=SHIFT_PUBLISHED[r['held_out']][r['traffic_class']][idx]
        ref.append(dict(held_out=r['held_out'],traffic_class=r['traffic_class'],partition=r['partition'],
                        published_coverage=reported,reconstructed_coverage=r['coverage'],
                        difference=r['coverage']-reported,match_4dp=abs(r['coverage']-reported)<.00005))
    pd.DataFrame(ref).to_csv(out/'published_audit_reference_check.csv',index=False)
    print('\nOriginal CCR official-test results by seed:')
    print(b[b.partition=='official_test'][['held_out','seed','aggregate_coverage','min_class_coverage','known_rejection','unknown_recall','ood_auroc']].to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print('\nDevelopment validation results (means across seeds):')
    print(d.groupby(['held_out','method'])[['macro_coverage','min_class_coverage','known_rejection','known_mean_set']].mean().to_string(float_format=lambda x:f'{x:.4f}'))
    if make_zip:
        path=out.parent/(out.name+'.zip')
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(out.iterdir()):
                if f.suffix=='.csv' or f.name.endswith('.csv.gz') or f.name=='metadata.json':
                    z.write(f,f.name)
        print(f'\nUpload {path}',flush=True)
    return b,d


if __name__=='__main__':
    for name in ('train_df','test_df','select_top_features','build_preprocessor'):
        if name not in globals():
            raise RuntimeError(f'Missing {name}. Run original notebook through Cell 11 and use %run -i.')
    calibration_baseline_df,calibration_development_df=shift_run(train_df,test_df)
