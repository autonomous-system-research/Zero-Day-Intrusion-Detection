"""Paired calibration-size sensitivity for supplementary Table I.
Run after Cell 11 of multi_IoMT(1).ipynb: %run -i /content/iomt_calibration_size.py
Six seed-42 reconstructed 60/20/20 predictors. Only calibration scores change.
"""
import gc
import json
import platform
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import lightgbm
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier

SIZE_CLASSES = ('Benign', 'DDoS', 'DoS', 'MQTT', 'Recon', 'Spoofing')
SIZE_SEED = 42
SIZE_ALPHA = .05
SIZE_N = 3000
SIZE_REPEATS = 20
SIZE_DRAW_SEED = 2026
SIZE_MI_N = 200_000
SIZE_TREES = 300
SIZE_BATCH = 200_000
SIZE_OUT = Path('/content/iomt_calibration_size')


def size_split(y, held):
    # Exactly the audit-first split from iomt_calibration_shift_audit.py.
    ids = np.flatnonzero(y != held)
    rem, audit = train_test_split(ids, test_size=.20, stratify=y[ids], random_state=SIZE_SEED)
    fit, cal = train_test_split(rem, test_size=.25, stratify=y[rem], random_state=SIZE_SEED)
    assert len(fit)+len(cal)+len(audit)==len(ids)
    assert len(np.unique(np.r_[fit,cal,audit]))==len(ids)
    return fit, cal, audit


def size_scores(model, prep, df, ids, features):
    col = df.columns.get_indexer(features)
    s = np.empty((len(ids), len(model.classes_)), dtype=np.float64)
    for lo in range(0,len(ids),SIZE_BATCH):
        hi = min(lo+SIZE_BATCH,len(ids))
        x = np.asarray(prep.transform(df.iloc[ids[lo:hi],col]),dtype=np.float32)
        p = model.predict_proba(x)
        assert np.isfinite(p).all() and np.allclose(p.sum(axis=1),1.)
        s[lo:hi] = 1.-p
    return s


def size_cutoff(scores, alpha=SIZE_ALPHA):
    # p=(1+# calibration scores >= candidate)/(n+1), accept iff p>alpha.
    # This order statistic implements that rule exactly, including score ties.
    n = len(scores)
    assert n>0 and 0<alpha<1
    i = n-int(np.floor((n+1)*alpha))
    return float(np.partition(scores,i)[i]) if i<n else float('inf')


def size_eval(scores, labels, classes, cutoffs, base):
    k = len(classes)
    accepted = scores <= cutoffs[None,:]
    set_size = accepted.sum(axis=1)
    rejected = set_size==0
    known = labels<k
    coverage = accepted[np.flatnonzero(known), labels[known]]
    details=[]
    for j,c in enumerate(classes):
        m=labels==j
        cv=float(accepted[m,j].mean()); r=float(rejected[m].mean())
        assert r<=1-cv+1e-12
        details.append(dict(base, traffic_class=c, n=int(m.sum()), coverage=cv,
                            coverage_shortfall=max(0.,.95-cv), rejection=r,
                            mean_set_size=float(set_size[m].mean()),
                            cutoff=float(cutoffs[j])))
    cv=np.array([r['coverage'] for r in details])
    row=dict(base, known_n=int(known.sum()), held_out_n=int((~known).sum()),
             aggregate_coverage=float(coverage.mean()), macro_coverage=float(cv.mean()),
             min_class_coverage=float(cv.min()), max_class_shortfall=float(max(0.,.95-cv.min())),
             known_rejection=float(rejected[known].mean()),
             known_mean_set_size=float(set_size[known].mean()),
             held_out_empty_rate=float(rejected[~known].mean()) if (~known).any() else None)
    return row,details


def size_run_one(train,test,held):
    y=train['label'].to_numpy(); yt=test['label'].to_numpy()
    fit,cal,audit=size_split(y,held)
    classes=sorted(set(y[fit])); k=len(classes)
    assert k==len(SIZE_CLASSES)-1 and held not in classes
    mapping={c:j for j,c in enumerate(classes)}
    def encode(arr):
        return pd.Series(arr).map(mapping).fillna(k).to_numpy(dtype=int)
    yc,ya,ytid=encode(y[cal]),encode(y[audit]),encode(yt)
    assert (yc<k).all() and (ya<k).all() and np.array_equal(ytid==k,yt==held)
    columns=[c for c in train.columns if c!='label']
    raw=train.iloc[fit,train.columns.get_indexer(columns)]
    features,mi=select_top_features(raw,train['label'].iloc[fit],k=15,sample_size=SIZE_MI_N,seed=SIZE_SEED)
    del raw,mi
    fdf=train.iloc[fit,train.columns.get_indexer(features)]
    prep=build_preprocessor(fdf)
    xf=np.asarray(prep.fit_transform(fdf),dtype=np.float32)
    del fdf
    model=LGBMClassifier(n_estimators=SIZE_TREES,learning_rate=.05,num_leaves=31,
                         subsample=.9,colsample_bytree=.9,class_weight='balanced',
                         n_jobs=-1,random_state=SIZE_SEED,verbosity=-1)
    model.fit(xf,y[fit]); del xf
    assert list(model.classes_)==classes
    sc=size_scores(model,prep,train,cal,features)
    pools=[sc[yc==j,j].copy() for j in range(k)]
    del sc
    assert all(len(s)>=SIZE_N for s in pools), 'Insufficient calibration observations for equal-size design.'
    # Fix all subsamples and cutoffs before computing either evaluation set.
    configurations=[('full',0,[len(s) for s in pools],np.array([size_cutoff(s) for s in pools]))]
    for rep in range(1,SIZE_REPEATS+1):
        rng=np.random.default_rng(np.random.SeedSequence([SIZE_DRAW_SEED,SIZE_CLASSES.index(held),rep]))
        cutoffs=np.array([size_cutoff(s[rng.choice(len(s),size=SIZE_N,replace=False)]) for s in pools])
        configurations.append(('equal_3000',rep,[SIZE_N]*k,cutoffs))
    sa=size_scores(model,prep,train,audit,features)
    st=size_scores(model,prep,test,np.arange(len(test)),features)
    del model,prep
    records={'metrics':[], 'class_metrics':[], 'calibration_counts':[], 'partitions':[], 'features':[]}
    base=dict(held_out=held,model_seed=SIZE_SEED,alpha=SIZE_ALPHA)
    records['features'].append(dict(base,features=json.dumps(features)))
    for part,labels in [('fit',y[fit]),('calibration',y[cal]),('full_audit',y[audit]),('official_test',yt)]:
        for c in SIZE_CLASSES:
            records['partitions'].append(dict(base,partition=part,traffic_class=c,n=int((labels==c).sum())))
    for method,rep,counts,cutoffs in configurations:
        cfg=dict(base,method=method,repeat=rep)
        for j,c in enumerate(classes):
            records['calibration_counts'].append(dict(cfg,traffic_class=c,available_n=len(pools[j]),used_n=counts[j],cutoff=float(cutoffs[j])))
        for part,s,labels in [('full_audit',sa,ya),('official_test',st,ytid)]:
            row,detail=size_eval(s,labels,classes,cutoffs,dict(cfg,partition=part))
            records['metrics'].append(row); records['class_metrics'].extend(detail)
    del sa,st,pools
    return records


def size_summarize(df, keys, metrics):
    # Pair each repeat to the full-calibration result from the same frozen model.
    full=df[df.method=='full'][keys+metrics].copy()
    equal=df[df.method=='equal_3000'][keys+metrics].copy()
    assert not full.duplicated(keys).any()
    full=full.rename(columns={c:c+'_full' for c in metrics})
    pair=equal.merge(full,on=keys,validate='many_to_one')
    for c in metrics: pair[c+'_delta']=pair[c]-pair[c+'_full']
    summary=pair.groupby(keys,dropna=False)[metrics+[c+'_delta' for c in metrics]].agg(['mean','std','min','max'])
    summary.columns=['_'.join(x) for x in summary.columns]
    return full.merge(summary.reset_index(),on=keys,validate='one_to_one')


def size_run(train,test,out=SIZE_OUT,make_zip=True):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    assert set(train['label'])==set(test['label'])==set(SIZE_CLASSES)
    assert set(train.columns)==set(test.columns) and len(train.columns)-1==45
    meta=dict(protocol='Reconstructed 60/20/20 audit-first split, same as prior shift audit; frozen model and evaluation rows',
              model_seed=SIZE_SEED,alpha=SIZE_ALPHA,equal_n=SIZE_N,repeats=SIZE_REPEATS,draw_seed=SIZE_DRAW_SEED,
              held_outs=list(SIZE_CLASSES),mi_sample_size=SIZE_MI_N,n_estimators=SIZE_TREES,
              lightgbm_params=dict(learning_rate=.05,num_leaves=31,subsample=.9,colsample_bytree=.9,class_weight='balanced'),
              training_counts=train['label'].value_counts().to_dict(),test_counts=test['label'].value_counts().to_dict(),
              columns=list(train.columns),python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,lightgbm=lightgbm.__version__,
              test_policy='All sizes, draws and alpha fixed before evaluation; retrospective sensitivity only, no test-based selection',
              repeat_policy='Independent seeded without-replacement subsamples within each full class calibration pool; draws may overlap across repeats')
    m=out/'metadata.json'
    if m.exists(): assert json.loads(m.read_text())==meta,'Output metadata differs; use a fresh folder.'
    else: m.write_text(json.dumps(meta,indent=2))
    all_records={}
    for held in SIZE_CLASSES:
        t=time.time(); print(f'\n=== Held out {held} ===',flush=True)
        checkpoint=out/f'checkpoint_{held}.json'
        if checkpoint.exists():
            records=json.loads(checkpoint.read_text()); print('Loaded checkpoint',flush=True)
        else:
            records=size_run_one(train,test,held)
            tmp=checkpoint.with_suffix('.tmp'); tmp.write_text(json.dumps(records)); tmp.replace(checkpoint)
        for name,rows in records.items(): all_records.setdefault(name,[]).extend(rows)
        for name,rows in all_records.items(): pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
        gc.collect(); print(f'Completed in {(time.time()-t)/60:.1f} min',flush=True)
    b=pd.DataFrame(all_records['metrics']); bc=pd.DataFrame(all_records['class_metrics'])
    assert len(b)==len(SIZE_CLASSES)*(SIZE_REPEATS+1)*2
    assert len(bc)==len(b)*(len(SIZE_CLASSES)-1)
    s=size_summarize(b,['held_out','partition'],['aggregate_coverage','macro_coverage','min_class_coverage','max_class_shortfall','known_rejection','known_mean_set_size','held_out_empty_rate'])
    cs=size_summarize(bc,['held_out','partition','traffic_class'],['coverage','coverage_shortfall','rejection','mean_set_size','cutoff'])
    s.to_csv(out/'metrics_summary.csv',index=False); cs.to_csv(out/'class_summary.csv',index=False)
    # Reference check against the previous reconstructed seed-42 audit, not the
    # original Table I (which did not reproduce exactly in the shift study).
    ref=pd.DataFrame(SIZE_REFERENCE)
    chk=bc[bc.method=='full'].merge(ref,on=['held_out','partition','traffic_class'],how='left',validate='one_to_one')
    chk['coverage_difference']=chk.coverage-chk.reference_coverage
    chk['rejection_difference']=chk.rejection-chk.reference_rejection
    chk.to_csv(out/'reference_check.csv',index=False)
    print('\nClass-specific coverage, full versus equal calibration:')
    print(cs[['held_out','partition','traffic_class','coverage_full','coverage_mean','coverage_std','coverage_delta_mean']].to_string(index=False,float_format=lambda x:f'{x:.5f}'))
    if make_zip:
        path=out.parent/(out.name+'.zip')
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(out.iterdir()):
                if f.suffix=='.csv' or f.name=='metadata.json': z.write(f,f.name)
        print(f'\nUpload {path}',flush=True)
    return b,bc

SIZE_REFERENCE = [{'held_out': 'Benign', 'partition': 'full_audit', 'traffic_class': 'DDoS', 'reference_coverage': 0.9517297284409796, 'reference_rejection': 0.0482702715590205}, {'held_out': 'Benign', 'partition': 'full_audit', 'traffic_class': 'DoS', 'reference_coverage': 0.9493789190091314, 'reference_rejection': 0.0506115442386095}, {'held_out': 'Benign', 'partition': 'full_audit', 'traffic_class': 'MQTT', 'reference_coverage': 0.9498364645926828, 'reference_rejection': 0.048109834943333}, {'held_out': 'Benign', 'partition': 'full_audit', 'traffic_class': 'Recon', 'reference_coverage': 0.9516027958544228, 'reference_rejection': 0.0352374066040009}, {'held_out': 'Benign', 'partition': 'full_audit', 'traffic_class': 'Spoofing', 'reference_coverage': 0.9454828660436138, 'reference_rejection': 0.0542056074766355}, {'held_out': 'Benign', 'partition': 'official_test', 'traffic_class': 'DDoS', 'reference_coverage': 0.6442047540710011, 'reference_rejection': 0.3557923849033211}, {'held_out': 'Benign', 'partition': 'official_test', 'traffic_class': 'DoS', 'reference_coverage': 0.929621576476687, 'reference_rejection': 0.070378423523313}, {'held_out': 'Benign', 'partition': 'official_test', 'traffic_class': 'MQTT', 'reference_coverage': 0.939449109314918, 'reference_rejection': 0.058871537314604}, {'held_out': 'Benign', 'partition': 'official_test', 'traffic_class': 'Recon', 'reference_coverage': 0.9477525653996244, 'reference_rejection': 0.0407573348749819}, {'held_out': 'Benign', 'partition': 'official_test', 'traffic_class': 'Spoofing', 'reference_coverage': 0.7631880733944955, 'reference_rejection': 0.2035550458715596}, {'held_out': 'DDoS', 'partition': 'full_audit', 'traffic_class': 'Benign', 'reference_coverage': 0.9508392352193428, 'reference_rejection': 0.0255532207435079}, {'held_out': 'DDoS', 'partition': 'full_audit', 'traffic_class': 'DoS', 'reference_coverage': 0.9508189686002432, 'reference_rejection': 0.0491476527668502}, {'held_out': 'DDoS', 'partition': 'full_audit', 'traffic_class': 'MQTT', 'reference_coverage': 0.9500456377880886, 'reference_rejection': 0.0470639689663041}, {'held_out': 'DDoS', 'partition': 'full_audit', 'traffic_class': 'Recon', 'reference_coverage': 0.951940226560617, 'reference_rejection': 0.026994456495541}, {'held_out': 'DDoS', 'partition': 'full_audit', 'traffic_class': 'Spoofing', 'reference_coverage': 0.9411031473979432, 'reference_rejection': 0.0367715799314428}, {'held_out': 'DDoS', 'partition': 'official_test', 'traffic_class': 'Benign', 'reference_coverage': 0.9114526550908076, 'reference_rejection': 0.0219108144760283}, {'held_out': 'DDoS', 'partition': 'official_test', 'traffic_class': 'DoS', 'reference_coverage': 0.9290431894325568, 'reference_rejection': 0.0709256112663076}, {'held_out': 'DDoS', 'partition': 'official_test', 'traffic_class': 'MQTT', 'reference_coverage': 0.9579690810641136, 'reference_rejection': 0.0390331946951267}, {'held_out': 'DDoS', 'partition': 'official_test', 'traffic_class': 'Recon', 'reference_coverage': 0.9406344847521318, 'reference_rejection': 0.0331334007804596}, {'held_out': 'DDoS', 'partition': 'official_test', 'traffic_class': 'Spoofing', 'reference_coverage': 0.8950688073394495, 'reference_rejection': 0.0688073394495412}, {'held_out': 'DoS', 'partition': 'full_audit', 'traffic_class': 'Benign', 'reference_coverage': 0.9517731600383948, 'reference_rejection': 0.0263314914260513}, {'held_out': 'DoS', 'partition': 'full_audit', 'traffic_class': 'DDoS', 'reference_coverage': 0.9516391292945188, 'reference_rejection': 0.0483561023293517}, {'held_out': 'DoS', 'partition': 'full_audit', 'traffic_class': 'MQTT', 'reference_coverage': 0.949988590552978, 'reference_rejection': 0.0471400319464516}, {'held_out': 'DoS', 'partition': 'full_audit', 'traffic_class': 'Recon', 'reference_coverage': 0.951409978308026, 'reference_rejection': 0.0264642082429501}, {'held_out': 'DoS', 'partition': 'full_audit', 'traffic_class': 'Spoofing', 'reference_coverage': 0.9398566531629792, 'reference_rejection': 0.0389529448426301}, {'held_out': 'DoS', 'partition': 'official_test', 'traffic_class': 'Benign', 'reference_coverage': 0.9137926449863056, 'reference_rejection': 0.0291169197223921}, {'held_out': 'DoS', 'partition': 'official_test', 'traffic_class': 'DDoS', 'reference_coverage': 0.9842681734735236, 'reference_rejection': 0.0157241971246691}, {'held_out': 'DoS', 'partition': 'official_test', 'traffic_class': 'MQTT', 'reference_coverage': 0.9581417248685552, 'reference_rejection': 0.0387192968688691}, {'held_out': 'DoS', 'partition': 'official_test', 'traffic_class': 'Recon', 'reference_coverage': 0.9429830900419136, 'reference_rejection': 0.0398178927590692}, {'held_out': 'DoS', 'partition': 'official_test', 'traffic_class': 'Spoofing', 'reference_coverage': 0.7029816513761468, 'reference_rejection': 0.1485091743119266}, {'held_out': 'MQTT', 'partition': 'full_audit', 'traffic_class': 'Benign', 'reference_coverage': 0.9501387916050535, 'reference_rejection': 0.0247490077048797}, {'held_out': 'MQTT', 'partition': 'full_audit', 'traffic_class': 'DDoS', 'reference_coverage': 0.969558686789214, 'reference_rejection': 0.030441313210786}, {'held_out': 'MQTT', 'partition': 'full_audit', 'traffic_class': 'DoS', 'reference_coverage': 0.951472236129986, 'reference_rejection': 0.0485229954938845}, {'held_out': 'MQTT', 'partition': 'full_audit', 'traffic_class': 'Recon', 'reference_coverage': 0.95059050373584, 'reference_rejection': 0.0244878283923837}, {'held_out': 'MQTT', 'partition': 'full_audit', 'traffic_class': 'Spoofing', 'reference_coverage': 0.9576191960112184, 'reference_rejection': 0.0218136491118728}, {'held_out': 'MQTT', 'partition': 'official_test', 'traffic_class': 'Benign', 'reference_coverage': 0.9104156141143936, 'reference_rejection': 0.0206610471454782}, {'held_out': 'MQTT', 'partition': 'official_test', 'traffic_class': 'DDoS', 'reference_coverage': 0.6322761843454212, 'reference_rejection': 0.3677200009536752}, {'held_out': 'MQTT', 'partition': 'official_test', 'traffic_class': 'DoS', 'reference_coverage': 0.9498219239889026, 'reference_rejection': 0.0501684762261325}, {'held_out': 'MQTT', 'partition': 'official_test', 'traffic_class': 'Recon', 'reference_coverage': 0.9484752131810956, 'reference_rejection': 0.0327359445006503}, {'held_out': 'MQTT', 'partition': 'official_test', 'traffic_class': 'Spoofing', 'reference_coverage': 0.6743119266055045, 'reference_rejection': 0.1657110091743119}, {'held_out': 'Recon', 'partition': 'full_audit', 'traffic_class': 'Benign', 'reference_coverage': 0.949386463278595, 'reference_rejection': 0.027421070381612}, {'held_out': 'Recon', 'partition': 'full_audit', 'traffic_class': 'DDoS', 'reference_coverage': 0.9936628281238824, 'reference_rejection': 0.0063371718761175}, {'held_out': 'Recon', 'partition': 'full_audit', 'traffic_class': 'DoS', 'reference_coverage': 0.9508523472331496, 'reference_rejection': 0.0491381160145912}, {'held_out': 'Recon', 'partition': 'full_audit', 'traffic_class': 'MQTT', 'reference_coverage': 0.9516049288811136, 'reference_rejection': 0.0455427093633528}, {'held_out': 'Recon', 'partition': 'full_audit', 'traffic_class': 'Spoofing', 'reference_coverage': 0.9579308195699596, 'reference_rejection': 0.0289809909629167}, {'held_out': 'Recon', 'partition': 'official_test', 'traffic_class': 'Benign', 'reference_coverage': 0.9058951790889994, 'reference_rejection': 0.0274416996835695}, {'held_out': 'Recon', 'partition': 'official_test', 'traffic_class': 'DDoS', 'reference_coverage': 0.6680142097608659, 'reference_rejection': 0.331957179982357}, {'held_out': 'Recon', 'partition': 'official_test', 'traffic_class': 'DoS', 'reference_coverage': 0.8571503998310438, 'reference_rejection': 0.1428400003839914}, {'held_out': 'Recon', 'partition': 'official_test', 'traffic_class': 'MQTT', 'reference_coverage': 0.9641528682413876, 'reference_rejection': 0.0326924586047241}, {'held_out': 'Recon', 'partition': 'official_test', 'traffic_class': 'Spoofing', 'reference_coverage': 0.8033256880733946, 'reference_rejection': 0.0521788990825688}, {'held_out': 'Spoofing', 'partition': 'full_audit', 'traffic_class': 'Benign', 'reference_coverage': 0.951384024697123, 'reference_rejection': 0.0485900329467922}, {'held_out': 'Spoofing', 'partition': 'full_audit', 'traffic_class': 'DDoS', 'reference_coverage': 0.9772166988532056, 'reference_rejection': 0.0227833011467944}, {'held_out': 'Spoofing', 'partition': 'full_audit', 'traffic_class': 'DoS', 'reference_coverage': 0.9496793267052904, 'reference_rejection': 0.0503159049185799}, {'held_out': 'Spoofing', 'partition': 'full_audit', 'traffic_class': 'MQTT', 'reference_coverage': 0.9476496539134404, 'reference_rejection': 0.0518939682056742}, {'held_out': 'Spoofing', 'partition': 'full_audit', 'traffic_class': 'Recon', 'reference_coverage': 0.9509761388286334, 'reference_rejection': 0.0449746926970354}, {'held_out': 'Spoofing', 'partition': 'official_test', 'traffic_class': 'Benign', 'reference_coverage': 0.9424309304118914, 'reference_rejection': 0.0575690695881086}, {'held_out': 'Spoofing', 'partition': 'official_test', 'traffic_class': 'DDoS', 'reference_coverage': 0.6355654101995566, 'reference_rejection': 0.3644326824499916}, {'held_out': 'Spoofing', 'partition': 'official_test', 'traffic_class': 'DoS', 'reference_coverage': 0.9090060382647428, 'reference_rejection': 0.0909843619502923}, {'held_out': 'Spoofing', 'partition': 'official_test', 'traffic_class': 'MQTT', 'reference_coverage': 0.9548771874754768, 'reference_rejection': 0.044385152632818}, {'held_out': 'Spoofing', 'partition': 'official_test', 'traffic_class': 'Recon', 'reference_coverage': 0.9432360167654286, 'reference_rejection': 0.0533675386616563}]

if __name__=='__main__':
    for name in ('train_df','test_df','select_top_features','build_preprocessor'):
        if name not in globals():
            raise RuntimeError(f'Missing {name}. Run original notebook through Cell 11 and use %run -i.')
    calibration_size_metrics,calibration_size_classes=size_run(train_df,test_df)
