"""Run after original notebook Cell 11. No official-test model scoring.
Reconstruct ordered partition manifests and perform a training-only model comparison.
Historical manifests are reconstructed, not claimed to be original recorded IDs.
"""
import gc, hashlib, importlib.metadata as im, json, platform, runpy, shutil, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef
from sklearn.utils.class_weight import compute_sample_weight
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent.parent
ARCH = ROOT / 'archived_results'
OUT = Path('/content/iomt_reproducibility_output')
CLASSES = ['Benign','DDoS','DoS','MQTT','Recon','Spoofing']
SEEDS = (42,43,44)
EXPECTED = json.loads(ZipFile(ARCH/'iomt_seed_reliability.zip').read('metadata.json'))

def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str))

def hash_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def fingerprint(df):
    h=hashlib.sha256()
    h.update(str(list(zip(df.columns,map(str,df.dtypes)))).encode())
    for i in range(0,len(df),100_000):
        h.update(pd.util.hash_pandas_object(df.iloc[i:i+100_000],index=False).to_numpy().tobytes())
    return h.hexdigest()

def read_arch(archive,member):
    with ZipFile(ARCH/archive) as z: return pd.read_csv(z.open(member))

def run(train,test,ns):
    if OUT.exists():
        raise RuntimeError(f'{OUT} exists. Preserve or rename it before running again.')
    OUT.mkdir(parents=True); mdir=OUT/'manifests'; mdir.mkdir(); summary=OUT/'summary'; summary.mkdir()
    y=train.label.to_numpy(); yt=test.label.to_numpy(); n=len(y)
    assert train.index.equals(pd.RangeIndex(n)) and test.index.equals(pd.RangeIndex(len(yt))), 'Use freshly loaded original dataframes.'
    assert set(y)==set(yt)==set(CLASSES)
    versions={p:im.version(p) for p in ('numpy','pandas','scikit-learn','scipy','lightgbm','xgboost','catboost','openpyxl')}
    versions['python']=platform.python_version()
    hashes={k+'_sha256':fingerprint(d) for k,d in [('train',train),('test',test)]}
    meta=dict(current_versions=versions, archived_versions=EXPECTED['versions'], **hashes,
              matches_seed_archive=all(hashes[k]==EXPECTED[k] for k in hashes),
              selection_protocol='New retrospective training-only 80/20 validation; macro F1 primary; fixed candidate settings; no official test scoring.',
              manifest_status='Reconstructed using available historical split code; not contemporaneously saved historical memberships.',
              capture_resampling='Not performed: verified capture identifiers unavailable in the existing loaded data and archived provenance audit.')
    dump(summary/'run_metadata.json',meta)
    if not meta['matches_seed_archive']:
        raise ValueError('Loaded data fingerprint differs from the seed reliability archive. Do not equate reconstructed partitions to historical partitions. See run_metadata.json.')
    # Verify environment used by the seed archive; different package versions may change replay.
    keys={'numpy':'numpy','pandas':'pandas','sklearn':'scikit-learn','scipy':'scipy','lightgbm':'lightgbm','xgboost':'xgboost','catboost':'catboost'}
    meta['version_match']={a:EXPECTED['versions'][a]==versions[b] for a,b in keys.items()}
    dump(summary/'run_metadata.json',meta)
    inventory=[]
    for src,df,folder in [('train',train,ns['TRAIN_DIR']),('test',test,ns['TEST_DIR'])]:
        offset=0
        for c in CLASSES:
            p=Path(ns['find_class_file'](folder,c)); count=int((df.label==c).sum())
            assert (df.label.iloc[offset:offset+count]==c).all()
            inventory.append(dict(source=src,traffic_class=c,file=p.name,raw_file_sha256=hash_file(p),loaded_count=count,
                                  first_loaded_row=offset,last_loaded_row=offset+count-1,
                                  loaded_file_row_number_base=0,worksheet=0 if p.suffix.lower() in ('.xlsx','.xls') else None))
            offset+=count
        assert offset==len(df)
    pd.DataFrame(inventory).to_csv(summary/'source_files.csv',index=False)
    # Ordered arrays preserve row order, which affects MI sampling and training.
    # IDs are zero-based positions in the loaded train or test dataframe, not capture IDs.
    rows=[]
    def save(name,**parts):
        arrays={k:np.asarray(v,dtype='<u4') for k,v in parts.items()}
        p=mdir/(name+'.npz'); np.savez_compressed(p,**arrays)
        for k,a in arrays.items():
            source='test' if k.startswith('test') else 'train'; labels=yt if source=='test' else y
            assert len(a)==0 or int(a.max())<len(labels)
            assert len(np.unique(a))==len(a)
            row=dict(manifest=p.name,partition=k,source=source,n=len(a),ordered_ids_sha256=hashlib.sha256(a.tobytes()).hexdigest())
            row.update({c:int((labels[a]==c).sum()) for c in CLASSES}); rows.append(row)
    def mi_ids(ids,labels,seed):
        if len(ids)<=200_000:return ids
        ix,_=next(StratifiedShuffleSplit(n_splits=1,train_size=200_000,random_state=seed).split(np.zeros(len(ids),dtype=np.uint8),labels))
        return ids[ix]
    all_train=np.arange(n); all_test=np.arange(len(yt))
    save('official',fit=all_train,test=all_test)
    bench,_=train_test_split(all_test,train_size=2000,stratify=yt,random_state=42)
    save('benchmark_sample',test_sample=bench)
    print('Reconstructing primary partitions and MI samples',flush=True)
    for seed in SEEDS:
        save(f'full_training_mi_{seed}',mi_closed=mi_ids(all_train,y,seed),mi_binary=mi_ids(all_train,y!='Benign',seed))
        for h in CLASSES:
            ids=np.flatnonzero(y!=h)
            f,c=train_test_split(ids,test_size=.2,stratify=y[ids],random_state=seed)
            save(f'primary_{seed}_{h}',fit=f,calibration=c,mi=mi_ids(f,y[f],seed))
            # Reconstructed audit (not the unrecovered originally submitted audit).
            rem,a=train_test_split(ids,test_size=.2,stratify=y[ids],random_state=seed)
            af,ac=train_test_split(rem,test_size=.25,stratify=y[rem],random_state=seed)
            tu,va=train_test_split(np.arange(len(a)),test_size=.5,stratify=y[a],random_state=seed)
            save(f'reconstructed_audit_{seed}_{h}',fit=af,calibration=ac,audit=a,tuning=a[tu],validation=a[va],mi=mi_ids(af,y[af],seed))
            if seed==42:
                if h!='Benign':
                    def subset(ids,budget):
                        if len(ids)==budget:return ids
                        keep,_=train_test_split(np.arange(len(ids)),train_size=budget,stratify=y[ids],random_state=42)
                        return ids[np.sort(keep)]
                    save(f'matched_budget_{h}',fit=subset(f,1299214),calibration=subset(c,324804))
                known=sorted(set(y[af])); pools=[ac[y[ac]==j] for j in known]
                draws={}
                for rep in range(1,21):
                    rng=np.random.default_rng(np.random.SeedSequence([2026,CLASSES.index(h),rep]))
                    draws[f'calibration_repeat_{rep:02d}']=np.concatenate([pool[rng.choice(len(pool),size=3000,replace=False)] for pool in pools])
                save(f'calibration_size_{h}',**draws)
                # Transfer diagnostic: matching per-class counts from disjoint source sets.
                tk=np.flatnonzero(yt!=h); ca=[];ct=[]
                for j,cl in enumerate(known):
                    aa=np.flatnonzero(y[a]==cl); tt=np.flatnonzero(yt[tk]==cl); k=min(len(aa)//2,len(tt)//2)
                    rng=np.random.default_rng(np.random.SeedSequence([2027,CLASSES.index(h),j]))
                    ca.extend(rng.choice(aa,k,replace=False));ct.extend(rng.choice(tt,k,replace=False))
                ca=np.sort(ca);ct=np.sort(ct)
                save(f'calibration_transfer_{h}',calibration=a[ca],audit=a[np.setdiff1d(np.arange(len(a)),ca)],
                     test_calibration=tk[ct],test_evaluation=tk[np.setdiff1d(np.arange(len(tk)),ct)])
    # Reconstruct the feature-grid grouping diagnostic without retraining models.
    print('Reconstructing proxy-group partitions (not capture groups)',flush=True)
    gmod=runpy.run_path(str(ROOT/'scripts'/'iomt_partition_integrity_audit.py'),run_name='manifest_replay')
    gfun=gmod['fingerprint_groups']; gfun.__globals__['OUT']=summary
    groups=gfun(train,test,[c for c in train if c!='label'])['near_grid']
    gy=pd.Categorical(np.r_[y,yt],categories=CLASSES).codes.astype(np.int64)
    present=np.zeros(int(groups.max())+1,dtype=bool); present[groups[n:]]=True
    clean=all_train[~present[groups[:n]]]
    save('proxy_group_full',fit=clean,mi_closed=mi_ids(clean,y[clean],42),mi_binary=mi_ids(clean,y[clean]!='Benign',42))
    for h in CLASSES[1:]:
        eligible=clean[y[clean]!=h]; split=gmod['grouped_fit_cal'](eligible,groups,gy)
        if split is None: raise RuntimeError(f'No feasible group split for {h}; historical reconstruction failed.')
        f,c=split;save(f'proxy_group_{h}',fit=f,calibration=c,mi=mi_ids(f,y[f],42))
    del groups,gy; gc.collect()
    # WUSTL row-level historical manifest already archived; its exact fold assignments are retained.
    # Model selection uses only the original TRAINING partition.
    f,v=train_test_split(all_train,test_size=.2,stratify=y,random_state=42)
    save('new_training_only_selection',fit=f,validation=v,mi=mi_ids(f,y[f],42))
    pd.DataFrame(rows).to_csv(summary/'manifest_index.csv',index=False)
    print('Running five training-only classifier fits',flush=True)
    cols=[c for c in train if c!='label']; raw=train.iloc[f][cols]
    features,ranking=ns['select_top_features'](raw,train.label.iloc[f],k=15,sample_size=200_000,seed=42)
    del raw;ranking.to_csv(summary/'validation_mi_ranking.csv',index=False)
    prep=ns['build_preprocessor'](train.iloc[f][features]); xf=np.asarray(prep.fit_transform(train.iloc[f][features]),dtype=np.float32)
    xv=np.asarray(prep.transform(train.iloc[v][features]),dtype=np.float32)
    enc=LabelEncoder().fit(y[f]); yf=enc.transform(y[f]); yv=enc.transform(y[v])
    # Instantiate exactly the original notebook candidate configurations (including library defaults).
    nb=json.loads((ROOT/'scripts'/'multi_IoMT(1).ipynb').read_text()); env=dict(ns);env['SEED']=42
    exec(''.join(nb['cells'][14]['source']),env); models=env['models']
    results=[]; params={}
    for name in list(models):
        model=models.pop(name)
        print('Validation fit:',name,flush=True)
        params[name]={'constructor_and_exposed_defaults':model.get_params(deep=True)}
        if name=='XGBoost':model.fit(xf,yf,sample_weight=compute_sample_weight('balanced',yf))
        else:model.fit(xf,yf)
        pred=np.asarray(model.predict(xv)).reshape(-1).astype(int)
        if name=='CatBoost':params[name]['resolved_fitted_parameters']=model.get_all_params()
        if name=='LightGBM':params[name]['fitted_booster_parameters']=model.booster_.params
        if name=='XGBoost':params[name]['fitted_booster_configuration']=json.loads(model.get_booster().save_config())
        results.append(dict(model=name,fit_n=len(f),validation_n=len(v),accuracy=accuracy_score(yv,pred),balanced_accuracy=balanced_accuracy_score(yv,pred),macro_f1=f1_score(yv,pred,average='macro',zero_division=0),mcc=matthews_corrcoef(yv,pred)))
        pd.DataFrame(results).to_csv(summary/'training_only_validation.csv',index=False);dump(summary/'validation_hyperparameters.json',params)
        del pred,model;gc.collect()
    result=pd.DataFrame(results).sort_values(['macro_f1','model'],ascending=[False,True]);result.to_csv(summary/'training_only_validation.csv',index=False)
    dump(summary/'selection_result.json',dict(winner=result.iloc[0].model,selection_metric='macro_f1',tie_break='alphabetical model name',historical_selection_not_rewritten=True,official_test_scored=False,features=features,seed=42))
    # Only summary goes back to ChatGPT. Keep full row manifests for the release.
    shutil.make_archive(str(OUT/'reviewer_output'),'zip',root_dir=summary)
    print(result.to_string(index=False));print('Full manifests:',mdir);print('Return:',OUT/'reviewer_output.zip')

if __name__=='__main__':
    run(train_df,test_df,globals())
