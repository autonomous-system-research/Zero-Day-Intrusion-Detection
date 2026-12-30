"""IEEE TCE revision: partition counts, duplicate checks, grouped sensitivity.

Run after Cell 11 (preprocessing functions) of multi_IoMT(1).ipynb:
    %run -i /content/iomt_partition_integrity_audit.py
No modification of train_df or test_df; no test-based model/alpha tuning.
The grouped sensitivity is explicitly retrospective: training-source rows
sharing groups with the fixed official test partition are removed.
"""
import gc
import json
import re
import shutil
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             matthews_corrcoef, roc_auc_score, average_precision_score)
from lightgbm import LGBMClassifier

SEED = 42
ALPHA = 0.05
CLASSES = ['Benign', 'DDoS', 'DoS', 'MQTT', 'Recon', 'Spoofing']
NEAR_IQR_FRACTION = 0.01  # fixed diagnostic tolerance, not optimized
BATCH = 100_000
OUT = Path('/content/iomt_integrity_audit')

# OPTIONAL: ONLY set these if provenance is verified from original records.
# A capture ID is preferable. Use one verified grouping level, not a class
# label or a row number. Composite columns can disambiguate session IDs,
# e.g. ['capture_id', 'session_id']; this then groups at the session level.
GROUP_COLUMNS = []
# Alternatively provide TWO CSV manifests, each with row_id (0-based loaded
# dataframe row position), label, group_id. Group IDs must have the same
# meaning across train/test; verify row alignment against original records.
TRAIN_GROUP_MANIFEST = None
TEST_GROUP_MANIFEST = None
# If absolute timestamps are available but not group identifiers, set a
# verified comparable time column (e.g. 'Timestamp'). It must be a datetime
# string or a datetime dtype, NOT IAT, duration, relative or numeric time.
TIME_COLUMN = None
RUN_SENSITIVITY = True

# Counts from supplementary Table I (class order CLASSES), used to check
# the reconstructed audit split. Counts alone cannot establish row identity.
AUDIT_EXPECTED = {
 'Benign': ([0,209715,209715,52588,20745,3209], [0,209715,209715,52588,20745,3210]),
 'DDoS': ([38546,0,209715,52588,20745,3210], [38547,0,209715,52588,20745,3209]),
 'DoS': ([38546,209715,0,52588,20745,3210], [38547,209715,0,52588,20745,3209]),
 'MQTT': ([38546,209715,209715,0,20745,3210], [38547,209715,209715,0,20745,3209]),
 'Recon': ([38546,209715,209715,52588,0,3210], [38547,209715,209715,52588,0,3209]),
 'Spoofing': ([38546,209715,209715,52588,20745,0], [38547,209715,209715,52588,20745,0]),
}


def metadata_candidate(col):
    s = re.sub(r'[^a-z0-9]', '', str(col).lower())
    return (any(k in s for k in ('capture', 'pcap', 'session', 'device', 'timestamp',
                                'datetime', 'filename', 'fileid', 'flowid', 'srcip',
                                'dstip', 'sourceip', 'destinationip', 'srcmac', 'dstmac',
                                'srcport', 'dstport', 'sourceport', 'destinationport'))
            or s in {'time','date','srcaddr','dstaddr','sourceaddress','destinationaddress',
                     'ipaddress','macaddress','sourcefile','traceid','tracefile','starttime',
                     'endtime','flowstart','flowend'})


def inventory(train, test, features):
    rows = []
    schemas = []
    for split, frame, folder in [('train',train,TRAIN_DIR), ('test',test,TEST_DIR)]:
        for c in CLASSES:
            path = find_class_file(folder,c)
            n = int((frame['label'] == c).sum())
            cols = []
            err = ''
            try:
                if path.suffix.lower() == '.csv':
                    cols = pd.read_csv(path, nrows=0).columns.tolist()
                elif path.suffix.lower() in {'.xlsx','.xls'}:
                    cols = pd.read_excel(path,nrows=0).columns.tolist()
                elif path.suffix.lower() == '.parquet':
                    import pyarrow.parquet as pq
                    cols = pq.ParquetFile(path).schema.names
            except Exception as e:
                err = repr(e)
            rows.append(dict(split=split, traffic_class=c, filename=path.name,
                             loaded_rows=n, excel_row_limit_flag=(path.suffix.lower() in {'.xlsx','.xls'} and n==1048575),
                             raw_header_count=len(cols), raw_header_error=err,
                             potential_provenance_columns=' | '.join(map(str,filter(metadata_candidate,cols))),
                             raw_headers=' | '.join(map(str,cols))))
        for c in features:
            s=frame[c]
            schemas.append(dict(split=split,column=c,dtype=str(s.dtype),missing=int(s.isna().sum()),
                                possible_provenance=metadata_candidate(c),
                                unique_nonmissing=int(s.nunique()) if metadata_candidate(c) else None))
    pd.DataFrame(rows).to_csv(OUT/'source_inventory.csv',index=False)
    pd.DataFrame(schemas).to_csv(OUT/'feature_schema.csv',index=False)


def fingerprint_groups(train,test,features):
    """64-bit pandas row fingerprints on notebook-loaded predictor values.
    Exact hashes are not raw-file checksums; no labels included.
    Near: identical grid cells on ALL predictors. Numeric grid width is
    1% of train-source IQR; zero-IQR, nonnumeric and nonfinite values
    retain exact matching. Same-bin test is conservative at bin boundaries.
    """
    steps={}
    numeric={c: pd.api.types.is_numeric_dtype(train[c]) and
                 pd.api.types.is_numeric_dtype(test[c]) for c in features}
    for c in features:
        step=0.0
        if numeric[c]:
            v=train[c].to_numpy(dtype=np.float64,na_value=np.nan)
            finite=v[np.isfinite(v)]
            if finite.size:
                lo,hi=np.quantile(finite,[.25,.75]); step=float((hi-lo)*NEAR_IQR_FRACTION)
                if not np.isfinite(step) or step<=0: step=0.0
            del v,finite
        steps[c]=step
    pd.DataFrame([dict(feature=c,numeric=numeric[c],grid_width=steps[c]) for c in features]).to_csv(OUT/'near_duplicate_grid.csv',index=False)
    hashes={}
    for kind in ['exact','near_grid']:
        out=np.empty(len(train)+len(test),dtype=np.uint64)
        offset=0
        for frame in [train,test]:
            for start in range(0,len(frame),BATCH):
                end=min(start+BATCH,len(frame)); block={}
                for c in features:
                    s=frame[c].iloc[start:end]
                    if numeric[c]:
                        v=s.to_numpy(dtype=np.float64,na_value=np.nan,copy=True)
                        # Canonicalize NaN and signed zero. Numeric flow features
                        # must be representable without losing integer precision.
                        if pd.api.types.is_integer_dtype(s.dtype) and np.any(np.abs(v)>2**53):
                            raise ValueError(f'Integer feature {c} exceeds float64 exact precision')
                        v[np.isnan(v)]=np.nan
                        if kind=='near_grid' and steps[c]>0:
                            m=np.isfinite(v)
                            with np.errstate(over='ignore',invalid='ignore'):
                                z=v[m]/steps[c]
                            if not np.isfinite(z).all():
                                raise ValueError(f'Grid overflow in {c}; inspect feature scale')
                            v[m]=np.rint(z)
                        v[v==0]=0.0
                        block[c]=v
                    else:
                        # Preserve actual string vs missing distinction via pandas
                        # string dtype; use same canonical dtype for both partitions.
                        block[c]=s.astype('string').array
                out[offset+start:offset+end]=pd.util.hash_pandas_object(pd.DataFrame(block),index=False).to_numpy(dtype=np.uint64)
            offset+=len(frame)
        # Dense IDs make pairwise overlap calculations inexpensive.
        codes,unique=pd.factorize(out,sort=False)
        hashes[kind]=codes.astype(np.int32)
        print(f'{kind}: {len(unique):,} distinct signatures',flush=True)
        del codes,unique,out
        gc.collect()
    return hashes


def verified_provenance(train,test):
    if bool(TRAIN_GROUP_MANIFEST)!=bool(TEST_GROUP_MANIFEST):
        raise ValueError('Provide both provenance manifests or neither.')
    if sum([bool(GROUP_COLUMNS),bool(TRAIN_GROUP_MANIFEST),bool(TIME_COLUMN)])>1:
        raise ValueError('Choose one verified provenance mechanism.')
    if TRAIN_GROUP_MANIFEST:
        ids=[]
        for path,frame in [(TRAIN_GROUP_MANIFEST,train),(TEST_GROUP_MANIFEST,test)]:
            m=pd.read_csv(path,dtype={'group_id':'string','label':'string'})
            if len(m)!=len(frame) or not np.array_equal(m['row_id'].to_numpy(),np.arange(len(frame))):
                raise ValueError('Manifest row_id must match loaded row positions exactly.')
            if not np.array_equal(m['label'].astype(str).to_numpy(),frame['label'].astype(str).to_numpy()):
                raise ValueError('Manifest label mismatch.')
            if m['group_id'].isna().any() or m['group_id'].str.strip().eq('').any():
                raise ValueError('Incomplete group IDs.')
            ids.append(m['group_id'])
        codes,_=pd.factorize(pd.concat(ids,ignore_index=True),sort=False)
        return 'verified_manifest_group',codes.astype(np.int32),None
    if GROUP_COLUMNS:
        ids=[]
        for frame in [train,test]:
            block=frame[GROUP_COLUMNS].astype('string')
            if block.isna().any().any() or block.apply(lambda s:s.str.strip().eq('').any()).any():
                raise ValueError('Incomplete provenance columns.')
            ids.append(pd.util.hash_pandas_object(block,index=False).to_numpy(dtype=np.uint64))
        codes,_=pd.factorize(np.concatenate(ids),sort=False)
        return 'verified_column_group',codes.astype(np.int32),None
    if TIME_COLUMN:
        ts=[]
        for frame in [train,test]:
            s=frame[TIME_COLUMN]
            if pd.api.types.is_numeric_dtype(s):
                raise ValueError('Numeric time requires explicit conversion to verified absolute timestamps.')
            t=pd.to_datetime(s,utc=True,errors='coerce')
            if t.isna().any(): raise ValueError('Missing/unparseable timestamps.')
            ts.append(t.astype('int64').to_numpy())
        return 'verified_chronological',None,np.concatenate(ts)
    return 'near_grid_proxy',None,None


def add_counts(rows,protocol,holdout,parts,y):
    for name,idx in parts.items():
        counts=np.bincount(y[idx],minlength=len(CLASSES))
        for c,n in zip(CLASSES,counts):
            rows.append(dict(protocol=protocol,held_out=holdout,partition=name,traffic_class=c,n=int(n)))


def duplicates(protocol,holdout,parts,groups,y,within,across):
    # Directional pairwise overlap: count target rows with >=1 matching
    # signature in source; not number of matching pairs.
    for kind,g in groups.items():
        present={}; local={}
        size=int(g.max())+1
        for name,idx in parts.items():
            gi=g[idx]; unique,counts=np.unique(gi,return_counts=True)
            present[name]=np.zeros(size,dtype=bool); present[name][unique]=True
            local[name]=gi
            within.append(dict(protocol=protocol,held_out=holdout,signature=kind,partition=name,
                               n=len(idx),unique_signatures=len(unique),excess_rows=len(idx)-len(unique),
                               rows_in_repeated_signatures=int(counts[counts>1].sum()),
                               repeated_signature_groups=int((counts>1).sum())))
        for a,b in combinations(parts,2):
            shared=int(np.count_nonzero(present[a]&present[b]))
            for source,target in [(a,b),(b,a)]:
                hit=present[source][local[target]]
                n=len(hit); nmatch=int(hit.sum())
                across.append(dict(protocol=protocol,held_out=holdout,signature=kind,source=source,target=target,
                                   target_class='ALL',n_target=n,n_matched=nmatch,matched_rate=nmatch/n if n else np.nan,
                                   shared_signatures=shared))
                target_y=y[parts[target]]
                counts=np.bincount(target_y,minlength=len(CLASSES))
                matches=np.bincount(target_y[hit],minlength=len(CLASSES))
                for c,nn,mm in zip(CLASSES,counts,matches):
                    across.append(dict(protocol=protocol,held_out=holdout,signature=kind,source=source,target=target,
                                       target_class=c,n_target=int(nn),n_matched=int(mm),
                                       matched_rate=float(mm/nn) if nn else np.nan,shared_signatures=None))
        del present,local


def split_original(known,y):
    return train_test_split(known,test_size=.20,stratify=y[known],random_state=SEED)


def split_audit_reconstructed(known,y):
    # This order reproduces the published Table I class counts with seed 42.
    rem,audit=train_test_split(known,test_size=.20,stratify=y[known],random_state=SEED)
    fit,cal=train_test_split(rem,test_size=.25,stratify=y[rem],random_state=SEED)
    return fit,cal,audit


def grouped_fit_cal(idx,g,y):
    """Allocate whole groups, targeting 20% calibration per known class.
    Candidate allocations use only training labels/counts, never model/test
    metrics. Return None if no feasible allocation among fixed trials.
    """
    unique,inv=np.unique(g[idx],return_inverse=True)
    n=len(unique)
    if n<2: return None
    cls_counts=np.bincount(inv*len(CLASSES)+y[idx],minlength=n*len(CLASSES)).reshape(n,len(CLASSES))
    totals=cls_counts.sum(axis=0); active=totals>0
    if np.any((cls_counts[:,active]>0).sum(axis=0)<2): return None
    rng=np.random.default_rng(SEED)
    best=None; best_loss=np.inf
    # For many groups the first 8 random allocations suffice as diagnostics;
    # for few/unequal groups try more. Require nonempty fit/cal for each class.
    trials=8 if n>=10000 else 128
    for _ in range(trials):
        if n<=20:
            # Vary number of calibration groups to allow uneven capture sizes.
            k=int(rng.integers(1,n))
        else:
            k=max(1,min(n-1,round(.2*n)))
        sel=rng.choice(n,size=k,replace=False)
        cc=cls_counts[sel].sum(axis=0)
        if np.any(cc[active]==0) or np.any(cc[active]==totals[active]): continue
        loss=float(np.mean(np.abs(cc[active]/totals[active]-.2)))
        if loss<best_loss: best_loss=loss; best=sel.copy()
    if best is None: return None
    selected=np.zeros(n,dtype=bool); selected[best]=True
    mask=selected[inv]
    # Randomize within partitions as in the original notebook, while keeping
    # group membership fixed (MI sampling can depend on row order).
    fit=rng.permutation(idx[~mask]); cal=rng.permutation(idx[mask])
    assert not np.intersect1d(g[fit],g[cal]).size
    return fit,cal


def chronological_fit_cal(idx,t,y):
    # Strict earlier/later split, never split rows sharing a boundary time.
    order=idx[np.argsort(t[idx],kind='stable')]; v=t[order]
    if len(order)<2: return None
    p=min(len(order)-1,max(1,int(.8*len(order))))
    cuts=np.unique([np.searchsorted(v,v[p],side='left'),np.searchsorted(v,v[p],side='right')])
    classes=set(y[idx]); candidates=[]
    for cut in cuts:
        if 0<cut<len(order) and set(y[order[:cut]])==classes and set(y[order[cut:]])==classes:
            candidates.append(int(cut))
    if not candidates:return None
    cut=min(candidates,key=lambda x:abs(x/len(order)-.8))
    return order[:cut],order[cut:]


def model_config():
    return LGBMClassifier(n_estimators=300,learning_rate=.05,num_leaves=31,
                          subsample=.9,colsample_bytree=.9,class_weight='balanced',
                          n_jobs=-1,random_state=SEED,verbosity=-1)


def predict_metrics(task,holdout,train,test,fit,cal,test_global,features,y,nt):
    # No provenance columns newly injected into the predictor matrix.
    yf=train['label'].iloc[fit]
    yt=test['label'].astype(str).to_numpy()
    if task=='binary': yf=(yf!='Benign').astype(int)
    raw=train[features].iloc[fit]
    selected,_=select_top_features(raw,yf,k=15,sample_size=200_000,seed=SEED)
    pp=build_preprocessor(raw[selected]); Xf=np.asarray(pp.fit_transform(raw[selected]))
    # Original closed/binary code uses preprocessor output without explicit
    # float32 conversion; open-set notebook casts to float32.
    if task=='open_set': Xf=Xf.astype(np.float32,copy=False)
    m=model_config().fit(Xf,yf)
    del Xf,raw
    gc.collect()
    Xt=np.asarray(pp.transform(test[selected]))
    if task=='open_set': Xt=Xt.astype(np.float32,copy=False)
    p=m.predict_proba(Xt); classes=np.asarray(m.classes_)
    del Xt
    if task!='open_set':
        truth=(yt!='Benign').astype(int) if task=='binary' else yt
        pred=classes[p.argmax(axis=1)]
        out=dict(accuracy=accuracy_score(truth,pred),balanced_accuracy=balanced_accuracy_score(truth,pred),
                 macro_f1=f1_score(truth,pred,average='macro',zero_division=0),mcc=matthews_corrcoef(truth,pred))
        if task=='binary':
            out.update(attack_f1=f1_score(truth,pred,zero_division=0),roc_auc=roc_auc_score(truth,p[:,list(classes).index(1)]),
                       benign_far=float(np.mean(pred[truth==0]==1)),attack_miss_rate=float(np.mean(pred[truth==1]==0)))
    else:
        yc=train['label'].iloc[cal].to_numpy()
        Xc=np.asarray(pp.transform(train[selected].iloc[cal]),dtype=np.float32)
        pc=m.predict_proba(Xc); del Xc
        pv=np.empty(p.shape,dtype=np.float32)
        for j,c in enumerate(classes):
            scores=np.sort(1.-pc[yc==c,j]); assert len(scores)>0
            pv[:,j]=(1.+len(scores)-np.searchsorted(scores,1.-p[:,j],side='left'))/(len(scores)+1.)
        accepted=pv>ALPHA; rejection=~accepted.any(axis=1)
        pred=np.full(len(test),'Unknown',dtype=object)
        pred[~rejection]=classes[np.argmax(np.where(accepted[~rejection],p[~rejection],-1),axis=1)]
        u=yt==holdout; known=~u; truth=np.where(u,'Unknown',yt)
        covered=np.zeros(len(test),dtype=bool)
        for j,c in enumerate(classes): covered[yt==c]=accepted[yt==c,j]
        novelty=1.-pv.max(axis=1)
        out=dict(accuracy=accuracy_score(truth,pred),macro_f1=f1_score(truth,pred,labels=list(classes)+['Unknown'],average='macro',zero_division=0),
                 known_macro_f1=f1_score(truth[known],pred[known],labels=list(classes),average='macro',zero_division=0),
                 unknown_recall=float(rejection[u].mean()),unknown_precision=float(u[rejection].mean()) if rejection.any() else np.nan,
                 known_rejection=float(rejection[known].mean()),known_coverage=float(covered[known].mean()),
                 ood_auroc=roc_auc_score(u,novelty),ood_ap=average_precision_score(u,novelty))
    out['selected_features']=' | '.join(selected)
    return out


def sensitivity(train,test,features,y,nt,all_train,test_idx,groups,mode,t,counts):
    records=[]; removal=[]
    g=groups.get(mode if mode in groups else 'near_grid') if t is None else None
    if t is None:
        test_present=np.zeros(int(g.max())+1,dtype=bool); test_present[g[test_idx]]=True
        keep=~test_present[g[all_train]]
    else:
        # Strict chronological relation with the fixed official test set.
        keep=t[all_train]<t[test_idx].min()
    clean=all_train[keep]
    for c in CLASSES:
        j=CLASSES.index(c); n0=int((y[all_train]==j).sum()); n1=int((y[clean]==j).sum())
        removal.append(dict(grouping=mode,traffic_class=c,original_train=n0,retained_train=n1,removed_train=n0-n1))
    pd.DataFrame(removal).to_csv(OUT/'group_purge_counts.csv',index=False)
    tasks=[('closed_set','NONE'),('binary','NONE')]+[('open_set',c) for c in CLASSES if c!='Benign']
    for task,h in tasks:
        active=all_train if h=='NONE' else all_train[y[all_train]!=CLASSES.index(h)]
        eligible=clean if h=='NONE' else clean[y[clean]!=CLASSES.index(h)]
        base=dict(task=task,held_out=h,grouping=mode,original_train_n=len(active),retained_train_n=len(eligible),test_n=len(test_idx))
        print(f'Group sensitivity {task} {h}: {len(eligible):,}/{len(active):,} rows retained',flush=True)
        fit=eligible; cal=np.array([],dtype=np.int64)
        reason=None
        if len(eligible)==0 or set(y[eligible])!=set(y[active]):
            reason='At least one required class absent after group/time purge.'
        elif task=='open_set':
            split=grouped_fit_cal(eligible,g,y) if t is None else chronological_fit_cal(eligible,t,y)
            if split is None: reason='No feasible class-complete disjoint fit/calibration split found.'
            else: fit,cal=split
        if reason:
            records.append(dict(**base,status='not_feasible',reason=reason))
        else:
            if t is None:
                assert not test_present[g[fit]].any() and not test_present[g[cal]].any()
                if len(cal): assert not np.intersect1d(g[fit],g[cal]).size
            else:
                assert t[fit].max()<t[test_idx].min()
                if len(cal): assert t[fit].max()<t[cal].min() and t[cal].max()<t[test_idx].min()
            add_counts(counts,'sensitivity_'+task,h,{'fit':fit,'calibration':cal,'test':test_idx},y)
            # Closed/binary no need to refit if the partition is exactly the
            # original official train/test, and no chronological constraint
            # changed membership.
            if task!='open_set' and len(fit)==len(active):
                records.append(dict(**base,status='unchanged',reason='No train/test groups removed; original result applies.',fit_n=len(fit),cal_n=0))
            else:
                try:
                    metrics=predict_metrics(task,h,train,test,fit,cal,test_idx,features,y,nt)
                    records.append(dict(**base,status='completed',fit_n=len(fit),cal_n=len(cal),**metrics))
                except Exception as e:
                    # Do not silently omit any failed run.
                    records.append(dict(**base,status='error',fit_n=len(fit),cal_n=len(cal),reason=repr(e)))
                    print('Sensitivity error:',repr(e),flush=True)
        pd.DataFrame(records).to_csv(OUT/'grouped_sensitivity.csv',index=False)
        pd.DataFrame(counts).to_csv(OUT/'partition_class_counts.csv',index=False)
        gc.collect()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    train=train_df; test=test_df
    features=[c for c in train.columns if c!='label']
    assert set(features)==set(test.columns)-{'label'} and len(features)==len(set(features))
    nt=len(train); all_train=np.arange(nt); test_idx=np.arange(nt,nt+len(test))
    labels=pd.concat([train['label'],test['label']],ignore_index=True)
    y=pd.Categorical(labels,categories=CLASSES).codes.astype(np.int64)
    assert (y>=0).all() and set(y[all_train])==set(range(6)) and set(y[test_idx])==set(range(6))
    inventory(train,test,features)
    print('Loaded schema:',features,flush=True)
    print('Possible provenance fields:',[c for c in features if metadata_candidate(c)],flush=True)
    groups=fingerprint_groups(train,test,features)
    mode,verified,t=verified_provenance(train,test)
    if verified is not None:groups[mode]=verified
    print('Sensitivity grouping:',mode,flush=True)
    info=dict(seed=SEED,alpha=ALPHA,near_grid_iqr_fraction=NEAR_IQR_FRACTION,
              grouping=mode,group_columns=GROUP_COLUMNS,time_column=TIME_COLUMN,
              manifests_used=bool(TRAIN_GROUP_MANIFEST),n_features=len(features),
              exact_scope='All notebook-loaded predictor columns, after original loader downcasting, labels excluded; 64-bit fingerprints.',
              near_scope='Same grid cell on all predictors; positive numeric train IQR*0.01, zero IQR/non-numeric exact. Boundary-sensitive; not exhaustive distance search.',
              audit_scope='Reconstructed seed-42 audit-first split (20% audit, then 25% of remainder calibration); matches published counts if audit_count_check.csv confirms. Row identities not independently verified.',
              sensitivity_scope='Retrospective fixed-test group purge; fit and calibration group-disjoint, or chronological if verified timestamps. Proxy groups are not capture/device/session IDs. Removal can change training support; not a causal estimate of leakage.',
              provenance_scope='Class-merged file names and row order alone are not treated as capture/session/device IDs or chronology.')
    if t is not None:
        info['train_time_min']=str(pd.to_datetime(t[all_train].min(),utc=True));info['train_time_max']=str(pd.to_datetime(t[all_train].max(),utc=True));info['test_time_min']=str(pd.to_datetime(t[test_idx].min(),utc=True));info['test_time_max']=str(pd.to_datetime(t[test_idx].max(),utc=True))
    (OUT/'audit_metadata.json').write_text(json.dumps(info,indent=2))
    counts=[]; within=[]; across=[]; audit_checks=[]
    official={'fit':all_train,'test':test_idx}
    add_counts(counts,'closed_binary_official','NONE',official,y)
    duplicates('closed_binary_official','NONE',official,groups,y,within,across)
    # Binary counts explicitly recorded; duplicate results are identical to
    # the six-class official split (labels are excluded from fingerprints).
    binary=[]
    for name,idx in official.items():
        n=int((y[idx]==0).sum());binary.extend([dict(partition=name,label='Benign',n=n),dict(partition=name,label='Attack',n=len(idx)-n)])
    pd.DataFrame(binary).to_csv(OUT/'binary_class_counts.csv',index=False)
    for h in CLASSES:
        print('Auditing partitions:',h,flush=True)
        known=all_train[y[all_train]!=CLASSES.index(h)]
        fit,cal=split_original(known,y)
        p={'fit':fit,'calibration':cal,'test':test_idx}
        add_counts(counts,'primary_80_20',h,p,y);duplicates('primary_80_20',h,p,groups,y,within,across)
        f,c,a=split_audit_reconstructed(known,y)
        p={'fit':f,'calibration':c,'audit':a,'test':test_idx}
        add_counts(counts,'audit_60_20_20_reconstructed',h,p,y);duplicates('audit_60_20_20_reconstructed',h,p,groups,y,within,across)
        ec,ea=AUDIT_EXPECTED[h]
        oc=np.bincount(y[c],minlength=6);oa=np.bincount(y[a],minlength=6)
        for j,cls in enumerate(CLASSES):
            audit_checks.append(dict(held_out=h,traffic_class=cls,cal_observed=int(oc[j]),cal_published=ec[j],audit_observed=int(oa[j]),audit_published=ea[j],match=bool(oc[j]==ec[j] and oa[j]==ea[j])))
        del fit,cal,f,c,a,p
        gc.collect()
    pd.DataFrame(counts).to_csv(OUT/'partition_class_counts.csv',index=False)
    pd.DataFrame(within).to_csv(OUT/'within_partition_duplicates.csv',index=False)
    pd.DataFrame(across).to_csv(OUT/'cross_partition_duplicates.csv',index=False)
    pd.DataFrame(audit_checks).to_csv(OUT/'audit_count_check.csv',index=False)
    print('Audit counts reproduce published Table I:',all(x['match'] for x in audit_checks),flush=True)
    # Summary of exact matching rows with same vs different labels across
    # official split. A feature duplicate is not evidence of shared capture.
    ex=groups['exact']; src=ex[all_train]; tar=ex[test_idx]
    masks=np.zeros(int(ex.max())+1,dtype=np.uint8)
    np.bitwise_or.at(masks,src,(1<<y[all_train]).astype(np.uint8))
    bits=masks[tar]; truebit=(1<<y[test_idx]).astype(np.uint8)
    same=(bits&truebit)!=0; different=(bits & (~truebit))!=0
    x=[]
    for j,c in enumerate(CLASSES):
        ix=y[test_idx]==j
        x.append(dict(test_class=c,n=int(ix.sum()),exact_any_train=int((ix&(bits!=0)).sum()),
                      exact_same_class=int((ix&same).sum()),exact_other_class=int((ix&different).sum())))
    pd.DataFrame(x).to_csv(OUT/'official_exact_label_overlap.csv',index=False)
    # Exact duplicate rows are included in same-grid counts. Report the
    # additional same-grid hits, not simply a count of duplicate pairs.
    a=pd.DataFrame(across); a=a[(a.protocol=='closed_binary_official')&(a.source=='fit')&(a.target=='test')]
    print('\nOfficial train -> test duplicate overlap:')
    print(a[['signature','target_class','n_target','n_matched','matched_rate']].to_string(index=False))
    if RUN_SENSITIVITY:
        sensitivity(train,test,features,y,nt,all_train,test_idx,groups,mode,t,counts)
    shutil.make_archive(str(OUT),'zip',root_dir=OUT)
    print('\nResults saved:',str(OUT)+'.zip',flush=True)


if __name__=='__main__':
    main()
