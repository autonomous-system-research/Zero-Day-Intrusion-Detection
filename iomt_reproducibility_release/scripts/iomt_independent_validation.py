"""Independent WUSTL-EHMS-2020 replication. Run in Colab CPU.
No original CIC data required. No cross-dataset feature mapping or tuning.
"""
import argparse, hashlib, json, shutil, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import sklearn
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, confusion_matrix

URL='https://www.cse.wustl.edu/~jain/ehms/ftp/wustl-ehms-2020_with_attacks_categories.csv'
FILE='wustl-ehms-2020_with_attacks_categories.csv'
SEED=42; ALPHA=.05
# Positive allowlist of network statistics only: no biometric, label, MAC/IP,
# address/port, flags, packet index or transaction ID fields.
CANDIDATES='SrcBytes DstBytes TotPkts TotBytes sMaxPktSz dMaxPktSz sMinPktSz dMinPktSz SrcLoad DstLoad Load Dur Rate SrcGap DstGap SIntPkt DIntPkt SIntPktAct DIntPktAct SrcJitter DstJitter Loss pLoss pSrcLoss pDstLoss'.split()
LABELS=['Benign','Data Alteration','Spoofing']

def norm(s): return ''.join(c for c in str(s).lower() if c.isalnum())

def ccr(p, scores):
    v=np.column_stack([(1+len(s)-np.searchsorted(s,1-p[:,j],side='left'))/(len(s)+1) for j,s in enumerate(scores)]).astype(np.float32)
    a=v>ALPHA
    return v,a

def run(path,out):
    path=Path(path); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        try: urllib.request.urlretrieve(URL,path)
        except Exception as e: raise RuntimeError(f'Download failed: {e}. Download the publisher CSV in your browser and upload it to {path}; then rerun.') from e
    df=pd.read_csv(path,low_memory=False); lookup={norm(c):c for c in df.columns}
    if len(lookup)!=len(df.columns): raise ValueError('Ambiguous normalized headers')
    if 'attackcategory' not in lookup: raise ValueError(f'Attack Category absent: {df.columns.tolist()}')
    lab=df[lookup['attackcategory']].astype(str).map(norm)
    y=lab.map({'normal':'Benign','benign':'Benign','spoofing':'Spoofing','dataalteration':'Data Alteration','datainjection':'Data Alteration'})
    if y.isna().any() or set(y)!=set(LABELS): raise ValueError(f'Unexpected category values: {lab.value_counts().to_dict()}')
    if len(df)!=16318 or y.value_counts().to_dict()!={'Benign':14272,'Spoofing':1124,'Data Alteration':922}: raise ValueError(f'Unexpected provider file counts: {y.value_counts().to_dict()}')
    if 'label' in lookup:
        binary=pd.to_numeric(df[lookup['label']],errors='coerce')
        if binary.isna().any() or not np.array_equal(binary.to_numpy(),(y!='Benign').astype(int).to_numpy()): raise ValueError('Binary/category labels disagree')
    missing=[c for c in CANDIDATES if norm(c) not in lookup]
    if missing: raise ValueError(f'Expected network fields missing: {missing}; actual columns: {df.columns.tolist()}')
    cols=[lookup[norm(c)] for c in CANDIDATES]
    X=df[cols].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    if X.notna().sum().min()==0: raise ValueError('Entirely nonnumeric/missing candidate feature')
    # Exact feature-vector groups, using only the 25 prespecified input candidates.
    # No labels/IDs in the fingerprint. Grouped cross-validation is NOT session CV.
    groups=pd.util.hash_pandas_object(X,index=False).to_numpy()
    y=y.to_numpy(); fold=np.full(len(y),-1)
    for i,(_,te) in enumerate(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED).split(X,y,groups)):
        fold[te]=i
    assert np.all(fold>=0)
    assert pd.DataFrame({'g':groups,'f':fold}).groupby('g').f.nunique().max()==1
    metrics=[]; counts=[]; coverage=[]; ranks=[]; conf=[]; predictions=[]; overlap=[]
    for hold in LABELS[1:]:
        for f in range(5):
            fit=np.flatnonzero((fold!=f)&(fold!=(f+1)%5)&(y!=hold)); cal=np.flatnonzero((fold==(f+1)%5)&(y!=hold)); te=np.flatnonzero(fold==f)
            known_classes=sorted(set(LABELS)-{hold})
            if set(y[fit])!=set(known_classes) or set(y[cal])!=set(known_classes) or set(y[te])!=set(LABELS): raise ValueError(f'Missing class in prespecified fold {f}, {hold}; inspect source without choosing a new split based on scores')
            for role,ix in [('fit',fit),('calibration',cal),('test',te)]:
                for c in LABELS: counts.append(dict(held_out=hold,fold=f,partition=role,label=c,n=int((y[ix]==c).sum())))
            for a,b in [(fit,cal),(fit,te),(cal,te)]: assert not np.intersect1d(groups[a],groups[b]).size
            # Remove constant/all-missing columns in fit only, rank using fit only.
            viable=[c for c in cols if X.iloc[fit][c].nunique(dropna=True)>1]
            if len(viable)<15: raise ValueError(f'Only {len(viable)} varying network inputs in fit; cannot reproduce 15-feature design')
            imp=SimpleImputer(strategy='median'); xf=imp.fit_transform(X.iloc[fit][viable]).astype(np.float32)
            mi=mutual_info_classif(xf,y[fit],random_state=SEED)
            order=np.argsort(-mi,kind='stable'); sel=order[:15]; features=[viable[j] for j in sel]
            for rank,j in enumerate(order,1): ranks.append(dict(held_out=hold,fold=f,rank=rank,feature=viable[j],mi=float(mi[j]),selected=rank<=15))
            xc=imp.transform(X.iloc[cal][viable]).astype(np.float32)[:,sel]; xt=imp.transform(X.iloc[te][viable]).astype(np.float32)[:,sel]; xf=xf[:,sel]
            # Report selected/preprocessed-vector collisions, which may appear after projection.
            hh=[pd.util.hash_pandas_object(pd.DataFrame(a),index=False).to_numpy() for a in [xf,xc,xt]]
            for a,b in [(0,1),(0,2),(1,2)]: overlap.append(dict(held_out=hold,fold=f,source=['fit','calibration','test'][a],target=['fit','calibration','test'][b],target_n=len(hh[b]),target_rows_matching_source=int(np.isin(hh[b],np.unique(hh[a])).sum())))
            model=lgb.LGBMClassifier(n_estimators=300,learning_rate=.05,num_leaves=31,subsample=.9,colsample_bytree=.9,class_weight='balanced',random_state=SEED,n_jobs=2,verbosity=-1).fit(xf,y[fit])
            assert list(model.classes_)==known_classes
            pc=model.predict_proba(xc); pt=model.predict_proba(xt)
            assert np.isfinite(pc).all() and np.isfinite(pt).all() and np.allclose(pc.sum(1),1) and np.allclose(pt.sum(1),1)
            scores=[np.sort(1-pc[y[cal]==c,j]) for j,c in enumerate(known_classes)]
            v,a=ccr(pt,scores); reject=~a.any(1)
            pred=np.where(reject,'Unknown',np.array(known_classes)[np.argmax(np.where(a,pt,-1),axis=1)])
            truth=y[te]; u=truth==hold; k=~u; benign=truth=='Benign'; attack=k&~benign
            knowncov=np.zeros(len(te),bool)
            for j,c in enumerate(known_classes):
                m=truth==c; knowncov[m]=a[m,j]
                coverage.append(dict(held_out=hold,fold=f,label=c,cal_n=len(scores[j]),test_n=int(m.sum()),coverage=float(a[m,j].mean()),rejection=float(reject[m].mean())))
            score=1-v.max(1)
            metrics.append(dict(held_out=hold,fold=f,fit_n=len(fit),cal_n=len(cal),test_n=len(te),unknown_n=int(u.sum()),unknown_recall=float(reject[u].mean()),unknown_precision=float(u[reject].mean()) if reject.any() else np.nan,known_rejection=float(reject[k].mean()),benign_rejection=float(reject[benign].mean()),benign_to_attack=float((~np.isin(pred[benign],['Unknown','Benign'])).mean()),known_attack_rejection=float(reject[attack].mean()),ood_auroc=roc_auc_score(u,score),ood_ap=average_precision_score(u,score),known_coverage=float(knowncov[k].mean()),known_macro_f1=f1_score(truth[k],pred[k],labels=known_classes,average='macro',zero_division=0),unknown_to_attack=float((~np.isin(pred[u],['Unknown','Benign'])).mean()),unknown_to_benign=float((pred[u]=='Benign').mean())))
            for t in LABELS:
                for p in known_classes+['Unknown']: conf.append(dict(held_out=hold,fold=f,true_label=t,predicted=p,n=int(((truth==t)&(pred==p)).sum())))
            for ii,i in enumerate(te): predictions.append(dict(held_out=hold,fold=f,row=int(i),true_label=truth[ii],predicted=pred[ii],novelty_score=float(score[ii]),covered=bool(knowncov[ii]) if k[ii] else None))
            print(metrics[-1],flush=True)
    for name,rows in [('fold_metrics',metrics),('partition_counts',counts),('class_coverage',coverage),('mi_rankings',ranks),('confusion',conf),('predictions',predictions),('projected_overlap',overlap)]: pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    m=pd.DataFrame(metrics); m.groupby('held_out').agg({c:['mean','std'] for c in ['unknown_recall','unknown_precision','known_rejection','benign_rejection','benign_to_attack','ood_auroc','ood_ap','known_coverage','known_macro_f1','unknown_to_attack','unknown_to_benign']}).to_csv(out/'fold_summary.csv')
    pd.DataFrame({'row':np.arange(len(y)),'label':y,'fold':fold,'candidate_hash':groups}).to_csv(out/'fold_manifest.csv',index=False)
    (out/'metadata.json').write_text(json.dumps(dict(source=URL,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source_rows=len(y),candidate_features=cols,excluded_columns=[c for c in df if c not in cols],counts=pd.Series(y).value_counts().to_dict(),n_groups=len(np.unique(groups)),seed=SEED,alpha=ALPHA,lightgbm=lgb.__version__,sklearn=sklearn.__version__,note='Independent within-dataset replication; exact candidate-feature groups; five cyclic 60/20/20 folds. No cross-dataset model transfer or verified session independence.'),indent=2))
    print(shutil.make_archive(str(out),'zip',root_dir=out))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--csv',default='/content/'+FILE); p.add_argument('--out',default='/content/iomt_independent_validation'); a=p.parse_args(); run(a.csv,a.out)
