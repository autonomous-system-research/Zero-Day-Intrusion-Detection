"""Run in original notebook after Cell 11 using %run -i.
One representative original DDoS hold-out fit, exact MI/preprocessor/CCR.
Exports feature vectors, not raw packets. Run benchmark-original on the gateway.
"""
import gc
import json
import shutil
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score


def export_original_gateway(train_df, test_df, select_top_features, build_preprocessor,
                            out='/content/iomt_original_gateway_bundle'):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    held='DDoS'; seed=42; alpha=.05
    known=train_df[train_df.label!=held]
    fit,cal=train_test_split(known,test_size=.2,stratify=known.label,random_state=seed)
    del known
    feats,_=select_top_features(fit.drop(columns='label'),fit.label,k=15,sample_size=200000,seed=seed)
    pre=build_preprocessor(fit[feats]); Xf=np.asarray(pre.fit_transform(fit[feats]),dtype=np.float32)
    yf=fit.label.to_numpy(); del fit
    model=lgb.LGBMClassifier(n_estimators=300,learning_rate=.05,num_leaves=31,subsample=.9,colsample_bytree=.9,
        class_weight='balanced',n_jobs=-1,random_state=seed,verbosity=-1).fit(Xf,yf)
    del Xf,yf; gc.collect()
    classes=model.classes_; pc=model.predict_proba(np.asarray(pre.transform(cal[feats]),dtype=np.float32))
    scores=[np.sort(1-pc[cal.label.to_numpy()==c,j]) for j,c in enumerate(classes)]
    del cal,pc
    # Validate original reference using official test, no fitting/tuning on test.
    p=model.predict_proba(np.asarray(pre.transform(test_df[feats]),dtype=np.float32))
    pv=np.empty(p.shape,dtype=np.float32)
    for j,s in enumerate(scores): pv[:,j]=(1+len(s)-np.searchsorted(s,1-p[:,j],side='left'))/(len(s)+1)
    y=test_df.label.to_numpy(); unk=y==held; reject=pv.max(axis=1)<=alpha
    coverage=sum(int((pv[y==c,j]>alpha).sum()) for j,c in enumerate(classes))/int((~unk).sum())
    actual={'unknown_recall':float(reject[unk].mean()),'known_rejection':float(reject[~unk].mean()),'ood_auroc':float(roc_auc_score(unk,1-pv.max(axis=1))),'known_coverage':float(coverage)}
    ref={'unknown_recall':.0109,'known_rejection':.0699,'ood_auroc':.4553,'known_coverage':.9244}
    checks={k:{'actual':v,'published':ref[k],'match_4dp':f'{v:.4f}'==f'{ref[k]:.4f}'} for k,v in actual.items()}
    (out/'reference_check.json').write_text(json.dumps(checks,indent=2)); print(checks)
    del p,pv; gc.collect()
    # Frozen, stratified sample of real precomputed test vectors for hardware timing.
    if len(test_df)>2000:
        ix,_=train_test_split(np.arange(len(test_df)),train_size=2000,stratify=y,random_state=seed)
    else: ix=np.arange(len(test_df))
    sample=test_df.iloc[ix][feats].copy(); sample.to_csv(out/'benchmark_features.csv',index=False)
    model.booster_.save_model(str(out/'lightgbm.txt'))
    joblib.dump(pre,out/'preprocessor.joblib',compress=0)
    np.savez(out/'calibration_preprocess.npz',indices=np.arange(len(feats)),median=np.zeros(len(feats)),**{f'score_{j}':s for j,s in enumerate(scores)})
    meta={'held_out':held,'classes':list(map(str,classes)),'features':feats,'alpha':alpha,'seed':seed,
          'lightgbm':lgb.__version__,'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__,
          'calibration_counts':dict(zip(map(str,classes),map(len,scores))),
          'note':'Original feature-vector pipeline. Raw feature extraction is not available in original notebook.'}
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    print('Saved',shutil.make_archive(str(out),'zip',root_dir=out))
    if not all(x['match_4dp'] for x in checks.values()): print('WARNING: Original reference mismatch. Inspect reference_check.json before reporting.')

if __name__=='__main__':
    for name in ('train_df','test_df','select_top_features','build_preprocessor'):
        if name not in globals(): raise RuntimeError(f'Missing {name}. Use %run -i after original Cell 11.')
    export_original_gateway(train_df,test_df,select_top_features,build_preprocessor)
