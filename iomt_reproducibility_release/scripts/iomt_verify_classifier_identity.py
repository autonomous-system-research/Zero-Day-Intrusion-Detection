"""Recheck only RF and LightGBM on the existing training-only split.
Run after Cell 11 of the original notebook. No official-test predictions.
"""
import gc
import hashlib
import json
import platform
import importlib.metadata as im
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef
from lightgbm import LGBMClassifier
from zipfile import ZipFile, ZIP_DEFLATED

FEATURES = ['IAT', 'Tot sum', 'Tot size', 'Magnitue', 'AVG', 'Header_Length', 'Max', 'Srate', 'Rate', 'Min', 'rst_count', 'Variance', 'psh_flag_number', 'Std', 'Radius']
TRAIN_HASH = '4b738b91e8b94a907189c3c1e1b5c04f9bcc14c5e63d4e89733baea7a0784d3a'
ID_HASHES = {'fit': '03b3c6613f4f3af21c7289fc592282b6eed2bbb588f3d5d9b93c9ee9c2481248', 'validation': '4f51bc3d0a9c65ec82ff982e35a9d1ec4a751bbc494b8a212e5b2e84e7693583'}
OLD = {'Random Forest': [0.9971731594199645,0.9731450961076219,0.9739978622469557,0.9958176007674886], 'LightGBM': [0.9958486040720723,0.9809676684770404,0.9577010494777878,0.9938637163406561]}
METRICS = ['accuracy','balanced_accuracy','macro_f1','mcc']
EXPECTED_VERSIONS = {'numpy':'2.4.6','pandas':'2.2.3','scikit-learn':'1.6.1','scipy':'1.16.3','lightgbm':'4.6.0'}

def fingerprint(df):
    h = hashlib.sha256()
    h.update(str(list(zip(df.columns, map(str, df.dtypes)))).encode())
    for i in range(0, len(df), 100_000):
        h.update(pd.util.hash_pandas_object(df.iloc[i:i+100_000], index=False).to_numpy().tobytes())
    return h.hexdigest()

def id_hash(ids):
    return hashlib.sha256(np.asarray(ids, dtype='<u4').tobytes()).hexdigest()

def run(train, build_preprocessor):
    versions = {p: im.version(p) for p in EXPECTED_VERSIONS}
    print('Software versions:', versions, flush=True)
    if versions != EXPECTED_VERSIONS:
        raise RuntimeError('Software differs from the original validation run. Use the original environment before comparing model identities.')
    assert train.index.equals(pd.RangeIndex(len(train))), 'Expected freshly loaded original training dataframe.'
    actual_hash = fingerprint(train)
    if actual_hash != TRAIN_HASH:
        raise ValueError('Training data fingerprint mismatch; cannot compare to the earlier run.')
    y = train.label.to_numpy()
    f, v = train_test_split(np.arange(len(train)), test_size=.2, stratify=y, random_state=42)
    assert len(f) == 2138074 and len(v) == 534519
    assert id_hash(f) == ID_HASHES['fit'] and id_hash(v) == ID_HASHES['validation'], 'Original ordered split mismatch.'
    # Reuse the recorded 15 features rather than rerunning MI.
    xf_raw = train.iloc[f][FEATURES]
    xv_raw = train.iloc[v][FEATURES]
    prep = build_preprocessor(xf_raw)
    xf = np.asarray(prep.fit_transform(xf_raw), dtype=np.float32)
    xv = np.asarray(prep.transform(xv_raw), dtype=np.float32)
    del xf_raw, xv_raw
    enc = LabelEncoder().fit(y[f]); yf = enc.transform(y[f]); yv = enc.transform(y[v])
    out = Path('/content/iomt_classifier_identity_output'); out.mkdir(exist_ok=False)
    rows, params = [], {}
    for cls, kw in [
        (RandomForestClassifier, dict(n_estimators=250,max_depth=25,class_weight='balanced_subsample',n_jobs=-1,random_state=42)),
        (LGBMClassifier, dict(n_estimators=300,learning_rate=.05,num_leaves=31,subsample=.9,colsample_bytree=.9,class_weight='balanced',n_jobs=-1,random_state=42,verbosity=-1))
    ]:
        model = cls(**kw)
        assert type(model) is cls
        identity = type(model).__module__ + '.' + type(model).__qualname__
        print('Fitting verified estimator:', identity, flush=True)
        model.fit(xf, yf)
        pred = np.asarray(model.predict(xv)).reshape(-1).astype(int)
        name = {RandomForestClassifier:'Random Forest', LGBMClassifier:'LightGBM'}[type(model)]
        values = [accuracy_score(yv,pred),balanced_accuracy_score(yv,pred),f1_score(yv,pred,average='macro',zero_division=0),matthews_corrcoef(yv,pred)]
        row = dict(model=name,estimator_type=identity,fit_n=len(f),validation_n=len(v),**dict(zip(METRICS,values)))
        for old_name, old_values in OLD.items():
            row['max_abs_diff_vs_' + old_name.replace(' ','_')] = float(np.max(np.abs(np.array(values)-old_values)))
        rows.append(row)
        params[name] = dict(estimator_type=identity,constructor_and_exposed_defaults=model.get_params(deep=True))
        if cls is LGBMClassifier:
            params[name]['fitted_booster_parameters'] = model.booster_.params
        else:
            params[name]['fitted_tree_count'] = len(model.estimators_)
        np.save(out/(cls.__name__+'_validation_predictions.npy'),pred)
        pd.DataFrame(rows).to_csv(out/'verified_validation.csv',index=False)
        (out/'verified_parameters.json').write_text(json.dumps(params,indent=2,default=str))
        print(row,flush=True)
        del pred,model; gc.collect()
    np.savez_compressed(out/'validation_ids_and_labels.npz',validation_ids=np.asarray(v,dtype='<u4'),labels=yv)
    (out/'metadata.json').write_text(json.dumps(dict(seed=42,features=FEATURES,train_sha256=actual_hash,ordered_ids_sha256=ID_HASHES,versions=versions,python=platform.python_version(),official_test_scored=False),indent=2))
    zip_path=Path('/content/iomt_classifier_identity_output.zip')
    with ZipFile(zip_path,'w',compression=ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()): z.write(p,p.name)
    print('Output:',zip_path,flush=True)

if __name__ == '__main__':
    run(train_df, build_preprocessor)
