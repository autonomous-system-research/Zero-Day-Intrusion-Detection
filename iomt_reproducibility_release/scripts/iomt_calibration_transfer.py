"""Calibration-source transfer diagnostic. Run with %run -i after notebook Cell 11.
Uses the exact reconstructed seed-42 60/20/20 audit-first model protocol.
Official-test labels are used ONLY in explicitly retrospective transfer experiments;
no transfer predictor or threshold is selected for the primary method.
"""
import gc
import io
import json
import platform
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import lightgbm
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier

TR_CLASSES = ('Benign','DDoS','DoS','MQTT','Recon','Spoofing')
TR_SEED = 42
TR_SPLIT_SEED = 2027
TR_ALPHA = .05
TR_TREES = 300
TR_NJOBS = -1
TR_MI_N = 200_000
TR_BATCH = 200_000
TR_OUT = Path('/content/iomt_calibration_transfer')


def tr_split(y, held):
    ids = np.flatnonzero(y != held)
    rem, audit = train_test_split(ids, test_size=.20, stratify=y[ids], random_state=TR_SEED)
    fit, cal = train_test_split(rem, test_size=.25, stratify=y[rem], random_state=TR_SEED)
    assert len(np.unique(np.r_[fit,cal,audit])) == len(ids)
    return fit, cal, audit


def tr_scores(model, prep, df, ids, features):
    col = df.columns.get_indexer(features)
    assert (col >= 0).all()
    s = np.empty((len(ids),len(model.classes_)), dtype=np.float64)
    for lo in range(0,len(ids),TR_BATCH):
        hi = min(lo+TR_BATCH,len(ids))
        x = np.asarray(prep.transform(df.iloc[ids[lo:hi],col]), dtype=np.float32)
        p = model.predict_proba(x)
        assert np.isfinite(p).all() and np.allclose(p.sum(axis=1),1.)
        s[lo:hi] = 1.-p
    return s


def tr_cutoff(scores, alpha=TR_ALPHA):
    # Equivalent to (1 + count(cal >= candidate))/(n+1) > alpha, with ties accepted.
    n = len(scores)
    assert n > 0 and 0 < alpha < 1
    i = n-int(np.floor((n+1)*alpha))
    return float(np.partition(scores,i)[i]) if i<n else float('inf')


def tr_matched_split(ya, yt, k, held):
    # Same calibration count per class across the two sources. Within each
    # source the remaining evaluation rows are disjoint from calibration.
    a_cal, t_cal = [], []
    for j in range(k):
        a, t = np.flatnonzero(ya==j), np.flatnonzero(yt==j)
        n = min(len(a)//2, len(t)//2)
        if n < 19:
            raise ValueError(f'Insufficient class {j} for finite 0.05 cutoff: {n}')
        rng = np.random.default_rng(np.random.SeedSequence([TR_SPLIT_SEED,TR_CLASSES.index(held),j]))
        a_cal.extend(rng.choice(a,n,replace=False)); t_cal.extend(rng.choice(t,n,replace=False))
    a_cal, t_cal = np.sort(a_cal), np.sort(t_cal)
    a_eval = np.setdiff1d(np.arange(len(ya)),a_cal,assume_unique=True)
    t_eval = np.setdiff1d(np.arange(len(yt)),t_cal,assume_unique=True)
    assert not np.intersect1d(a_cal,a_eval).size and not np.intersect1d(t_cal,t_eval).size
    assert np.array_equal(np.bincount(ya[a_cal],minlength=k),np.bincount(yt[t_cal],minlength=k))
    return a_cal,a_eval,t_cal,t_eval


def tr_eval(s, y, classes, cutoffs, meta):
    assert len(s)==len(y) and (y>=0).all() and (y<len(classes)).all()
    accepted = s <= cutoffs[None,:]
    set_size = accepted.sum(axis=1)
    covered = accepted[np.arange(len(y)), y]
    rejected = set_size==0
    rows=[]
    for j,c in enumerate(classes):
        m = y==j
        assert m.any()
        cv, r = float(covered[m].mean()), float(rejected[m].mean())
        assert r <= 1-cv+1e-12
        rows.append(dict(meta,traffic_class=c,n=int(m.sum()),coverage=cv,
                         coverage_shortfall=max(0.,1-TR_ALPHA-cv),rejection=r,
                         mean_set_size=float(set_size[m].mean()),cutoff=float(cutoffs[j])))
    agg=dict(meta,n=len(y),aggregate_coverage=float(covered.mean()),
             macro_coverage=float(np.mean([r['coverage'] for r in rows])),
             min_class_coverage=min(r['coverage'] for r in rows),
             known_rejection=float(rejected.mean()),mean_set_size=float(set_size.mean()))
    return agg,rows


def tr_run_one(train,test,held):
    y=train['label'].to_numpy(); yt=test['label'].to_numpy()
    fit,cal,audit=tr_split(y,held)
    test_known=np.flatnonzero(yt != held)
    classes=sorted(set(y[fit])); k=len(classes)
    assert k==5 and held not in classes
    mapping={c:j for j,c in enumerate(classes)}
    def encode(a):
        return pd.Series(a).map(mapping).to_numpy(dtype=int)
    yc,ya,yT=encode(y[cal]),encode(y[audit]),encode(yt[test_known])
    cols=[c for c in train.columns if c!='label']
    raw=train.iloc[fit,train.columns.get_indexer(cols)]
    features,mi=select_top_features(raw,train['label'].iloc[fit],k=15,sample_size=TR_MI_N,seed=TR_SEED)
    del raw,mi
    fdf=train.iloc[fit,train.columns.get_indexer(features)]
    prep=build_preprocessor(fdf)
    xf=np.asarray(prep.fit_transform(fdf),dtype=np.float32)
    del fdf
    model=LGBMClassifier(n_estimators=TR_TREES,learning_rate=.05,num_leaves=31,
                         subsample=.9,colsample_bytree=.9,class_weight='balanced',
                         n_jobs=TR_NJOBS,random_state=TR_SEED,verbosity=-1)
    model.fit(xf,y[fit]); del xf
    assert list(model.classes_)==classes
    sc=tr_scores(model,prep,train,cal,features)
    sa=tr_scores(model,prep,train,audit,features)
    st=tr_scores(model,prep,test,test_known,features)
    del model,prep
    ac,ae,tc,te=tr_matched_split(ya,yT,k,held)
    base=dict(held_out=held,model_seed=TR_SEED,alpha=TR_ALPHA)
    records={x:[] for x in ('metrics','class_metrics','calibration_counts','partitions','features')}
    records['features'].append(dict(base,features=json.dumps(features)))
    for part,labels in [('fit',y[fit]),('original_cal',y[cal]),('full_audit',y[audit]),('official_test',yt),
                        ('official_known',yt[test_known]),('matched_audit_cal',y[audit[ac]]),
                        ('matched_audit_eval',y[audit[ae]]),('matched_test_cal',yt[test_known[tc]]),
                        ('matched_test_eval',yt[test_known[te]])]:
        for c in TR_CLASSES:
            records['partitions'].append(dict(base,partition=part,traffic_class=c,n=int((labels==c).sum())))
    def evaluate(protocol,source,cal_s,cal_y,targets):
        counts=np.bincount(cal_y,minlength=k)
        cutoffs=np.array([tr_cutoff(cal_s[cal_y==j,j]) for j in range(k)])
        meta=dict(base,protocol=protocol,calibration_source=source)
        for j,c in enumerate(classes):
            records['calibration_counts'].append(dict(meta,traffic_class=c,n=int(counts[j]),cutoff=float(cutoffs[j])))
        for target,s,labels in targets:
            row,detail=tr_eval(s,labels,classes,cutoffs,dict(meta,evaluation_source=target))
            records['metrics'].append(row); records['class_metrics'].extend(detail)
    # Direct full-source transfers (the original 60/20/20 fitting split is unchanged).
    evaluate('full','original_cal',sc,yc,[('audit',sa,ya),('official',st,yT)])
    evaluate('full','audit',sa,ya,[('official',st,yT)])
    evaluate('full','official',st,yT,[('audit',sa,ya)])
    # A controlled 2 x 2: identical class-specific calibration counts and
    # identical evaluation rows for both sources within each evaluation domain.
    targets=[('audit',sa[ae],ya[ae]),('official',st[te],yT[te])]
    evaluate('matched','audit',sa[ac],ya[ac],targets)
    evaluate('matched','official',st[tc],yT[tc],targets)
    return records


def tr_contrasts(df, keys, value):
    p=df[df.protocol=='matched'].pivot(index=keys,columns=['calibration_source','evaluation_source'],values=value)
    aa=p[('audit','audit')]; at=p[('audit','official')]
    ta=p[('official','audit')]; tt=p[('official','official')]
    return pd.DataFrame({'audit_to_audit':aa,'audit_to_official':at,'official_to_audit':ta,'official_to_official':tt,
                         'source_change_on_official':tt-at,'source_change_on_audit':ta-aa,
                         'evaluation_change_given_audit_cal':at-aa,
                         'evaluation_change_given_official_cal':tt-ta}).reset_index()


def tr_run(train,test,out=TR_OUT,make_zip=True,check_reference=True):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    assert set(train['label'])==set(test['label'])==set(TR_CLASSES)
    assert set(train.columns)==set(test.columns) and len(train.columns)-1==45
    meta=dict(protocol='Reconstructed 60/20/20 audit-first; frozen predictor; full cross-source transfer plus matched-size disjoint 2x2',
              model_seed=TR_SEED,transfer_split_seed=TR_SPLIT_SEED,alpha=TR_ALPHA,n_estimators=TR_TREES,mi_sample_size=TR_MI_N,
              held_outs=list(TR_CLASSES),training_counts=train['label'].value_counts().to_dict(),test_counts=test['label'].value_counts().to_dict(),
              python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,lightgbm=lightgbm.__version__,
              test_policy='Retrospective only: official known labels used for transfer calibration; not independent final-test validation. Primary predictor and threshold unchanged.',
              matched_policy='One prespecified split per source; n_c=min(floor(audit_n_c/2),floor(official_n_c/2)); remaining rows evaluated; same counts across sources, not necessarily across classes; held-out excluded')
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    all_records={}
    for held in TR_CLASSES:
        print(f'\n=== Held out {held} ===',flush=True)
        records=tr_run_one(train,test,held)
        for name,rows in records.items():
            all_records.setdefault(name,[]).extend(rows)
        for name,rows in all_records.items():
            pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
        gc.collect()
    b=pd.DataFrame(all_records['metrics']); bc=pd.DataFrame(all_records['class_metrics'])
    assert len(b)==48 and len(bc)==240
    tr_contrasts(bc,['held_out','traffic_class'],'coverage').to_csv(out/'class_coverage_contrasts.csv',index=False)
    tr_contrasts(b,['held_out'],'macro_coverage').to_csv(out/'macro_coverage_contrasts.csv',index=False)
    if check_reference:
        ref=pd.read_csv(io.StringIO(TR_REFERENCE)).rename(columns={'n':'previous_n','coverage':'previous_coverage','rejection':'previous_rejection'})
        ref['evaluation_source']=ref.partition.map({'full_audit':'audit','official_test':'official'})
        ref=ref.drop(columns='partition')
        cur=bc[(bc.protocol=='full') & (bc.calibration_source=='original_cal')]
        cmp=cur.merge(ref,on=['held_out','evaluation_source','traffic_class'],validate='one_to_one')
        assert len(cmp)==60
        cmp['coverage_delta']=cmp.coverage-cmp.previous_coverage
        cmp['rejection_delta']=cmp.rejection-cmp.previous_rejection
        cmp['matches_previous']=(cmp.n==cmp.previous_n)&(cmp.coverage_delta.abs()<1e-10)&(cmp.rejection_delta.abs()<1e-10)
        cmp.to_csv(out/'reference_check.csv',index=False)
        fc=pd.DataFrame(all_records['features']); fc['matches_previous']=fc.apply(lambda r:json.loads(r.features)==TR_PREVIOUS_FEATURES[r.held_out],axis=1)
        fc.to_csv(out/'feature_reference_check.csv',index=False)
        print(f'Reference match: {cmp.matches_previous.sum()}/60 class results; {fc.matches_previous.sum()}/6 feature sets')
        if not cmp.matches_previous.all() or not fc.matches_previous.all():
            print('WARNING: reconstructed reference differs from previous run; report discrepancy before interpretation.')
    print(b[['held_out','protocol','calibration_source','evaluation_source','macro_coverage','known_rejection']].to_string(index=False))
    if make_zip:
        archive=out.with_suffix('.zip')
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(out.glob('*.csv')): z.write(p,p.name)
            z.write(out/'metadata.json','metadata.json')
        print(f'\nSaved {archive}')
    return b,bc

TR_REFERENCE = 'held_out,partition,traffic_class,n,coverage,rejection\nBenign,full_audit,DDoS,209715,0.9517297284409796,0.0482702715590205\nBenign,full_audit,DoS,209715,0.9493789190091314,0.0506115442386095\nBenign,full_audit,MQTT,52588,0.9498364645926828,0.048109834943333\nBenign,full_audit,Recon,20745,0.9516027958544228,0.0352374066040009\nBenign,full_audit,Spoofing,3210,0.9454828660436138,0.0542056074766355\nBenign,official_test,DDoS,1048575,0.6442047540710011,0.3557923849033211\nBenign,official_test,DoS,416676,0.929621576476687,0.070378423523313\nBenign,official_test,MQTT,63715,0.939449109314918,0.058871537314604\nBenign,official_test,Recon,27676,0.9477525653996244,0.0407573348749819\nBenign,official_test,Spoofing,1744,0.7631880733944955,0.2035550458715596\nDDoS,full_audit,Benign,38547,0.9508392352193428,0.0255532207435079\nDDoS,full_audit,DoS,209715,0.9508189686002432,0.0491476527668502\nDDoS,full_audit,MQTT,52588,0.9500456377880886,0.0470639689663041\nDDoS,full_audit,Recon,20745,0.951940226560617,0.026994456495541\nDDoS,full_audit,Spoofing,3209,0.9411031473979432,0.0367715799314428\nDDoS,official_test,Benign,37607,0.9114526550908076,0.0219108144760283\nDDoS,official_test,DoS,416676,0.9290431894325568,0.0709256112663076\nDDoS,official_test,MQTT,63715,0.9579690810641136,0.0390331946951267\nDDoS,official_test,Recon,27676,0.9406344847521318,0.0331334007804596\nDDoS,official_test,Spoofing,1744,0.8950688073394495,0.0688073394495412\nDoS,full_audit,Benign,38547,0.9517731600383948,0.0263314914260513\nDoS,full_audit,DDoS,209715,0.9516391292945188,0.0483561023293517\nDoS,full_audit,MQTT,52588,0.949988590552978,0.0471400319464516\nDoS,full_audit,Recon,20745,0.951409978308026,0.0264642082429501\nDoS,full_audit,Spoofing,3209,0.9398566531629792,0.0389529448426301\nDoS,official_test,Benign,37607,0.9137926449863056,0.0291169197223921\nDoS,official_test,DDoS,1048575,0.9842681734735236,0.0157241971246691\nDoS,official_test,MQTT,63715,0.9581417248685552,0.0387192968688691\nDoS,official_test,Recon,27676,0.9429830900419136,0.0398178927590692\nDoS,official_test,Spoofing,1744,0.7029816513761468,0.1485091743119266\nMQTT,full_audit,Benign,38547,0.9501387916050535,0.0247490077048797\nMQTT,full_audit,DDoS,209715,0.969558686789214,0.030441313210786\nMQTT,full_audit,DoS,209715,0.951472236129986,0.0485229954938845\nMQTT,full_audit,Recon,20745,0.95059050373584,0.0244878283923837\nMQTT,full_audit,Spoofing,3209,0.9576191960112184,0.0218136491118728\nMQTT,official_test,Benign,37607,0.9104156141143936,0.0206610471454782\nMQTT,official_test,DDoS,1048575,0.6322761843454212,0.3677200009536752\nMQTT,official_test,DoS,416676,0.9498219239889026,0.0501684762261325\nMQTT,official_test,Recon,27676,0.9484752131810956,0.0327359445006503\nMQTT,official_test,Spoofing,1744,0.6743119266055045,0.1657110091743119\nRecon,full_audit,Benign,38547,0.949386463278595,0.027421070381612\nRecon,full_audit,DDoS,209715,0.9936628281238824,0.0063371718761175\nRecon,full_audit,DoS,209715,0.9508523472331496,0.0491381160145912\nRecon,full_audit,MQTT,52588,0.9516049288811136,0.0455427093633528\nRecon,full_audit,Spoofing,3209,0.9579308195699596,0.0289809909629167\nRecon,official_test,Benign,37607,0.9058951790889994,0.0274416996835695\nRecon,official_test,DDoS,1048575,0.6680142097608659,0.331957179982357\nRecon,official_test,DoS,416676,0.8571503998310438,0.1428400003839914\nRecon,official_test,MQTT,63715,0.9641528682413876,0.0326924586047241\nRecon,official_test,Spoofing,1744,0.8033256880733946,0.0521788990825688\nSpoofing,full_audit,Benign,38547,0.951384024697123,0.0485900329467922\nSpoofing,full_audit,DDoS,209715,0.9772166988532056,0.0227833011467944\nSpoofing,full_audit,DoS,209715,0.9496793267052904,0.0503159049185799\nSpoofing,full_audit,MQTT,52588,0.9476496539134404,0.0518939682056742\nSpoofing,full_audit,Recon,20745,0.9509761388286334,0.0449746926970354\nSpoofing,official_test,Benign,37607,0.9424309304118914,0.0575690695881086\nSpoofing,official_test,DDoS,1048575,0.6355654101995566,0.3644326824499916\nSpoofing,official_test,DoS,416676,0.9090060382647428,0.0909843619502923\nSpoofing,official_test,MQTT,63715,0.9548771874754768,0.044385152632818\nSpoofing,official_test,Recon,27676,0.9432360167654286,0.0533675386616563\n'
TR_PREVIOUS_FEATURES = {'Benign': ['IAT', 'Tot sum', 'Tot size', 'Header_Length', 'Magnitue', 'AVG', 'Max', 'Srate', 'Rate', 'Min', 'rst_count', 'Std', 'Radius', 'fin_count', 'Covariance'], 'DDoS': ['IAT', 'Tot sum', 'Tot size', 'Max', 'rst_count', 'Min', 'Magnitue', 'AVG', 'psh_flag_number', 'Variance', 'Header_Length', 'Srate', 'Rate', 'ack_flag_number', 'Radius'], 'DoS': ['IAT', 'Tot sum', 'Tot size', 'Max', 'rst_count', 'Header_Length', 'Magnitue', 'AVG', 'Min', 'Variance', 'psh_flag_number', 'Radius', 'Std', 'Covariance', 'Srate'], 'MQTT': ['IAT', 'Srate', 'Rate', 'Header_Length', 'Tot sum', 'Tot size', 'Magnitue', 'AVG', 'Max', 'Min', 'rst_count', 'Number', 'Weight', 'Std', 'Radius'], 'Recon': ['IAT', 'Tot size', 'Magnitue', 'AVG', 'Max', 'Header_Length', 'Tot sum', 'Min', 'Srate', 'Rate', 'rst_count', 'psh_flag_number', 'Variance', 'Std', 'Radius'], 'Spoofing': ['IAT', 'Tot sum', 'Tot size', 'Magnitue', 'AVG', 'Header_Length', 'Max', 'Srate', 'Rate', 'Min', 'rst_count', 'Variance', 'psh_flag_number', 'Std', 'Radius']}

if __name__=='__main__':
    for name in ('train_df','test_df','select_top_features','build_preprocessor'):
        if name not in globals():
            raise RuntimeError(f'Missing {name}. Run original notebook through Cell 11 and use %run -i.')
    transfer_metrics,transfer_class_metrics=tr_run(train_df,test_df)
