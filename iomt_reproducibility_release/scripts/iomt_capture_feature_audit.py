"""Capture-sensitive feature exclusion, eight selection runs, 12 model fits.
Run after original notebook Cell 11. Seed-42 references are embedded from
uploaded iomt_seed_reliability.zip (not assumed to be original Benign results).
Fixed exclusion mask is defined before any new evaluation. No test tuning.
"""
import gc, json, os, shutil, hashlib, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn, scipy, lightgbm, xgboost, catboost
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, matthews_corrcoef, roc_auc_score, average_precision_score)
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
SEED=42
ALPHA=0.05
WORKERS=2
HOLDOUTS=('Benign','DDoS','DoS','MQTT','Recon','Spoofing')
CLOSED_MODELS=('LightGBM','XGBoost','Random Forest','CatBoost','Linear SVM')
# Hypothesis-driven, not a claim that these features are proven artifacts.
# Timing/pacing, hop/device fingerprint proxy, window size/volume, header structure.
EXCLUDED=['IAT','Rate','Srate','Drate','Duration','Number','Weight','Tot sum','Header_Length']
VERSIONS=dict(numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,
              scipy=scipy.__version__,lightgbm=lightgbm.__version__,xgboost=xgboost.__version__,catboost=catboost.__version__)
DEFAULT_DIR='/content/drive/MyDrive/iomt_capture_feature_audit' if Path('/content/drive/MyDrive').is_dir() else '/content/iomt_capture_feature_audit'
OUT=Path(os.environ.get('IOMT_CAPTURE_OUT',DEFAULT_DIR))
ZIP_BASE='/content/iomt_capture_feature_audit'
REFIT_REFERENCE=os.environ.get('IOMT_CAPTURE_REFIT_REFERENCE','0')=='1'

REFERENCE = json.loads('{"metadata":{"seeds":[42,43,44],"alpha":0.05,"mi_k":15,"mi_sample_size":200000,"open_protocol":"80/20 stratified fit/calibration; fixed official test; seed controls split, MI and model","closed_binary_protocol":"Original full training partition; seed controls MI and model","versions":{"numpy":"2.4.6","pandas":"2.2.3","sklearn":"1.6.1","scipy":"1.16.3","lightgbm":"4.6.0","xgboost":"3.4.1","catboost":"1.2.10"},"workers":2,"reused_seed42_attack_holdouts":true,"archive_note":"Archived seed-42 attack rows from iomt_component_ablation.zip, reference_mi15; counts/schema/version checked; prior row fingerprints unavailable.","audit_note":"Separate archived reconstructed 60/20/20 audit, seeds 42/43/44; not mixed with primary results.","train_sha256":"4b738b91e8b94a907189c3c1e1b5c04f9bcc14c5e63d4e89733baea7a0784d3a","test_sha256":"cc914fc4abf7c79fb8746604bb3068e487ce666d4f34f4e01e2a996d7112ce20","code_sha256":"8e493871e61a30c08923680ea97075b0fd59e363d8170ba13f79b95a24c8ff66","ci_note":"Student-t 95% intervals across seed runs conditional on this fixed dataset; not independent test draws, not capture-level or population CIs; n=3, approximate, unclipped."},"runs":[{"task":"closed","seed":42,"configuration":"LightGBM","source":"new_fit","metrics":{"accuracy":0.9970833205408796,"balanced_accuracy":0.9681527245952126,"macro_precision":0.8837144028432865,"macro_recall":0.9681527245952126,"macro_f1":0.9025211705167901,"weighted_f1":0.997552919271391,"mcc":0.9941476230258192},"features":["IAT","Tot sum","Tot size","Magnitue","AVG","Max","Header_Length","Srate","Rate","Min","rst_count","Variance","psh_flag_number","Std","Radius"],"classes":[]},{"task":"closed","seed":42,"configuration":"XGBoost","source":"new_fit","metrics":{"accuracy":0.8832645255962902,"balanced_accuracy":0.9411642088756706,"macro_precision":0.8437412764936233,"macro_recall":0.9411642088756706,"macro_f1":0.8694456667871723,"weighted_f1":0.8884022869839476,"mcc":0.8060069602914038},"features":["IAT","Tot sum","Tot size","Magnitue","AVG","Max","Header_Length","Srate","Rate","Min","rst_count","Variance","psh_flag_number","Std","Radius"],"classes":[]},{"task":"closed","seed":42,"configuration":"Random Forest","source":"new_fit","metrics":{"accuracy":0.7857979326976998,"balanced_accuracy":0.9103705631386747,"macro_precision":0.8500717989597876,"macro_recall":0.9103705631386747,"macro_f1":0.8604707941908797,"weighted_f1":0.7960970979968958,"mcc":0.6868486598089578},"features":["IAT","Tot sum","Tot size","Magnitue","AVG","Max","Header_Length","Srate","Rate","Min","rst_count","Variance","psh_flag_number","Std","Radius"],"classes":[]},{"task":"closed","seed":42,"configuration":"CatBoost","source":"new_fit","metrics":{"accuracy":0.8186069738401108,"balanced_accuracy":0.9228077212026872,"macro_precision":0.8019396352775692,"macro_recall":0.9228077212026872,"macro_f1":0.8166344188722863,"weighted_f1":0.8280339171827913,"mcc":0.7225622675299778},"features":["IAT","Tot sum","Tot size","Magnitue","AVG","Max","Header_Length","Srate","Rate","Min","rst_count","Variance","psh_flag_number","Std","Radius"],"classes":[]},{"task":"closed","seed":42,"configuration":"Linear SVM","source":"new_fit","metrics":{"accuracy":0.5435738126670981,"balanced_accuracy":0.5037820141685158,"macro_precision":0.447534038440432,"macro_recall":0.5037820141685158,"macro_f1":0.4442470666414866,"weighted_f1":0.5612763101858739,"mcc":0.1716186542608679},"features":["IAT","Tot sum","Tot size","Magnitue","AVG","Max","Header_Length","Srate","Rate","Min","rst_count","Variance","psh_flag_number","Std","Radius"],"classes":[]},{"task":"binary","seed":42,"configuration":"LightGBM","source":"new_fit","metrics":{"accuracy":0.9982562580161692,"balanced_accuracy":0.990816350041698,"attack_precision":0.9995895640064976,"attack_recall":0.9986242176200248,"attack_f1":0.999106657631593,"mcc":0.9630263266472966,"roc_auc":0.9999251240768022,"benign_far":0.01699151753662882,"attack_miss_rate":0.0013757823799751794,"attack_prevalence":0.9764366134437933},"features":["IAT","Tot size","Number","Weight","Max","rst_count","Min","Magnitue","psh_flag_number","AVG","Tot sum","Variance","Header_Length","ack_flag_number","Rate"],"classes":[]},{"task":"open","seed":42,"configuration":"Benign","source":"new_fit","metrics":{"open_accuracy":0.7387620121140882,"open_macro_f1":0.5341001509834981,"known_macro_f1":0.6816482214132845,"unknown_recall":0.0,"unknown_precision":null,"known_rejection":0.0,"known_coverage":0.7583634606573725,"known_mean_set":1.9788633881464541,"unknown_mean_set":1.7894275001994309,"ood_auroc":0.5948879187408437,"ood_ap":0.15535622052031717,"unknown_prevalence":0.0235633865562067},"features":["IAT","Tot sum","Header_Length","Tot size","Magnitue","AVG","Max","Rate","Srate","Min","rst_count","Std","Radius","fin_count","Covariance"],"classes":[{"traffic_class":"DDoS","fit_n":838860,"calibration_n":209715,"test_n":1048575,"coverage":0.6602655985504137,"rejection":0.0,"mean_set":1.9927759101637936,"final_label_recall":0.6602655985504137},{"traffic_class":"DoS","fit_n":838860,"calibration_n":209715,"test_n":416676,"coverage":0.9674663287542359,"rejection":0.0,"mean_set":1.999577609461548,"final_label_recall":0.9674663287542359},{"traffic_class":"MQTT","fit_n":210350,"calibration_n":52588,"test_n":63715,"coverage":0.8950011771168485,"rejection":0.0,"mean_set":1.9961861414109707,"final_label_recall":0.8950011771168485},{"traffic_class":"Recon","fit_n":82981,"calibration_n":20745,"test_n":27676,"coverage":1.0,"rejection":0.0,"mean_set":1.1002312472900708,"final_label_recall":0.9001300766006648},{"traffic_class":"Spoofing","fit_n":12837,"calibration_n":3210,"test_n":1744,"coverage":0.9541284403669725,"rejection":0.0,"mean_set":1.9753440366972477,"final_label_recall":0.9541284403669725}]},{"task":"open","seed":42,"configuration":"DDoS","source":"archived_component_ablation","metrics":{"open_accuracy":0.3242351313570924,"open_macro_f1":0.6438507291702943,"known_macro_f1":0.8766601766708325,"unknown_recall":0.0109148129604463,"unknown_precision":0.2301566553381462,"known_rejection":0.0699319350112711,"known_coverage":0.9243978093522685,"known_mean_set":0.930068064988729,"unknown_mean_set":0.9890851870395536,"ood_auroc":0.4553375486723251,"ood_ap":0.5973722184778936,"unknown_prevalence":0.6570047612990784},"features":["IAT","Tot sum","Tot size","Max","rst_count","Min","Magnitue","AVG","psh_flag_number","Variance","Header_Length","Srate","Rate","ack_flag_number","Radius"],"classes":[{"traffic_class":"Benign","fit_n":154185,"calibration_n":38547,"test_n":37607,"coverage":0.9117451538277448,"rejection":0.0305794134070784,"mean_set":0.9694205865929216,"final_label_recall":0.9117451538277448},{"traffic_class":"DoS","fit_n":838860,"calibration_n":209715,"test_n":416676,"coverage":0.9192346091447552,"rejection":0.0807389914465916,"mean_set":0.9192610085534084,"final_label_recall":0.9192346091447552},{"traffic_class":"MQTT","fit_n":210350,"calibration_n":52588,"test_n":63715,"coverage":0.9598524680216588,"rejection":0.0373695362159617,"mean_set":0.9626304637840384,"final_label_recall":0.9598524680216588},{"traffic_class":"Recon","fit_n":82981,"calibration_n":20745,"test_n":27676,"coverage":0.9389723948547478,"rejection":0.0356988004046827,"mean_set":0.9643011995953172,"final_label_recall":0.9389723948547478},{"traffic_class":"Spoofing","fit_n":12838,"calibration_n":3209,"test_n":1744,"coverage":0.904243119266055,"rejection":0.0693807339449541,"mean_set":0.930619266055046,"final_label_recall":0.904243119266055}]},{"task":"open","seed":42,"configuration":"DoS","source":"archived_component_ablation","metrics":{"open_accuracy":0.9842994298847176,"open_macro_f1":0.8755452163325242,"known_macro_f1":0.8574565156234671,"unknown_recall":0.9982936382225038,"unknown_precision":0.952281202997191,"known_rejection":0.0176746370992701,"known_coverage":0.9793549995463476,"known_mean_set":0.9823253629007298,"unknown_mean_set":0.0017063617774961,"ood_auroc":0.9975401620721168,"ood_ap":0.9916684938152508,"unknown_prevalence":0.2610763330415609},"features":["IAT","Tot sum","Tot size","Max","rst_count","Header_Length","AVG","Magnitue","Min","Variance","psh_flag_number","Radius","Std","Covariance","Rate"],"classes":[{"traffic_class":"Benign","fit_n":154185,"calibration_n":38547,"test_n":37607,"coverage":0.9126492408328236,"rejection":0.0199165049060015,"mean_set":0.9800834950939984,"final_label_recall":0.9126492408328236},{"traffic_class":"DDoS","fit_n":838860,"calibration_n":209715,"test_n":1048575,"coverage":0.9847802970698328,"rejection":0.0152015831008749,"mean_set":0.984798416899125,"final_label_recall":0.9847802970698328},{"traffic_class":"MQTT","fit_n":210350,"calibration_n":52588,"test_n":63715,"coverage":0.9531978341049988,"rejection":0.0434748489366711,"mean_set":0.9565251510633288,"final_label_recall":0.9531978341049988},{"traffic_class":"Recon","fit_n":82981,"calibration_n":20745,"test_n":27676,"coverage":0.9430914872091344,"rejection":0.0384809943633473,"mean_set":0.9615190056366528,"final_label_recall":0.9430914872091344},{"traffic_class":"Spoofing","fit_n":12838,"calibration_n":3209,"test_n":1744,"coverage":0.6869266055045872,"rejection":0.1834862385321101,"mean_set":0.8165137614678899,"final_label_recall":0.6869266055045872}]},{"task":"open","seed":42,"configuration":"MQTT","source":"archived_component_ablation","metrics":{"open_accuracy":0.7529970369544228,"open_macro_f1":0.7282088740210103,"known_macro_f1":0.843744130747995,"unknown_recall":0.97714823824845,"unknown_precision":0.1376567899760545,"known_rejection":0.2545347515268117,"known_coverage":0.7436764085890419,"known_mean_set":0.7454652484731883,"unknown_mean_set":0.0228517617515498,"ood_auroc":0.9486851828296468,"ood_ap":0.6984922879265949,"unknown_prevalence":0.0399218542938471},"features":["IAT","Srate","Rate","Header_Length","Tot sum","Magnitue","Tot size","AVG","Max","Min","rst_count","Number","Weight","Std","Radius"],"classes":[{"traffic_class":"Benign","fit_n":154185,"calibration_n":38547,"test_n":37607,"coverage":0.9088999388411731,"rejection":0.0315898635892254,"mean_set":0.9684101364107746,"final_label_recall":0.9088999388411731},{"traffic_class":"DDoS","fit_n":838860,"calibration_n":209715,"test_n":1048575,"coverage":0.6620670910521422,"rejection":0.3379233721955988,"mean_set":0.6620766278044012,"final_label_recall":0.6620670910521422},{"traffic_class":"DoS","fit_n":838860,"calibration_n":209715,"test_n":416676,"coverage":0.9198705948986744,"rejection":0.0801174053701197,"mean_set":0.9198825946298804,"final_label_recall":0.9198705948986744},{"traffic_class":"Recon","fit_n":82981,"calibration_n":20745,"test_n":27676,"coverage":0.9476441682324036,"rejection":0.0361323890735655,"mean_set":0.9638676109264344,"final_label_recall":0.9476441682324036},{"traffic_class":"Spoofing","fit_n":12838,"calibration_n":3209,"test_n":1744,"coverage":0.9151376146788992,"rejection":0.0625,"mean_set":0.9375,"final_label_recall":0.9151376146788992}]},{"task":"open","seed":42,"configuration":"Recon","source":"archived_component_ablation","metrics":{"open_accuracy":0.7464794645089295,"open_macro_f1":0.6783348403857171,"known_macro_f1":0.8453967549060117,"unknown_recall":0.7993568434744905,"unknown_precision":0.0528478298779074,"known_rejection":0.2528149602408187,"known_coverage":0.7455463404401024,"known_mean_set":0.7471850397591814,"unknown_mean_set":0.2006431565255094,"ood_auroc":0.853725425414062,"ood_ap":0.4619622998075156,"unknown_prevalence":0.0173409281870283},"features":["IAT","Tot size","AVG","Magnitue","Max","Header_Length","Tot sum","Min","Rate","Srate","rst_count","psh_flag_number","Variance","Radius","Std"],"classes":[{"traffic_class":"Benign","fit_n":154185,"calibration_n":38547,"test_n":37607,"coverage":0.908713803281304,"rejection":0.0306325949956125,"mean_set":0.9693674050043876,"final_label_recall":0.908713803281304},{"traffic_class":"DDoS","fit_n":838860,"calibration_n":209715,"test_n":1048575,"coverage":0.6718718260496388,"rejection":0.3280890732660992,"mean_set":0.6719109267339007,"final_label_recall":0.6718718260496388},{"traffic_class":"DoS","fit_n":838860,"calibration_n":209715,"test_n":416676,"coverage":0.8832474152578982,"rejection":0.1167453849033781,"mean_set":0.8832546150966218,"final_label_recall":0.8832474152578982},{"traffic_class":"MQTT","fit_n":210350,"calibration_n":52588,"test_n":63715,"coverage":0.956619320411206,"rejection":0.0401161421957152,"mean_set":0.9598838578042848,"final_label_recall":0.956619320411206},{"traffic_class":"Spoofing","fit_n":12838,"calibration_n":3209,"test_n":1744,"coverage":0.9128440366972476,"rejection":0.065940366972477,"mean_set":0.9340596330275228,"final_label_recall":0.9128440366972476}]},{"task":"open","seed":42,"configuration":"Spoofing","source":"archived_component_ablation","metrics":{"open_accuracy":0.733314619800964,"open_macro_f1":0.7717215721363316,"known_macro_f1":0.9289755557808412,"unknown_recall":0.4094036697247706,"unknown_precision":0.00167923742865,"known_rejection":0.2662564003490044,"known_coverage":0.7336689563549985,"known_mean_set":0.7337435996509956,"unknown_mean_set":0.5905963302752294,"ood_auroc":0.6608201415027654,"ood_ap":0.001495372240664,"unknown_prevalence":0.0010927366222784},"features":["IAT","Tot sum","Tot size","Magnitue","Max","AVG","Header_Length","Srate","Rate","rst_count","Min","psh_flag_number","Variance","Radius","Std"],"classes":[{"traffic_class":"Benign","fit_n":154185,"calibration_n":38547,"test_n":37607,"coverage":0.9311298428484058,"rejection":0.0688701571515941,"mean_set":0.9311298428484058,"final_label_recall":0.9311298428484058},{"traffic_class":"DDoS","fit_n":838860,"calibration_n":209715,"test_n":1048575,"coverage":0.6330372171756908,"rejection":0.3669608754738573,"mean_set":0.6330391245261426,"final_label_recall":0.6330372171756908},{"traffic_class":"DoS","fit_n":838860,"calibration_n":209715,"test_n":416676,"coverage":0.921300962858432,"rejection":0.0786894373566032,"mean_set":0.9213105626433968,"final_label_recall":0.921300962858432},{"traffic_class":"MQTT","fit_n":210350,"calibration_n":52588,"test_n":63715,"coverage":0.95522247508436,"rejection":0.0442125088283763,"mean_set":0.9557874911716236,"final_label_recall":0.95522247508436},{"traffic_class":"Recon","fit_n":82981,"calibration_n":20745,"test_n":27676,"coverage":0.9430914872091344,"rejection":0.0541263188322011,"mean_set":0.9458736811677988,"final_label_recall":0.9430914872091344}]}]}')

def make_model(name, seed):
    if name == 'LightGBM':
        return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
            subsample=0.9, colsample_bytree=0.9, class_weight='balanced',
            n_jobs=-1, random_state=seed, verbosity=-1)
    if name == 'XGBoost':
        return XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.08,
            subsample=0.9, colsample_bytree=0.9, tree_method='hist',
            eval_metric='mlogloss', n_jobs=WORKERS, random_state=seed)
    if name == 'Random Forest':
        return RandomForestClassifier(n_estimators=250, max_depth=25,
            class_weight='balanced_subsample', n_jobs=WORKERS, random_state=seed)
    if name == 'CatBoost':
        return CatBoostClassifier(iterations=300, depth=8, learning_rate=0.08,
            loss_function='MultiClass', auto_class_weights='Balanced',
            verbose=False, random_seed=seed, thread_count=WORKERS,
            allow_writing_files=False)
    if name == 'Linear SVM':
        return Pipeline([('scaler', StandardScaler()), ('svm', LinearSVC(
            class_weight='balanced', random_state=seed))])
    raise ValueError(name)


def prepare(fit, test, yfit, seed, allowed, cal=None):
    # Use the notebook's own feature-selection and preprocessing functions.
    # Keep the original full training budget and MI sampling budget.
    features, ranking = select_top_features(fit[allowed], yfit,
                                     k=15, sample_size=200_000, seed=seed)
    assert len(features) == 15 and len(set(features)) == 15
    pre = build_preprocessor(fit[features])
    Xfit = np.asarray(pre.fit_transform(fit[features]), dtype=np.float32)
    Xtest = np.asarray(pre.transform(test[features]), dtype=np.float32)
    Xcal = None if cal is None else np.asarray(pre.transform(cal[features]), dtype=np.float32)
    return Xfit, Xtest, Xcal, features, ranking


def fit_model(name, seed, X, y):
    model = make_model(name, seed)
    if name == 'XGBoost':
        model.fit(X, y, sample_weight=compute_sample_weight('balanced', y))
    else:
        model.fit(X, y)
    return model


def closed_metrics(model, X, y):
    pred = np.asarray(model.predict(X)).reshape(-1).astype(int)
    return dict(accuracy=accuracy_score(y,pred), balanced_accuracy=balanced_accuracy_score(y,pred),
                macro_precision=precision_score(y,pred,average='macro',zero_division=0),
                macro_recall=recall_score(y,pred,average='macro',zero_division=0),
                macro_f1=f1_score(y,pred,average='macro',zero_division=0),
                weighted_f1=f1_score(y,pred,average='weighted',zero_division=0),
                mcc=matthews_corrcoef(y,pred))


def binary_metrics(model, X, y):
    pred = model.predict(X)
    prob = model.predict_proba(X)[:, list(model.classes_).index(1)]
    return dict(accuracy=accuracy_score(y,pred), balanced_accuracy=balanced_accuracy_score(y,pred),
                attack_precision=precision_score(y,pred,zero_division=0),
                attack_recall=recall_score(y,pred,zero_division=0),
                attack_f1=f1_score(y,pred,zero_division=0), mcc=matthews_corrcoef(y,pred),
                roc_auc=roc_auc_score(y,prob), benign_far=float(np.mean(pred[y==0]==1)),
                attack_miss_rate=float(np.mean(pred[y==1]==0)), attack_prevalence=float(np.mean(y==1)))


def open_metrics(model, Xcal, Xtest, ycal, ytest, yfit, held):
    classes = np.asarray(model.classes_)
    assert set(classes) == set(HOLDOUTS)-{held} == set(ycal) == set(yfit)
    probcal, probtest = model.predict_proba(Xcal), model.predict_proba(Xtest)
    for a in (probcal, probtest):
        assert np.isfinite(a).all() and np.allclose(a.sum(axis=1),1.0)
    p = np.empty(probtest.shape,dtype=np.float32)
    for j,c in enumerate(classes):
        s = np.sort(1.0 - probcal[ycal==c,j])
        assert len(s)>0
        p[:,j] = (1.0+len(s)-np.searchsorted(s,1.0-probtest[:,j],side='left'))/(len(s)+1.0)
    del probcal
    accepted = p > ALPHA
    size = accepted.sum(axis=1)
    reject = size == 0
    unk = ytest == held
    known = ~unk
    k = len(classes)
    true = np.full(len(ytest),k,dtype=int)
    for j,c in enumerate(classes): true[ytest==c] = j
    pred = np.argmax(np.where(accepted,probtest,-1.0),axis=1)
    pred[reject] = k
    score = 1.0 - p.max(axis=1)  # Original float32 p-value convention.
    cov = accepted[known,true[known]]
    n_ur = int(reject[unk].sum())
    row = dict(open_accuracy=float(np.mean(pred==true)),
        open_macro_f1=f1_score(true,pred,labels=np.arange(k+1),average='macro',zero_division=0),
        known_macro_f1=f1_score(true[known],pred[known],labels=np.arange(k),average='macro',zero_division=0),
        unknown_recall=n_ur/int(unk.sum()), unknown_precision=n_ur/int(reject.sum()) if reject.any() else None,
        known_rejection=float(reject[known].mean()), known_coverage=float(cov.mean()),
        known_mean_set=float(size[known].mean()), unknown_mean_set=float(size[unk].mean()),
        ood_auroc=roc_auc_score(unk,score), ood_ap=average_precision_score(unk,score),
        unknown_prevalence=float(unk.mean()))
    assert row['known_coverage'] + row['known_rejection'] <= 1+1e-12
    cr=[]
    for j,c in enumerate(classes):
        mask=ytest==c
        coverage=float(accepted[mask,j].mean()); rejection=float(reject[mask].mean())
        assert coverage+rejection <= 1+1e-12
        cr.append(dict(traffic_class=str(c),fit_n=int(np.sum(yfit==c)),
                       calibration_n=int(np.sum(ycal==c)),test_n=int(mask.sum()),
                       coverage=coverage,rejection=rejection,mean_set=float(size[mask].mean()),
                       final_label_recall=float(np.mean(pred[mask]==j))))
    return row,cr



def atomic_json(path, obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,default=str,allow_nan=False)); tmp.replace(path)


def fingerprint(df):
    h=hashlib.sha256()
    h.update(str(list(zip(df.columns,map(str,df.dtypes)))).encode())
    for i in range(0,len(df),100_000):
        h.update(pd.util.hash_pandas_object(df.iloc[i:i+100_000],index=False).to_numpy().tobytes())
    return h.hexdigest()



def run_capture_audit(train,test,out=OUT,zip_base=ZIP_BASE,strict=True):
    out=Path(out)
    cols=[c for c in train if c!='label']
    assert train.columns.tolist()==test.columns.tolist()
    assert set(train.label)==set(test.label)==set(HOLDOUTS)
    assert len(cols)==45 and set(EXCLUDED)<=set(cols), 'Expected the original 45-feature schema'
    allowed=[c for c in cols if c not in EXCLUDED]
    ref=REFERENCE['metadata']
    hashes=dict(train_sha256=fingerprint(train),test_sha256=fingerprint(test))
    hash_ok=all(hashes[k]==ref[k] for k in hashes)
    version_ok=all(VERSIONS[k]==ref['versions'][k] for k in VERSIONS)
    if strict and not hash_ok and not REFIT_REFERENCE:
        raise RuntimeError('Loaded data or row order differ from archived seed-42 run. Restore the original data, or explicitly enable paired reference refits with IOMT_CAPTURE_REFIT_REFERENCE=1 before running.')
    if strict and not version_ok and not REFIT_REFERENCE:
        print('WARNING: Software versions differ from archived reference. Reuse comparison is conditional on version equivalence. For strict paired comparisons set IOMT_CAPTURE_REFIT_REFERENCE=1 and use a fresh output folder.',flush=True)
    out.mkdir(parents=True,exist_ok=True)
    cp=out/'checkpoints';cp.mkdir(exist_ok=True)
    meta=dict(seed=SEED,alpha=ALPHA,excluded=EXCLUDED,allowed=allowed,versions=VERSIONS,
              hashes=hashes,archive_hash_match=hash_ok,archive_versions_match=version_ok,
              refit_reference=REFIT_REFERENCE,train_counts=train.label.value_counts().to_dict(),
              test_counts=test.label.value_counts().to_dict(),workers=WORKERS,mi_sample_size=200000,
              code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              reference_note='Seed-42 metrics from statistical reliability archive; Benign control differs from submitted Table V. Five attack references reused from component ablation; their prior row fingerprints unavailable. Original notebook feature lists agree exactly with archived seed-42 lists.',
              scope='Sensitivity to removing suspected proxies; not proof of capture dependence or absence of remaining spurious signals. Same loaded subset; no restoration of omitted data.')
    mp=out/'metadata.json'
    if mp.exists() and json.loads(mp.read_text())!=meta:
        raise RuntimeError('Existing checkpoints have different metadata. Set IOMT_CAPTURE_OUT to a new directory; old files remain unchanged.')
    atomic_json(mp,meta)
    def path(variant,task,name): return cp/f'{variant}_{task}_{name.replace(" ","_")}.json'
    def save(variant,task,name,metrics,features,ranking,classes=None):
        assert len(features)==15 and len(set(features))==15
        if variant=='excluded': assert not set(features)&set(EXCLUDED)
        item=dict(variant=variant,task=task,configuration=name,seed=SEED,metrics=metrics,
                  features=features,classes=classes or [],source='new_fit')
        atomic_json(path(variant,task,name),item)
        print(variant,task,name,'completed',{k:round(v,4) if v is not None else None for k,v in metrics.items()},flush=True)
    def rank_save(variant,task,name,ranking):
        ranking.to_csv(out/f'{variant}_{task}_{name}_mi_ranking.csv',index=False)
    for variant,eligible in ([('reference_refit',cols)] if REFIT_REFERENCE else [])+[('excluded',allowed)]:
        pending=[n for n in CLOSED_MODELS if not path(variant,'closed',n).exists()]
        if pending:
            xf,xt,_,features,ranking=prepare(train,test,train.label,SEED,eligible)
            rank_save(variant,'closed','shared',ranking)
            enc=LabelEncoder().fit(train.label);yf=enc.transform(train.label);yt=enc.transform(test.label)
            for name in pending:
                print('Fitting',variant,'closed',name,flush=True)
                model=fit_model(name,SEED,xf,yf)
                save(variant,'closed',name,closed_metrics(model,xt,yt),features,ranking)
                del model;gc.collect()
            del xf,xt,yf,yt;gc.collect()
        if not path(variant,'binary','LightGBM').exists():
            yf=(train.label!='Benign').astype(int);yt=(test.label!='Benign').astype(int).to_numpy()
            xf,xt,_,features,ranking=prepare(train,test,yf,SEED,eligible)
            rank_save(variant,'binary','LightGBM',ranking)
            model=fit_model('LightGBM',SEED,xf,yf.to_numpy())
            save(variant,'binary','LightGBM',binary_metrics(model,xt,yt),features,ranking)
            del model,xf,xt,yf,yt;gc.collect()
        for held in HOLDOUTS:
            if path(variant,'open',held).exists(): continue
            ids=np.flatnonzero(train.label.to_numpy()!=held)
            fit,cal=train_test_split(ids,test_size=0.20,random_state=SEED,stratify=train.label.iloc[ids])
            assert len(np.intersect1d(fit,cal))==0
            # Subset only eligible columns plus labels to minimize peak memory.
            ff=train.iloc[fit][eligible+['label']]; cc=train.iloc[cal][eligible+['label']]
            yf=ff.label.to_numpy();yc=cc.label.to_numpy();yt=test.label.to_numpy()
            assert held not in yf and held not in yc
            xf,xt,xc,features,ranking=prepare(ff,test,ff.label,SEED,eligible,cc)
            del ff,cc;gc.collect()
            rank_save(variant,'open',held,ranking)
            model=fit_model('LightGBM',SEED,xf,yf)
            metrics,classes=open_metrics(model,xc,xt,yc,yt,yf,held)
            save(variant,'open',held,metrics,features,ranking,classes)
            del model,xf,xt,xc,yf,yc,yt;gc.collect()
    archived=[dict(r,variant='archived_reference') for r in REFERENCE['runs']]
    fitted=[json.loads(p.read_text()) for p in sorted(cp.glob('*.json'))]
    expected=24 if REFIT_REFERENCE else 12
    assert len(fitted)==expected,(len(fitted),expected)
    all_runs=archived+fitted
    rows=[]; features=[]; classes=[]
    for r in all_runs:
        key={k:r[k] for k in ('variant','task','configuration','seed','source')}
        rows.append(key|r['metrics'])
        features.extend(key|dict(rank=i,feature=f) for i,f in enumerate(r['features'],1))
        classes.extend(key|c for c in r.get('classes',[]))
    m=pd.DataFrame(rows); f=pd.DataFrame(features)
    m.to_csv(out/'metrics.csv',index=False);f.to_csv(out/'selected_features.csv',index=False)
    pd.DataFrame(classes).to_csv(out/'class_metrics.csv',index=False)
    # Exactly eight selection runs; deduplicate shared closed-set list.
    f['selection_run']=np.where(f.task=='closed','Six-class',np.where(f.task=='binary','Binary','LOCO '+f.configuration))
    f8=f[['variant','selection_run','rank','feature']].drop_duplicates()
    for var,g in f8.groupby('variant'):
        assert len(g)==120 and not g.duplicated(['selection_run','rank']).any(),var
    f8.to_csv(out/'eight_selection_runs.csv',index=False)
    wide=f8.pivot(index=['variant','selection_run'],columns='rank',values='feature').reset_index()
    wide.to_csv(out/'feature_lists_wide.csv',index=False)
    ref_variant='reference_refit' if REFIT_REFERENCE else 'archived_reference'
    comparisons=[]
    for r in fitted:
        if r['variant']!='excluded':continue
        base=next(b for b in all_runs if b['variant']==ref_variant and b['task']==r['task'] and b['configuration']==r['configuration'])
        for metric,value in r['metrics'].items():
            b=base['metrics'].get(metric)
            if value is None or b is None: continue
            comparisons.append(dict(task=r['task'],configuration=r['configuration'],metric=metric,reference_source=ref_variant,reference=b,excluded=value,delta=value-b))
    pd.DataFrame(comparisons).to_csv(out/'paired_comparison.csv',index=False)
    changes=[]
    for (var,run),g in f8.groupby(['variant','selection_run']):
        if var!='excluded':continue
        b=f8[(f8.variant==ref_variant)&(f8.selection_run==run)].sort_values('rank').feature.tolist()
        a=g.sort_values('rank').feature.tolist()
        changes.append(dict(selection_run=run,reference_features=json.dumps(b),new_features=json.dumps(a),
              excluded_in_reference=json.dumps([x for x in b if x in EXCLUDED]),
              common_count=len(set(b)&set(a)),jaccard=len(set(b)&set(a))/len(set(b)|set(a))))
    pd.DataFrame(changes).to_csv(out/'feature_changes.csv',index=False)
    shutil.make_archive(str(zip_base),'zip',root_dir=out)
    print('Saved',str(zip_base)+'.zip',flush=True)
    return m

if __name__=='__main__':
    for name in ('train_df','test_df','select_top_features','build_preprocessor'):
        if name not in globals():raise RuntimeError('Run original notebook through Cell 11 and use runpy with notebook globals: missing '+name)
    capture_audit_results=run_capture_audit(train_df,test_df)
