"""Open-set classifier ablation for IEEE TCE revision.
Run after Cell 11 of multi_IoMT(1).ipynb using %run -i.
Only DDoS and DoS hold-outs; six full model fits. No test-based tuning.
"""
import gc
import json
import os
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
import lightgbm
import xgboost
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight

ABL_SEED = 42
ABL_ALPHA = 0.05
ABL_HOLDOUTS = ('DDoS', 'DoS')
ABL_MODELS = ('LightGBM', 'XGBoost', 'Random Forest')
ABL_OUT = Path('/content/iomt_classifier_ablation')
# Limit parallel tree-building memory, not training sample size or model complexity.
ABL_WORKERS = 2
ABL_REFERENCE = {
    'DDoS': dict(unknown_recall=0.0109, known_rejection=0.0699,
                 ood_auroc=0.4553, ood_ap=0.5974, known_coverage=0.9244,
                 known_macro_f1=0.8767, open_accuracy=0.3242, open_macro_f1=0.6439),
    'DoS': dict(unknown_recall=0.9983, known_rejection=0.0177,
                ood_auroc=0.9975, ood_ap=0.9917, known_coverage=0.9794,
                known_macro_f1=0.8575, open_accuracy=0.9843, open_macro_f1=0.8755),
}


def abl_model(name):
    # Reuse Cell 15's original configurations and Cell 16's weighting policies.
    if name == 'LightGBM':
        return LGBMClassifier(n_estimators=300, learning_rate=0.05,
            num_leaves=31, subsample=0.9, colsample_bytree=0.9,
            class_weight='balanced', n_jobs=-1, random_state=ABL_SEED,
            verbosity=-1)
    if name == 'XGBoost':
        return XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.08,
            subsample=0.9, colsample_bytree=0.9, tree_method='hist',
            eval_metric='mlogloss', n_jobs=ABL_WORKERS, random_state=ABL_SEED)
    if name == 'Random Forest':
        return RandomForestClassifier(n_estimators=250, max_depth=25,
            class_weight='balanced_subsample', n_jobs=ABL_WORKERS,
            random_state=ABL_SEED)
    raise ValueError(name)


def abl_proba(model, X, n_classes, batch=100_000):
    # Batch prediction to reduce peak memory. Keep native probability precision.
    first = model.predict_proba(X[:min(batch, len(X))])
    p = np.empty((len(X), n_classes), dtype=first.dtype)
    p[:len(first)] = first
    for i in range(len(first), len(X), batch):
        p[i:i+batch] = model.predict_proba(X[i:i+batch])
    assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-6)
    return p


def abl_conformal(prob, scores):
    # Same score direction, finite-sample correction, >= ties, and float32
    # p-values as the submitted notebook. Preserve model probability dtype.
    p = np.empty(prob.shape, dtype=np.float32)
    for j, s in enumerate(scores):
        pos = np.searchsorted(s, 1.0 - prob[:, j], side='left')
        p[:, j] = (1.0 + len(s) - pos) / (len(s) + 1.0)
    return p


def abl_matched_recall(pmax, known, n_reject):
    """Retrospective matching to reference LightGBM known-test rejection.
    Reject low max p-values; randomize at exact ties in expectation.
    Use only known-origin test scores to calculate the diagnostic threshold.
    No threshold is deployed, nor used to change the fixed-alpha results.
    """
    v = pmax[known]
    n = len(v)
    assert 0 <= n_reject <= n and n > 0
    if n_reject == 0:
        t, q = float(v.min()), 0.0
    elif n_reject == n:
        t, q = float(v.max()), 1.0
    else:
        t = float(np.partition(v, n_reject - 1)[n_reject - 1])
        q = (n_reject - np.count_nonzero(v < t)) / np.count_nonzero(v == t)
    assert 0 <= q <= 1
    def rate(a):
        return float(np.mean(a < t) + q * np.mean(a == t))
    kr, ur = rate(v), rate(pmax[~known])
    assert np.isclose(kr, n_reject / n, atol=1e-12, rtol=0)
    return kr, ur, t, q


def abl_one_model(name, X_fit, X_cal, X_test, y_fit, y_cal, y_test,
                  classes, held_out, target_reject_count):
    k = len(classes)
    known = y_test < k
    unknown = ~known
    benign_id = list(classes).index('Benign')
    model = abl_model(name)
    print(f'  Fitting {name} on {len(X_fit):,} observations...', flush=True)
    if name == 'XGBoost':
        w = compute_sample_weight(class_weight='balanced', y=y_fit)
        model.fit(X_fit, y_fit, sample_weight=w)
        del w
    else:
        model.fit(X_fit, y_fit)
    assert np.array_equal(model.classes_, np.arange(k)), 'Probability column mismatch'
    pcal = abl_proba(model, X_cal, k)
    ptest = abl_proba(model, X_test, k)
    del model
    gc.collect()
    scores = [np.sort(1.0 - pcal[y_cal == j, j]) for j in range(k)]
    assert all(len(s) > 0 and np.isfinite(s).all() for s in scores)
    del pcal
    p = abl_conformal(ptest, scores)
    pmax = p.max(axis=1)
    accepted = p > ABL_ALPHA
    rejected = ~accepted.any(axis=1)
    assert np.array_equal(rejected, pmax <= ABL_ALPHA)
    pred = np.argmax(np.where(accepted, ptest, -1.0), axis=1)
    pred[rejected] = k
    covered = accepted[known, y_test[known]]
    n_kr = int(rejected[known].sum())
    n_ur = int(rejected[unknown].sum())
    # Continuous novelty score is identical to notebook (float32 subtraction).
    score = 1.0 - pmax
    if target_reject_count is None:
        assert name == 'LightGBM'
        target_reject_count = n_kr
    if name == 'LightGBM':
        # Keep the actual fixed-alpha reference, even if no known observation
        # lies exactly on its threshold. Alternative classifiers match its cost.
        mkr, mur, t, q = n_kr / known.sum(), n_ur / unknown.sum(), float(np.float32(ABL_ALPHA)), 1.0
    else:
        mkr, mur, t, q = abl_matched_recall(pmax, known, target_reject_count)
    cm = confusion_matrix(y_test, pred, labels=np.arange(k+1))
    assert cm.sum() == len(y_test)
    retained_attack_count = int(cm[k, :k].sum() - cm[k, benign_id])
    row = dict(held_out=held_out, classifier=name, alpha=ABL_ALPHA,
        n_fit=len(y_fit), n_calibration=len(y_cal), n_test=len(y_test),
        n_known=int(known.sum()), n_unknown=int(unknown.sum()),
        known_rejected_count=n_kr, unknown_rejected_count=n_ur,
        known_rejection=n_kr / known.sum(), unknown_recall=n_ur / unknown.sum(),
        unknown_precision=n_ur / rejected.sum() if rejected.any() else np.nan,
        ood_auroc=roc_auc_score(unknown, score),
        ood_ap=average_precision_score(unknown, score),
        unknown_prevalence=float(unknown.mean()), known_coverage=float(covered.mean()),
        known_macro_f1=f1_score(y_test[known], pred[known], labels=np.arange(k),
                               average='macro', zero_division=0),
        open_accuracy=float(np.mean(pred == y_test)),
        open_macro_f1=f1_score(y_test, pred, labels=np.arange(k+1),
                              average='macro', zero_division=0),
        unseen_to_retained_attack=retained_attack_count / unknown.sum(),
        unseen_to_benign=int(cm[k, benign_id]) / unknown.sum(),
        matched_test_known_rejection=mkr, matched_test_unknown_recall=mur,
        matched_test_pmax_threshold=t, matched_test_tie_probability=q)
    assert np.isclose(row['unknown_recall'] + row['unseen_to_retained_attack'] +
                      row['unseen_to_benign'], 1.0)
    class_rows = []
    for j, c in enumerate(classes):
        mask = y_test == j
        class_rows.append(dict(held_out=held_out, classifier=name, known_class=c,
            n_fit=int(np.sum(y_fit == j)), n_calibration=len(scores[j]),
            n_test=int(mask.sum()), coverage=float(accepted[mask, j].mean()),
            rejection=float(rejected[mask].mean())))
    all_labels = [*classes, 'Unknown']
    conf_rows = [dict(held_out=held_out, classifier=name, true_label=a,
                      predicted_label=b, count=int(cm[i,j]))
                 for i,a in enumerate(all_labels) for j,b in enumerate(all_labels)]
    print('  ', {m: round(row[m], 6) for m in ('unknown_recall', 'known_rejection',
             'ood_auroc', 'matched_test_unknown_recall')}, flush=True)
    return row, class_rows, conf_rows, target_reject_count


def run_classifier_ablation():
    ABL_OUT.mkdir(parents=True, exist_ok=True)
    # Save after each completed classifier (especially useful for large RF fits).
    rows, class_rows, conf_rows, feature_rows, checks = [], [], [], [], []
    metadata = dict(seed=ABL_SEED, alpha=ABL_ALPHA, holdouts=ABL_HOLDOUTS,
        model_fit_fraction=0.8, calibration_fraction=0.2, mi_k=15,
        mi_sample_size=200000, sklearn=sklearn.__version__, numpy=np.__version__,
        pandas=pd.__version__, lightgbm=lightgbm.__version__, xgboost=xgboost.__version__,
        model_params={n: abl_model(n).get_params() for n in ABL_MODELS},
        weighting={'LightGBM':'balanced', 'XGBoost':'balanced sample weights',
                   'Random Forest':'balanced_subsample'},
        matched_test='Retrospective expected rejection matching; no operational tuning')
    (ABL_OUT / 'metadata.json').write_text(json.dumps(metadata, indent=2, default=str))
    for h in ABL_HOLDOUTS:
        print(f'\n===== Hold-out: {h} =====', flush=True)
        retained = train_df[train_df['label'] != h].copy()
        fit, cal = train_test_split(retained, test_size=0.20,
                                  stratify=retained['label'], random_state=ABL_SEED)
        del retained
        assert h not in fit['label'].values and h not in cal['label'].values
        features, _ = select_top_features(fit.drop(columns='label'), fit['label'],
                              k=15, sample_size=200_000, seed=ABL_SEED)
        assert len(features) == 15
        feature_rows.extend(dict(held_out=h, rank=i+1, feature=f)
                            for i,f in enumerate(features))
        pre = build_preprocessor(fit[features])
        X_fit = np.asarray(pre.fit_transform(fit[features]), dtype=np.float32)
        X_cal = np.asarray(pre.transform(cal[features]), dtype=np.float32)
        X_test = np.asarray(pre.transform(test_df[features]), dtype=np.float32)
        classes = sorted(fit['label'].unique())
        assert len(classes) == 5 and set(cal['label']) == set(classes)
        assert set(test_df['label']) == set(classes) | {h}
        lookup = {c:j for j,c in enumerate(classes)}
        y_fit = fit['label'].map(lookup).to_numpy(dtype=np.int32)
        y_cal = cal['label'].map(lookup).to_numpy(dtype=np.int32)
        y_test = test_df['label'].map({**lookup,h:len(classes)}).to_numpy(dtype=np.int32)
        del fit, cal, pre
        gc.collect()
        print(f'Fit={len(y_fit):,}; Calibration={len(y_cal):,}; Test={len(y_test):,}', flush=True)
        target = None
        for name in ABL_MODELS:
            r, c, cm, target = abl_one_model(name, X_fit, X_cal, X_test, y_fit,
                                            y_cal, y_test, classes, h, target)
            rows.append(r); class_rows.extend(c); conf_rows.extend(cm)
            if name == 'LightGBM':
                for metric, expected in ABL_REFERENCE[h].items():
                    actual = float(r[metric])
                    checks.append(dict(held_out=h, metric=metric, published=expected,
                        recomputed=actual, match_4dp=f'{actual:.4f}' == f'{expected:.4f}'))
            for filename, data in [('classifier_metrics', rows), ('class_coverage', class_rows),
                                    ('confusion_counts', conf_rows), ('selected_features', feature_rows),
                                    ('reference_check', checks)]:
                pd.DataFrame(data).to_csv(ABL_OUT / (filename + '.csv'), index=False)
            gc.collect()
        del X_fit, X_cal, X_test, y_fit, y_cal, y_test
        gc.collect()
    df = pd.DataFrame(rows)
    assert len(df) == 6 and len(class_rows) == 30 and len(checks) == 16
    print('\nLightGBM reference matches:', sum(c['match_4dp'] for c in checks), '/', len(checks))
    if not all(c['match_4dp'] for c in checks):
        print('WARNING: reference discrepancies; inspect reference_check.csv before interpreting.')
    print(df[['held_out','classifier','unknown_recall','known_rejection','ood_auroc',
              'known_coverage','matched_test_known_rejection','matched_test_unknown_recall']]
              .to_string(index=False, float_format=lambda x:f'{x:.6f}'))
    path = shutil.make_archive(str(ABL_OUT), 'zip', str(ABL_OUT))
    print('\nSaved:', path, flush=True)
    return df


if __name__ == '__main__':
    classifier_ablation_df = run_classifier_ablation()
