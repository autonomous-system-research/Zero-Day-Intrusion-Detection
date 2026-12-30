"""IEEE TCE revision: DoS/DDoS feature/confidence/confusion diagnostics.
Run after Cell 11 of multi_IoMT(1).ipynb with %run -i.
No test-based feature selection, hyperparameter changes, or threshold tuning.
Five original 80/20 models are refitted once; no new classifier.
"""
import gc
import json
import os
import shutil
import numpy as np
import pandas as pd
import scipy
import sklearn
import lightgbm
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score

NF_SEED = 42
NF_ALPHA = 0.05
NF_ATTACKS = ('DDoS', 'DoS', 'MQTT', 'Recon', 'Spoofing')
NF_LABELS = ('Benign', *NF_ATTACKS)
NF_OUT = '/content/iomt_novelty_failure_analysis'
# Original Table V: unknown recall, known rejection, OOD AUROC, coverage, AP.
NF_REFERENCE = {
    'DDoS': (0.0109, 0.0699, 0.4553, 0.9244, 0.5974),
    'DoS': (0.9983, 0.0177, 0.9975, 0.9794, 0.9917),
    'MQTT': (0.9771, 0.2545, 0.9487, 0.7437, 0.6985),
    'Recon': (0.7994, 0.2528, 0.8537, 0.7455, 0.4620),
    'Spoofing': (0.4094, 0.2663, 0.6608, 0.7337, 0.0015),
}
NF_QUANTILES = (0, .01, .05, .25, .50, .75, .95, .99, 1)
NF_QNAMES = ('min', 'q01', 'q05', 'q25', 'median', 'q75', 'q95', 'q99', 'max')


def nf_summary(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    result = {'n_finite': len(values), 'mean': np.nan, 'sd': np.nan,
              **dict.fromkeys(NF_QNAMES, np.nan)}
    if len(values):
        result.update(mean=float(values.mean()), sd=float(values.std(ddof=0)))
        result.update(zip(NF_QNAMES, np.quantile(values, NF_QUANTILES)))
    return result


def nf_numeric(series):
    a = pd.to_numeric(series, errors='coerce').to_numpy(dtype=np.float64,
                                                       na_value=np.nan)
    return a[np.isfinite(a)]


def nf_ks(a, b):
    """Exact empirical KS distance, including ties; no independence-based p-value."""
    if not len(a) or not len(b):
        return np.nan
    a, b = np.sort(a), np.sort(b)
    # Evaluate both right-continuous empirical CDFs on their combined support.
    return float(max(np.max(np.abs(np.searchsorted(a, a, side='right') / len(a)
                                  - np.searchsorted(b, a, side='right') / len(b))),
                     np.max(np.abs(np.searchsorted(a, b, side='right') / len(a)
                                  - np.searchsorted(b, b, side='right') / len(b)))))


def nf_categories(series):
    # The tagged tuples distinguish missing values from genuine strings.
    # Value counts before tagging avoid materializing a tuple per observation.
    counts = series.value_counts(dropna=True)
    d = {(False, str(k)): int(v) for k, v in counts.items()}
    d[(True, '')] = int(series.isna().sum())
    return pd.Series(d, dtype=float) / len(series)


def nf_feature_diagnostics(held, features, fit_df, test_df, importance, rank):
    """Raw distributions on selected features, before imputation/encoding.
    Compare held-out test traffic to every retained class in both fit and test.
    No statistics from these comparisons feed the model or calibration.
    """
    summaries, distances, categories = [], [], []
    counterpart = 'DoS' if held == 'DDoS' else 'DDoS'
    fit_masks = {c: fit_df.label.eq(c) for c in NF_LABELS if c != held}
    test_masks = {c: test_df.label.eq(c) for c in NF_LABELS}
    for f in features:
        numeric = pd.api.types.is_numeric_dtype(fit_df[f])
        common = {'held_out': held, 'feature': f, 'mi_rank': rank[f],
                  'gain_fraction': importance[f], 'feature_type': 'numeric' if numeric else 'categorical'}
        distributions = {}
        for partition, frame, masks in [('fit', fit_df, fit_masks), ('test', test_df, test_masks)]:
            for c, mask in masks.items():
                series = frame.loc[mask, f]
                n = len(series)
                assert n > 0
                row = {**common, 'partition': partition, 'true_class': c, 'n': n}
                if numeric:
                    a = nf_numeric(series)
                    distributions[partition, c] = a
                    row.update(nf_summary(a))
                    row['missing_or_nonfinite_fraction'] = 1 - len(a) / n
                    row['zero_fraction_finite'] = float(np.mean(a == 0)) if len(a) else np.nan
                else:
                    a = nf_categories(series)
                    distributions[partition, c] = a
                    row['missing_or_nonfinite_fraction'] = float(series.isna().mean())
                    row['n_categories_nonzero'] = int((a > 0).sum())
                    # Save most common categories for interpretation, not used for distance.
                    for key, frac in a[a > 0].nlargest(10).items():
                        categories.append({**common, 'partition': partition, 'true_class': c,
                                           'is_missing': key[0], 'category': key[1], 'fraction': frac})
                summaries.append(row)
        a = distributions['test', held]
        for (partition, c), b in distributions.items():
            if c == held:
                continue
            row = {**common, 'unseen_partition': 'test', 'reference_partition': partition,
                   'reference_class': c, 'is_dos_ddos_counterpart': c == counterpart}
            if numeric:
                row['ks_distance'] = nf_ks(a, b)
                if len(a) and len(b):
                    lo, med, hi = np.quantile(b, [.01, .5, .99])
                    row['unseen_median'] = float(np.median(a))
                    row['reference_median'] = float(med)
                    row['reference_q01'] = float(lo)
                    row['reference_q99'] = float(hi)
                    row['unseen_outside_reference_q01_q99'] = float(np.mean((a < lo) | (a > hi)))
                    row['unseen_n_finite'], row['reference_n_finite'] = len(a), len(b)
            else:
                row['total_variation_distance'] = float(.5 * a.subtract(b, fill_value=0).abs().sum())
            distances.append(row)
    return summaries, distances, categories


def nf_confidence_rows(held, partition, y, prob, p, pred, classes):
    """Full empirical summaries by true class; test unseen subgroups by outcome."""
    rows = []
    maxprob = prob.max(axis=1)
    ordered = np.sort(prob, axis=1)
    margin = ordered[:, -1] - ordered[:, -2]
    del ordered
    entropy = -(prob * np.log(np.maximum(prob, np.finfo(np.float64).tiny))).sum(axis=1) / np.log(len(classes))
    maxp = p.max(axis=1) if p is not None else None
    groups = [(str(c), 'all', y == c) for c in sorted(set(y))]
    if partition == 'test':
        for route, mask in [('Unknown', pred == 'Unknown'), ('Benign', pred == 'Benign'),
                            ('retained_attack', (pred != 'Unknown') & (pred != 'Benign'))]:
            groups.append((held, route, (y == held) & mask))
    for origin, subgroup, mask in groups:
        n = int(mask.sum())
        if not n:
            continue
        arrays = [('max_probability', '', maxprob), ('probability_margin', '', margin),
                  ('normalized_entropy', '', entropy)]
        if p is not None:
            arrays.append(('max_conformal_p', '', maxp))
        for j, c in enumerate(classes):
            arrays.append(('candidate_probability', str(c), prob[:, j]))
            if p is not None:
                arrays.append(('candidate_conformal_p', str(c), p[:, j]))
        for measure, candidate, a in arrays:
            vals = a[mask]
            row = {'held_out': held, 'partition': partition, 'true_class': origin,
                   'subgroup': subgroup, 'n': n, 'measure': measure, 'candidate_class': candidate,
                   **nf_summary(vals)}
            if measure.endswith('conformal_p'):
                row['fraction_above_alpha'] = float(np.mean(vals > NF_ALPHA))
            rows.append(row)
    return rows


def nf_run_one(held):
    print('\n===== Held out:', held, '=====', flush=True)
    known = train_df[train_df.label != held].copy()
    fit_df, cal_df = train_test_split(known, test_size=.20, stratify=known.label,
                                     random_state=NF_SEED)
    del known
    features, mi = select_top_features(fit_df.drop(columns='label'), fit_df.label,
                                      k=15, sample_size=200_000, seed=NF_SEED)
    pre = build_preprocessor(fit_df[features])
    X_fit = np.asarray(pre.fit_transform(fit_df[features]), dtype=np.float32)
    X_cal = np.asarray(pre.transform(cal_df[features]), dtype=np.float32)
    X_test = np.asarray(pre.transform(test_df[features]), dtype=np.float32)
    y_fit, y_cal, y = (df.label.to_numpy() for df in (fit_df, cal_df, test_df))
    assert held not in y_fit and held not in y_cal
    model = LGBMClassifier(n_estimators=300, learning_rate=.05, num_leaves=31,
                           subsample=.9, colsample_bytree=.9, class_weight='balanced',
                           n_jobs=-1, random_state=NF_SEED, verbosity=-1).fit(X_fit, y_fit)
    del X_fit
    classes = np.asarray(model.classes_)
    assert set(classes) == set(y_cal) == set(NF_LABELS) - {held}
    pc, pt = model.predict_proba(X_cal), model.predict_proba(X_test)
    del X_cal, X_test
    for prob in (pc, pt):
        assert np.isfinite(prob).all() and np.allclose(prob.sum(axis=1), 1)
    # Map importance in actual ColumnTransformer output order, not MI order.
    names = list(pre.get_feature_names_out())
    names = [str(s).split('__', 1)[1] for s in names]
    assert len(names) == model.n_features_in_ and len(set(names)) == len(names)
    assert set(names) == set(features), 'Unexpected dropped or expanded features; inspect preprocessing.'
    gains = model.booster_.feature_importance(importance_type='gain')
    splits = model.booster_.feature_importance(importance_type='split')
    importance = dict(zip(names, gains / max(float(gains.sum()), np.finfo(float).tiny)))
    splitmap = dict(zip(names, splits))
    rank = {f: j+1 for j, f in enumerate(features)}
    mi_map = mi.set_index('Feature')['MI'].to_dict()
    feature_rows = [{'held_out': held, 'feature': f, 'mi_rank': rank[f], 'mi_score': mi_map[f],
                     'gain_fraction': importance[f], 'split_count': int(splitmap[f])} for f in features]
    del pre, model
    p = np.empty(pt.shape, dtype=np.float32)
    cutoff_rows = []
    for j, c in enumerate(classes):
        scores = np.sort(1.0 - pc[y_cal == c, j])
        n = len(scores)
        assert n > 0
        p[:, j] = (1.0 + n - np.searchsorted(scores, 1.0 - pt[:, j], side='left')) / (n + 1.0)
        # Find the last rank that satisfies the same float32 p-value comparison.
        # Acceptance is equivalent to a candidate score <= the stored cutoff
        # (unless all possible p-values exceed alpha, then +inf).
        p_by_pos = ((1.0 + n - np.arange(n + 1)) / (n + 1.0)).astype(np.float32)
        max_pos = int(np.flatnonzero(p_by_pos > NF_ALPHA)[-1])
        cutoff = float(scores[max_pos]) if max_pos < n else np.inf
        assert np.array_equal(p[:, j] > NF_ALPHA, (1.0 - pt[:, j]) <= cutoff)
        cutoff_rows.append({'held_out': held, 'candidate_class': str(c), 'n_calibration': n,
                            'nonconformity_cutoff_inclusive': cutoff,
                            'equivalent_probability_cutoff': 1 - cutoff,
                            **nf_summary(pc[y_cal == c, j])})
    accept = p > NF_ALPHA
    sizes = accept.sum(axis=1)
    raw_pred = classes[pt.argmax(axis=1)]
    pred = np.full(len(y), 'Unknown', dtype=object)
    nonempty = sizes > 0
    pred[nonempty] = classes[np.where(accept[nonempty], pt[nonempty], -1).argmax(axis=1)]
    unknown = y == held
    known = ~unknown
    reject = pred == 'Unknown'
    assert np.array_equal(reject, p.max(axis=1) <= NF_ALPHA)
    known_cov = sum(int((p[y == c, j] > NF_ALPHA).sum()) for j, c in enumerate(classes)) / known.sum()
    ood_score = 1.0 - p.max(axis=1)
    result = {'held_out': held, 'alpha': NF_ALPHA, 'n_fit': len(y_fit), 'n_calibration': len(y_cal),
              'n_test': len(y), 'n_held_out': int(unknown.sum()),
              'unknown_recall': float(reject[unknown].mean()), 'known_rejection': float(reject[known].mean()),
              'ood_auroc': roc_auc_score(unknown, ood_score),
              'aggregate_known_coverage': known_cov, 'ood_ap': average_precision_score(unknown, ood_score)}
    # Report final destinations for every unseen attack; denominator is the held-out test class.
    n = int(unknown.sum())
    nu = int((unknown & reject).sum())
    nb = int((unknown & (pred == 'Benign')).sum())
    na = n - nu - nb
    assert na == int((unknown & ~reject & (pred != 'Benign')).sum())
    result.update(unknown_count=nu, retained_attack_count=na, benign_count=nb,
                  retained_attack_fraction=na/n, benign_fraction=nb/n,
                  alert_or_inspection_fraction=(nu+na)/n,
                  raw_benign_fraction=float(np.mean(raw_pred[unknown] == 'Benign')),
                  benign_to_unknown_fraction=float(reject[y == 'Benign'].mean()),
                  benign_to_attack_fraction=float(np.mean((pred[y == 'Benign'] != 'Unknown') &
                                                          (pred[y == 'Benign'] != 'Benign'))))
    confusion = []
    for stage, labels, output in [('raw_argmax', classes, raw_pred),
                                   ('conformal_final', [*classes, 'Unknown'], pred)]:
        for c in NF_LABELS:
            mask = y == c
            denom = int(mask.sum())
            for dest in labels:
                count = int((output[mask] == dest).sum())
                confusion.append({'held_out': held, 'stage': stage, 'true_class': c,
                                  'predicted_class': str(dest), 'count': count,
                                  'true_class_n': denom, 'fraction': count/denom})
            assert sum(r['count'] for r in confusion if r['stage'] == stage and r['true_class'] == c) == denom
    # Explicitly trace raw-to-final transitions of unseen samples.
    transitions = []
    for c in classes:
        for dest in [*classes, 'Unknown']:
            count = int((unknown & (raw_pred == c) & (pred == dest)).sum())
            transitions.append({'held_out': held, 'raw_class': str(c), 'final_class': str(dest),
                                'count': count, 'fraction_of_unseen': count/n})
    assert sum(r['count'] for r in transitions) == n
    confidence, summaries, distances, categories = [], [], [], []
    if held in ('DDoS', 'DoS'):
        # Full class- and route-conditioned confidence, including actual candidate
        # support and calibration true-label probabilities for each retained class.
        confidence += nf_confidence_rows(held, 'calibration', y_cal, pc, None, None, classes)
        confidence += nf_confidence_rows(held, 'test', y, pt, p, pred, classes)
        del pc, pt, p, accept, sizes, pred, raw_pred
        gc.collect()
        summaries, distances, categories = nf_feature_diagnostics(
            held, features, fit_df, test_df, importance, rank)
    print({k: result[k] for k in ('unknown_recall', 'retained_attack_fraction',
                                 'benign_fraction', 'alert_or_inspection_fraction', 'ood_auroc')}, flush=True)
    return {'attack_destinations': [result], 'confusion_patterns': confusion,
            'unseen_transitions': transitions, 'selected_features': feature_rows,
            'calibration_cutoffs': cutoff_rows, 'confidence_distributions': confidence,
            'feature_distributions': summaries, 'feature_distances': distances,
            'categorical_top_values': categories}


def run_novelty_failure_analysis():
    assert set(train_df.label.unique()) == set(test_df.label.unique()) == set(NF_LABELS)
    os.makedirs(NF_OUT, exist_ok=True)
    files = {}
    for held in NF_ATTACKS:
        for name, rows in nf_run_one(held).items():
            files.setdefault(name, []).extend(rows)
            if files[name]:
                pd.DataFrame(files[name]).to_csv(os.path.join(NF_OUT, name + '.csv'), index=False)
        gc.collect()
    destinations = pd.DataFrame(files['attack_destinations'])
    checks = []
    for _, r in destinations.iterrows():
        for metric, expected in zip(('unknown_recall', 'known_rejection', 'ood_auroc',
                                     'aggregate_known_coverage', 'ood_ap'), NF_REFERENCE[r.held_out]):
            actual = float(r[metric])
            checks.append({'held_out': r.held_out, 'metric': metric, 'published': expected,
                           'recomputed': actual, 'match_4dp': f'{actual:.4f}' == f'{expected:.4f}'})
    check = pd.DataFrame(checks)
    check.to_csv(os.path.join(NF_OUT, 'reference_check.csv'), index=False)
    print('\nReference matches:', int(check.match_4dp.sum()), '/', len(check))
    if not check.match_4dp.all():
        print('WARNING: investigate discrepancies before interpreting results.')
        print(check[~check.match_4dp].to_string(index=False))
    with open(os.path.join(NF_OUT, 'metadata.json'), 'w') as f:
        json.dump({'seed': NF_SEED, 'alpha': NF_ALPHA, 'holdouts': NF_ATTACKS,
                   'fit_fraction': .8, 'calibration_fraction': .2, 'mi_k': 15, 'mi_sample_size': 200000,
                   'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__,
                   'sklearn': sklearn.__version__, 'lightgbm': lightgbm.__version__,
                   'feature_diagnostics': 'raw selected features; all finite observations for numeric KS and quantiles; categorical TV includes missing; fit and test references',
                   'confidence': 'descriptive probability, margin, normalized entropy, class p-value and max p-value summaries; no independence-based significance tests',
                   'interpretation': 'Unknown routes to secondary inspection; retained attack is a known attack alert; combined fraction is not novelty recall or verified operational detection'}, f, indent=2)
    print('\n', destinations[['held_out', 'n_held_out', 'unknown_count', 'retained_attack_count',
                               'benign_count', 'unknown_recall', 'retained_attack_fraction',
                               'benign_fraction', 'alert_or_inspection_fraction']].to_string(index=False))
    print('\nSaved:', shutil.make_archive(NF_OUT, 'zip', NF_OUT))
    return destinations


novelty_failure_df = run_novelty_failure_analysis()
