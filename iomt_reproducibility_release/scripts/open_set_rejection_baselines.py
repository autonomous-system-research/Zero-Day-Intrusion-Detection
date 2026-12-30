# IEEE TCE revision: controlled open-set rejection comparison.
# Run in the original notebook after loading train_df/test_df and defining
# select_top_features() and build_preprocessor(). No closed-set reruns needed.

import gc
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score
from sklearn.ensemble import IsolationForest
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier

SEED = 42
ALPHA = 0.05
HOLDOUTS = ['DDoS', 'DoS', 'MQTT', 'Recon', 'Spoofing']
OUT_DIR = '/content/iomt_results'


def conformal_pvalues(prob, class_scores):
    # Same score, +1 correction, >= tie rule and float32 p-values
    # as the submitted primary experiment's notebook.
    p = np.empty(prob.shape, dtype=np.float32)
    for j, scores in enumerate(class_scores):
        pos = np.searchsorted(scores, 1.0 - prob[:, j], side='left')
        p[:, j] = (1.0 + len(scores) - pos) / (len(scores) + 1.0)
    return p


def pooled_novelty(prob, pooled_scores):
    # All candidates use the same calibration distribution. The maximum
    # pooled conformal p-value is attained by the maximum-probability class.
    s = 1.0 - prob.max(axis=1)
    pos = np.searchsorted(pooled_scores, s, side='left')
    return 1.0 - (1.0 + len(pooled_scores) - pos) / (len(pooled_scores) + 1.0)


def matched_threshold(known_scores, n_reject):
    """High score = more novel. Match expected rejection count using
    a threshold and, when necessary, randomization at an exact score tie.
    Only known-origin scores enter this calculation.
    """
    s = np.asarray(known_scores, dtype=np.float64)
    n = len(s)
    assert n > 0 and 0 <= n_reject <= n and np.isfinite(s).all()
    if n_reject == 0:
        return float(s.max()), 0.0
    if n_reject == n:
        return float(s.min()), 1.0
    threshold = float(np.partition(s, n - n_reject)[n - n_reject])
    above = np.count_nonzero(s > threshold)
    tied = np.count_nonzero(s == threshold)
    q = (n_reject - above) / tied
    assert 0.0 <= q <= 1.0
    return threshold, float(q)


def reject_with_ties(scores, threshold, q, uniforms):
    return (scores > threshold) | ((scores == threshold) & (uniforms < q))


def expected_rejection(scores, threshold, q):
    return float(np.mean(scores > threshold) + q * np.mean(scores == threshold))


def mahalanobis_scores(X_fit, y_fit, classes, X_cal, X_test, batch=100_000):
    # Fit-only standardization and class-specific shrinkage covariance.
    # Novelty is the minimum squared Mahalanobis distance to a known class.
    scaler = StandardScaler().fit(X_fit)
    params = []
    for cls in classes:
        z = scaler.transform(X_fit[y_fit == cls].astype(np.float64))
        est = LedoitWolf(store_precision=False).fit(z)
        cov = est.covariance_ + 1e-6 * np.eye(z.shape[1])
        params.append((est.location_, np.linalg.inv(cov)))
        del z, est, cov

    def score(X):
        out = np.empty(len(X), dtype=np.float64)
        for start in range(0, len(X), batch):
            stop = min(start + batch, len(X))
            z = scaler.transform(X[start:stop].astype(np.float64))
            best = np.full(len(z), np.inf)
            for mu, precision in params:
                d = z - mu
                dist = np.einsum('ij,jk,ik->i', d, precision, d, optimize=True)
                best = np.minimum(best, np.maximum(dist, 0.0))
            out[start:stop] = best
        return out

    return score(X_cal), score(X_test)


def evaluate_holdout(held_out):
    print(f'\n===== Held-out: {held_out} =====', flush=True)
    # Exactly the original 80/20 stratified split, ordering and seed.
    known_train = train_df[train_df['label'] != held_out].copy()
    fit_df, cal_df = train_test_split(
        known_train, test_size=0.20, stratify=known_train['label'],
        random_state=SEED
    )
    del known_train
    features, _ = select_top_features(
        fit_df.drop(columns='label'), fit_df['label'],
        k=15, sample_size=200_000, seed=SEED
    )
    preprocessor = build_preprocessor(fit_df[features])
    X_fit = np.asarray(preprocessor.fit_transform(fit_df[features]), dtype=np.float32)
    X_cal = np.asarray(preprocessor.transform(cal_df[features]), dtype=np.float32)
    X_test = np.asarray(preprocessor.transform(test_df[features]), dtype=np.float32)
    y_fit = fit_df['label'].to_numpy()
    y_cal = cal_df['label'].to_numpy()
    del fit_df, cal_df
    gc.collect()
    assert held_out not in y_fit and held_out not in y_cal
    print(f'Fit={len(X_fit):,}; calibration={len(X_cal):,}; test={len(X_test):,}')
    print('Features:', features, flush=True)

    # Keep the original LightGBM configuration unchanged.
    model = LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=31,
        subsample=0.9, colsample_bytree=0.9, class_weight='balanced',
        n_jobs=-1, random_state=SEED, verbosity=-1
    ).fit(X_fit, y_fit)
    classes = np.asarray(model.classes_)
    unknown_id = len(classes)
    known_ids = np.arange(unknown_id)
    class_to_id = {c: j for j, c in enumerate(classes)}
    assert set(y_cal) == set(classes)
    cal_ids = pd.Series(y_cal).map(class_to_id).to_numpy(dtype=int)
    test_labels = test_df['label'].to_numpy()
    is_unknown = test_labels == held_out
    is_known = ~is_unknown
    y_test = pd.Series(test_labels).map(class_to_id).fillna(unknown_id).to_numpy(dtype=int)
    assert np.array_equal(y_test == unknown_id, is_unknown)

    prob_cal = model.predict_proba(X_cal)
    prob_test = model.predict_proba(X_test)
    for p in (prob_cal, prob_test):
        assert np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1.0)
    true_cal_scores = 1.0 - prob_cal[np.arange(len(y_cal)), cal_ids]
    class_scores = [np.sort(true_cal_scores[cal_ids == j]) for j in known_ids]
    pooled_scores = np.sort(true_cal_scores)

    # Reference CCR at the manuscript's fixed alpha.
    p_cal = conformal_pvalues(prob_cal, class_scores)
    p_test = conformal_pvalues(prob_test, class_scores)
    cal_reject_ccr = p_cal.max(axis=1) <= ALPHA
    accepted = p_test > ALPHA
    reject_ccr = ~accepted.any(axis=1)
    ccr_pred = np.argmax(np.where(accepted, prob_test, -1.0), axis=1)
    ccr_pred[reject_ccr] = unknown_id
    score_ccr = 1.0 - p_test.max(axis=1)
    n_cal_target = int(cal_reject_ccr.sum())
    n_test_target = int(reject_ccr[is_known].sum())
    cal_target = n_cal_target / len(y_cal)
    test_target = n_test_target / int(is_known.sum())
    coverage = np.mean(accepted[is_known, y_test[is_known]])
    print(f'CCR reference: calibration rejection={cal_target:.6f}, '
          f'test known rejection={test_target:.6f}, '
          f'test unknown recall={reject_ccr[is_unknown].mean():.6f}, '
          f'test known coverage={coverage:.6f}', flush=True)
    del p_cal, p_test, accepted, cal_reject_ccr

    # Shared known-label classifier for every rejection baseline.
    # Pooled conformal has the same accepted argmax as maximum confidence.
    base_pred = prob_test.argmax(axis=1)
    rng = np.random.default_rng(SEED)
    u_cal = rng.random(len(X_cal))
    u_test = rng.random(len(X_test))
    rows = []

    def collect(method, test_scores, rejects, pred, cal_rate,
                matched_recall, cal_threshold=np.nan, cal_tie=np.nan,
                diagnostic_threshold=np.nan, diagnostic_tie=np.nan):
        pred = pred.copy()
        pred[rejects] = unknown_id
        tp = np.count_nonzero(rejects & is_unknown)
        rows.append({
            'Held-Out Class': held_out,
            'Method': method,
            'Calibration Target': cal_target,
            'Calibration Rejection (realized)': cal_rate,
            'Test Known Rejection': float(rejects[is_known].mean()),
            'Unknown Recall': float(rejects[is_unknown].mean()),
            'Unknown Precision': tp / rejects.sum() if rejects.any() else np.nan,
            'Known-Only Macro F1': f1_score(y_test[is_known], pred[is_known],
                                            labels=known_ids, average='macro', zero_division=0),
            'Open-Set Macro F1': f1_score(y_test, pred, labels=np.arange(unknown_id + 1),
                                         average='macro', zero_division=0),
            'OOD AUROC': roc_auc_score(is_unknown, test_scores),
            'OOD AP': average_precision_score(is_unknown, test_scores),
            'Matched Test Known Rejection': test_target,
            'Matched Test Unknown Recall': matched_recall,
            'Calibration Threshold': cal_threshold,
            'Calibration Tie Probability': cal_tie,
            'Diagnostic Test Threshold': diagnostic_threshold,
            'Diagnostic Test Tie Probability': diagnostic_tie,
            'Fit N': len(X_fit), 'Calibration N': len(X_cal), 'Test N': len(X_test),
            'Selected Features': ', '.join(features)
        })
        print(f"{method}: test known rejection={rows[-1]['Test Known Rejection']:.6f}, "
              f"unknown recall={rows[-1]['Unknown Recall']:.6f}, "
              f"matched-test recall={matched_recall:.6f}", flush=True)

    collect('Class-conditional conformal', score_ccr, reject_ccr, ccr_pred,
            cal_target, float(reject_ccr[is_unknown].mean()))

    def baseline(method, cal_scores, test_scores):
        cal_scores = np.asarray(cal_scores, dtype=np.float64)
        test_scores = np.asarray(test_scores, dtype=np.float64)
        assert np.isfinite(cal_scores).all() and np.isfinite(test_scores).all()
        # Primary operating point: threshold is selected on known calibration
        # data only. Ties are randomized with a fixed seed independent of labels.
        t, q = matched_threshold(cal_scores, n_cal_target)
        assert np.isclose(expected_rejection(cal_scores, t, q), cal_target)
        cal_reject = reject_with_ties(cal_scores, t, q, u_cal)
        test_reject = reject_with_ties(test_scores, t, q, u_test)
        # Secondary retrospective diagnostic: EXACT same expected known-test
        # rejection as CCR. Only known-test scores set this threshold; held-out
        # scores evaluate recall. Not a deployable/calibration-selected threshold.
        t_test, q_test = matched_threshold(test_scores[is_known], n_test_target)
        assert np.isclose(expected_rejection(test_scores[is_known], t_test, q_test), test_target)
        matched_recall = expected_rejection(test_scores[is_unknown], t_test, q_test)
        collect(method, test_scores, test_reject, base_pred,
                float(cal_reject.mean()), matched_recall, t, q, t_test, q_test)

    baseline('Maximum confidence', 1.0 - prob_cal.max(axis=1), 1.0 - prob_test.max(axis=1))
    baseline('Pooled conformal', pooled_novelty(prob_cal, pooled_scores),
             pooled_novelty(prob_test, pooled_scores))
    del prob_cal, prob_test, model, score_ccr, ccr_pred, reject_ccr
    gc.collect()

    print('Fitting Isolation Forest...', flush=True)
    forest = IsolationForest(n_estimators=100, max_samples=256,
                             contamination='auto', random_state=SEED, n_jobs=-1)
    forest.fit(X_fit)
    baseline('Isolation Forest', -forest.score_samples(X_cal), -forest.score_samples(X_test))
    del forest
    gc.collect()

    print('Fitting shrinkage Mahalanobis detector...', flush=True)
    cal_md, test_md = mahalanobis_scores(X_fit, y_fit, classes, X_cal, X_test)
    baseline('Mahalanobis', cal_md, test_md)
    del cal_md, test_md, X_fit, X_cal, X_test
    gc.collect()
    return rows


def run_rejection_comparison():
    os.makedirs(OUT_DIR, exist_ok=True)
    results = []
    for held_out in HOLDOUTS:
        results.extend(evaluate_holdout(held_out))
        # Save after each holdout so completed results survive interruptions.
        pd.DataFrame(results).to_csv(os.path.join(OUT_DIR, 'rejection_baselines.csv'), index=False)
    df = pd.DataFrame(results)
    cols = ['Held-Out Class', 'Method', 'Calibration Target',
            'Calibration Rejection (realized)', 'Test Known Rejection',
            'Unknown Recall', 'Unknown Precision', 'Known-Only Macro F1',
            'OOD AUROC', 'OOD AP', 'Matched Test Known Rejection',
            'Matched Test Unknown Recall']
    print('\nFINAL RESULTS\n')
    print(df[cols].to_string(index=False, float_format=lambda x: f'{x:.6f}'))
    print('\nSaved:', os.path.join(OUT_DIR, 'rejection_baselines.csv'))
    return df


rejection_comparison_df = run_rejection_comparison()
