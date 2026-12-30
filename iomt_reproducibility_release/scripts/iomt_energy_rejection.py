"""Controlled CCR/MSP/energy comparison for the five attack-family LOCO runs.
Run after original notebook Cell 11 with %run -i /content/iomt_energy_rejection.py.
No prior result archive is required. The reference is embedded below.
"""
import gc
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.special import logsumexp, softmax
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score
import lightgbm
from lightgbm import LGBMClassifier

SEED = 42
ALPHA = 0.05
TEMPERATURE = 1.0  # fixed before evaluation; no temperature tuning
HOLDOUTS = ['DDoS', 'DoS', 'MQTT', 'Recon', 'Spoofing']
OUT = Path('/content/iomt_energy_rejection')


def conformal_pvalues(prob, class_scores):
    # Match the original notebook's finite sample correction, ties and dtype.
    p = np.empty(prob.shape, dtype=np.float32)
    for j, scores in enumerate(class_scores):
        pos = np.searchsorted(scores, 1.0 - prob[:, j], side='left')
        p[:, j] = (1.0 + len(scores) - pos) / (len(scores) + 1.0)
    return p


def match_threshold(scores, n_reject):
    """High score means more novel. Match expected rejection with ties."""
    scores = np.asarray(scores, dtype=np.float64)
    n = len(scores)
    assert n and 0 <= n_reject <= n and np.isfinite(scores).all()
    if n_reject == 0:
        return float(scores.max()), 0.0
    if n_reject == n:
        return float(scores.min()), 1.0
    t = float(np.partition(scores, n - n_reject)[n - n_reject])
    q = (n_reject - np.count_nonzero(scores > t)) / np.count_nonzero(scores == t)
    assert 0 <= q <= 1
    return t, float(q)


def expected_rate(scores, t, q):
    return float(np.mean(scores > t) + q * np.mean(scores == t))


def reject(scores, t, q, u):
    return (scores > t) | ((scores == t) & (u < q))


def get_scores(model, X, batch_size=100_000):
    """Obtain true raw margins (not log probabilities) and validate softmax."""
    C = len(model.classes_)
    prob = np.empty((len(X), C), dtype=np.float64)
    energy = np.empty(len(X), dtype=np.float64)
    err = 0.0
    for start in range(0, len(X), batch_size):
        end = min(start + batch_size, len(X))
        x = X[start:end]
        z = np.asarray(model.predict(x, raw_score=True), dtype=np.float64)
        p = np.asarray(model.predict_proba(x), dtype=np.float64)
        assert z.shape == p.shape == (len(x), C)
        assert np.isfinite(z).all() and np.isfinite(p).all()
        p_check = softmax(z, axis=1)
        err = max(err, float(np.max(np.abs(p_check - p))))
        assert np.allclose(p_check, p, rtol=1e-10, atol=1e-12), 'Raw margins do not reproduce predict_proba.'
        prob[start:end] = p
        energy[start:end] = -TEMPERATURE * logsumexp(z / TEMPERATURE, axis=1)
    assert np.isfinite(energy).all()
    return prob, energy, err


def evaluate(held, train, test, select_features, make_preprocessor, model_overrides=None):
    print(f'\n===== Held out: {held} =====', flush=True)
    known_train = train[train['label'] != held].copy()
    fit_df, cal_df = train_test_split(known_train, test_size=0.20,
                                    stratify=known_train['label'], random_state=SEED)
    del known_train
    features, _ = select_features(fit_df.drop(columns='label'), fit_df['label'],
                                  k=15, sample_size=200_000, seed=SEED)
    prep = make_preprocessor(fit_df[features])
    X_fit = np.asarray(prep.fit_transform(fit_df[features]), dtype=np.float32)
    X_cal = np.asarray(prep.transform(cal_df[features]), dtype=np.float32)
    X_test = np.asarray(prep.transform(test[features]), dtype=np.float32)
    y_fit, y_cal = fit_df['label'].to_numpy(), cal_df['label'].to_numpy()
    del fit_df, cal_df, prep
    gc.collect()
    assert held not in y_fit and held not in y_cal
    params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31,
                  subsample=0.9, colsample_bytree=0.9, class_weight='balanced',
                  n_jobs=-1, random_state=SEED, verbosity=-1)
    params.update(model_overrides or {})  # used only by synthetic smoke test
    model = LGBMClassifier(**params).fit(X_fit, y_fit)
    n_fit = len(X_fit)
    del X_fit, y_fit
    classes = list(model.classes_)
    C = len(classes)
    assert C == 5 and set(y_cal) == set(classes)
    mapping = {c: j for j, c in enumerate(classes)}
    cal_ids = pd.Series(y_cal).map(mapping).to_numpy(dtype=int)
    y_test = test['label'].map(mapping).fillna(C).to_numpy(dtype=int)
    unk = test['label'].to_numpy() == held
    known = ~unk
    assert np.array_equal(unk, y_test == C) and unk.any() and known.any()
    prob_cal, energy_cal, err_cal = get_scores(model, X_cal)
    prob_test, energy_test, err_test = get_scores(model, X_test)
    objective = str(model.booster_.params.get('objective'))
    del model, X_cal, X_test
    gc.collect()
    true_scores = 1.0 - prob_cal[np.arange(len(y_cal)), cal_ids]
    class_scores = [np.sort(true_scores[cal_ids == j]) for j in range(C)]
    p_cal = conformal_pvalues(prob_cal, class_scores)
    p_test = conformal_pvalues(prob_test, class_scores)
    cal_ccr = p_cal.max(axis=1) <= ALPHA
    accepted = p_test > ALPHA
    size = accepted.sum(axis=1)
    rej_ccr = size == 0
    base_pred = prob_test.argmax(axis=1)
    ccr_pred = np.argmax(np.where(accepted, prob_test, -1.0), axis=1)
    ccr_pred[rej_ccr] = C
    ccr_score = 1.0 - p_test.max(axis=1)
    cal_target_n = int(cal_ccr.sum())
    test_target_n = int(rej_ccr[known].sum())
    cal_target = cal_target_n / len(y_cal)
    test_target = test_target_n / known.sum()
    # A singleton set does not necessarily contain the probability argmax.
    # Compare the actual CCR rule to a top-class-only threshold rule.
    top_supported = accepted[np.arange(len(test)), base_pred]
    diagnostics = []
    for name, mask in [('Known', known), ('Held-out', unk), ('All', np.ones(len(test), dtype=bool))]:
        n = int(mask.sum())
        diagnostics.append(dict(holdout=held, population=name, n=n,
            empty_rate=float(np.mean(size[mask] == 0)),
            singleton_rate=float(np.mean(size[mask] == 1)),
            multi_rate=float(np.mean(size[mask] >= 2)),
            nonempty_but_argmax_not_supported=int(np.count_nonzero(mask & ~rej_ccr & ~top_supported)),
            singleton_not_argmax=int(np.count_nonzero(mask & (size == 1) & ~top_supported)),
            top_class_only_rejection_rate=float(np.mean(~top_supported[mask])),
            actual_ccr_rejection_rate=float(np.mean(rej_ccr[mask])),
            decision_disagreement_count=int(np.count_nonzero(mask & ~rej_ccr & (ccr_pred != base_pred)))))
    coverage = float(accepted[known, y_test[known]].mean())
    del p_cal, p_test, accepted, true_scores, class_scores
    rng = np.random.default_rng(SEED)
    u_cal = rng.random(len(y_cal))
    u_test = rng.random(len(test))
    rows = []

    def collect(method, scores, rej, pred, cal_real, cal_expected, match_recall, match_known,
                t=np.nan, q=np.nan, td=np.nan, qd=np.nan, test_expected_known=None, test_expected_unknown=None):
        pred = pred.copy()
        pred[rej] = C
        tp = np.count_nonzero(rej & unk)
        rows.append({'Held-Out Class': held, 'Method': method,
            'Calibration Target': cal_target, 'Calibration Rejection (realized)': cal_real,
            'Calibration Rejection (expected)': cal_expected,
            'Test Known Rejection': float(rej[known].mean()),
            'Unknown Recall': float(rej[unk].mean()),
            'Expected Test Known Rejection': float(rej[known].mean()) if test_expected_known is None else test_expected_known,
            'Expected Unknown Recall': float(rej[unk].mean()) if test_expected_unknown is None else test_expected_unknown,
            'Unknown Precision': tp / rej.sum() if rej.any() else np.nan,
            'Known-Only Macro F1': f1_score(y_test[known], pred[known], labels=np.arange(C), average='macro', zero_division=0),
            'Open-Set Macro F1': f1_score(y_test, pred, labels=np.arange(C+1), average='macro', zero_division=0),
            'OOD AUROC': roc_auc_score(unk, scores), 'OOD AP': average_precision_score(unk, scores),
            'Matched Test Known Rejection': match_known, 'Matched Test Unknown Recall': match_recall,
            'Calibration Threshold': t, 'Calibration Tie Probability': q,
            'Diagnostic Test Threshold': td, 'Diagnostic Test Tie Probability': qd,
            'Fit N': n_fit, 'Calibration N': len(y_cal), 'Test N': len(test),
            'Selected Features': ', '.join(features)})
        print(method, 'known rejection:', round(rows[-1]['Test Known Rejection'], 6),
              'unknown recall:', round(rows[-1]['Unknown Recall'], 6),
              'AUROC:', round(rows[-1]['OOD AUROC'], 6), flush=True)

    collect('Class-conditional conformal', ccr_score, rej_ccr, ccr_pred,
            cal_target, cal_target, float(rej_ccr[unk].mean()), test_target)
    for method, sc_cal, sc_test in [
        ('Maximum confidence', 1.0 - prob_cal.max(axis=1), 1.0 - prob_test.max(axis=1)),
        ('Energy', energy_cal, energy_test)]:
        t, q = match_threshold(sc_cal, cal_target_n)
        cal_expected = expected_rate(sc_cal, t, q)
        assert np.isclose(cal_expected, cal_target, atol=1e-12, rtol=0)
        r_cal = reject(sc_cal, t, q, u_cal)
        r_test = reject(sc_test, t, q, u_test)
        # Retrospective diagnostic ONLY: match known-test rejection without
        # using held-out scores to set the threshold. Not an operational rule.
        td, qd = match_threshold(sc_test[known], test_target_n)
        match_known = expected_rate(sc_test[known], td, qd)
        assert np.isclose(match_known, test_target, atol=1e-12, rtol=0)
        collect(method, sc_test, r_test, base_pred, float(r_cal.mean()), cal_expected,
                expected_rate(sc_test[unk], td, qd), match_known, t, q, td, qd,
                expected_rate(sc_test[known], t, q), expected_rate(sc_test[unk], t, q))
    info = dict(holdout=held, classes=classes, features=features, objective=objective,
                max_softmax_abs_error_cal=err_cal, max_softmax_abs_error_test=err_test,
                aggregate_known_coverage=coverage, fit_n=n_fit, cal_n=len(y_cal), test_n=len(test))
    return rows, diagnostics, info


def run(train, test, select_features, make_preprocessor, out=OUT, holdouts=HOLDOUTS,
        model_overrides=None, check_reference=True):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, diag, info, checks = [], [], [], []
    for held in holdouts:
        r, d, i = evaluate(held, train, test, select_features, make_preprocessor, model_overrides)
        rows.extend(r); diag.extend(d); info.append(i)
        if check_reference:
            for row in r[:2]:
                ref = REFERENCES[held][row['Method']]
                for field, old in ref.items():
                    new = row[field]
                    numeric = isinstance(old, (int, float))
                    checks.append(dict(holdout=held, method=row['Method'], metric=field,
                        reference=old, new=new, match=(round(old,4)==round(new,4)) if numeric else old==new))
        pd.DataFrame(rows).to_csv(out/'energy_rejection_results.csv', index=False)
        pd.DataFrame(diag).to_csv(out/'singleton_argmax_diagnostics.csv', index=False)
        pd.DataFrame(checks).to_csv(out/'reference_check.csv', index=False)
        (out/'metadata.json').write_text(json.dumps(dict(seed=SEED, alpha=ALPHA, temperature=TEMPERATURE,
            score='-T * logsumexp(raw_score / T)', lightgbm=lightgbm.__version__, sklearn=sklearn.__version__,
            numpy=np.__version__, scipy=scipy.__version__, holdouts=info), indent=2))
        gc.collect()
    if checks:
        bad = pd.DataFrame(checks).query('not match')
        print('Reference mismatches:', len(bad), flush=True)
        if len(bad): print(bad.to_string(index=False), flush=True)
    archive = shutil.make_archive(str(out), 'zip', root_dir=out)
    print('Saved:', archive, flush=True)
    return pd.DataFrame(rows)

# Previous rejection_baselines.csv reference results, embedded for reproduction checks.
REFERENCES = {'DDoS': {'Class-conditional conformal': {'Calibration Target': 0.0451379909114419,
                                          'Calibration Rejection (realized)': 0.0451379909114419,
                                          'Test Known Rejection': 0.0699319350112711,
                                          'Unknown Recall': 0.0109148129604463,
                                          'OOD AUROC': 0.4553375486723251,
                                          'OOD AP': 0.5973722184778936,
                                          'Matched Test Known Rejection': 0.0699319350112711,
                                          'Matched Test Unknown Recall': 0.0109148129604463,
                                          'Fit N': 1299214,
                                          'Calibration N': 324804,
                                          'Test N': 1595993,
                                          'Selected Features': 'IAT, Tot sum, Tot size, Max, rst_count, Min, '
                                                               'Magnitue, AVG, psh_flag_number, Variance, '
                                                               'Header_Length, Srate, Rate, ack_flag_number, '
                                                               'Radius'},
          'Maximum confidence': {'Calibration Target': 0.0451379909114419,
                                 'Calibration Rejection (realized)': 0.0451379909114419,
                                 'Test Known Rejection': 0.0280663039943882,
                                 'Unknown Recall': 0.0005989080418663,
                                 'OOD AUROC': 0.3335072449648199,
                                 'OOD AP': 0.5348559542552982,
                                 'Matched Test Known Rejection': 0.0699319350112711,
                                 'Matched Test Unknown Recall': 0.0016689316453281,
                                 'Fit N': 1299214,
                                 'Calibration N': 324804,
                                 'Test N': 1595993,
                                 'Selected Features': 'IAT, Tot sum, Tot size, Max, rst_count, Min, '
                                                      'Magnitue, AVG, psh_flag_number, Variance, '
                                                      'Header_Length, Srate, Rate, ack_flag_number, Radius'}},
 'DoS': {'Class-conditional conformal': {'Calibration Target': 0.044953264122363,
                                         'Calibration Rejection (realized)': 0.044953264122363,
                                         'Test Known Rejection': 0.0176746370992701,
                                         'Unknown Recall': 0.9982936382225038,
                                         'OOD AUROC': 0.9975401620721168,
                                         'OOD AP': 0.9916684938152508,
                                         'Matched Test Known Rejection': 0.0176746370992701,
                                         'Matched Test Unknown Recall': 0.9982936382225038,
                                         'Fit N': 1299214,
                                         'Calibration N': 324804,
                                         'Test N': 1595993,
                                         'Selected Features': 'IAT, Tot sum, Tot size, Max, rst_count, '
                                                              'Header_Length, AVG, Magnitue, Min, Variance, '
                                                              'psh_flag_number, Radius, Std, Covariance, '
                                                              'Rate'},
         'Maximum confidence': {'Calibration Target': 0.044953264122363,
                                'Calibration Rejection (realized)': 0.044953264122363,
                                'Test Known Rejection': 0.0138181676343171,
                                'Unknown Recall': 0.9871194885234572,
                                'OOD AUROC': 0.991079878693664,
                                'OOD AP': 0.941820776238327,
                                'Matched Test Known Rejection': 0.0176746370992701,
                                'Matched Test Unknown Recall': 0.9900858220775854,
                                'Fit N': 1299214,
                                'Calibration N': 324804,
                                'Test N': 1595993,
                                'Selected Features': 'IAT, Tot sum, Tot size, Max, rst_count, Header_Length, '
                                                     'AVG, Magnitue, Min, Variance, psh_flag_number, Radius, '
                                                     'Std, Covariance, Rate'}},
 'MQTT': {'Class-conditional conformal': {'Calibration Target': 0.0321560555349209,
                                          'Calibration Rejection (realized)': 0.0321560555349209,
                                          'Test Known Rejection': 0.2545347515268117,
                                          'Unknown Recall': 0.97714823824845,
                                          'OOD AUROC': 0.9486851839614814,
                                          'OOD AP': 0.6984922840009217,
                                          'Matched Test Known Rejection': 0.2545347515268117,
                                          'Matched Test Unknown Recall': 0.97714823824845,
                                          'Fit N': 1927724,
                                          'Calibration N': 481931,
                                          'Test N': 1595993,
                                          'Selected Features': 'IAT, Srate, Rate, Header_Length, Tot sum, '
                                                               'Magnitue, Tot size, AVG, Max, Min, '
                                                               'rst_count, Number, Weight, Std, Radius'},
          'Maximum confidence': {'Calibration Target': 0.0321560555349209,
                                 'Calibration Rejection (realized)': 0.0321560555349209,
                                 'Test Known Rejection': 0.2276897534259449,
                                 'Unknown Recall': 0.4887860001569489,
                                 'OOD AUROC': 0.793952516742208,
                                 'OOD AP': 0.086438914488357,
                                 'Matched Test Known Rejection': 0.2545347515268117,
                                 'Matched Test Unknown Recall': 0.9972063093463078,
                                 'Fit N': 1927724,
                                 'Calibration N': 481931,
                                 'Test N': 1595993,
                                 'Selected Features': 'IAT, Srate, Rate, Header_Length, Tot sum, Magnitue, '
                                                      'Tot size, AVG, Max, Min, rst_count, Number, Weight, '
                                                      'Std, Radius'}},
 'Recon': {'Class-conditional conformal': {'Calibration Target': 0.0268075068026019,
                                           'Calibration Rejection (realized)': 0.0268075068026019,
                                           'Test Known Rejection': 0.2528149602408187,
                                           'Unknown Recall': 0.7993568434744905,
                                           'OOD AUROC': 0.8537254204606861,
                                           'OOD AP': 0.4619622995068889,
                                           'Matched Test Known Rejection': 0.2528149602408187,
                                           'Matched Test Unknown Recall': 0.7993568434744905,
                                           'Fit N': 2055093,
                                           'Calibration N': 513774,
                                           'Test N': 1595993,
                                           'Selected Features': 'IAT, Tot size, AVG, Magnitue, Max, '
                                                                'Header_Length, Tot sum, Min, Rate, Srate, '
                                                                'rst_count, psh_flag_number, Variance, '
                                                                'Radius, Std'},
           'Maximum confidence': {'Calibration Target': 0.0268075068026019,
                                  'Calibration Rejection (realized)': 0.0268075068026019,
                                  'Test Known Rejection': 0.0116570820822576,
                                  'Unknown Recall': 0.9998193380546322,
                                  'OOD AUROC': 0.9973591586175145,
                                  'OOD AP': 0.7960945472221206,
                                  'Matched Test Known Rejection': 0.2528149602408187,
                                  'Matched Test Unknown Recall': 1.0,
                                  'Fit N': 2055093,
                                  'Calibration N': 513774,
                                  'Test N': 1595993,
                                  'Selected Features': 'IAT, Tot size, AVG, Magnitue, Max, Header_Length, '
                                                       'Tot sum, Min, Rate, Srate, rst_count, '
                                                       'psh_flag_number, Variance, Radius, Std'}},
 'Spoofing': {'Class-conditional conformal': {'Calibration Target': 0.0410739492951384,
                                              'Calibration Rejection (realized)': 0.0410739492951384,
                                              'Test Known Rejection': 0.2662564003490044,
                                              'Unknown Recall': 0.4094036697247706,
                                              'OOD AUROC': 0.6608201415027654,
                                              'OOD AP': 0.001495372240664,
                                              'Matched Test Known Rejection': 0.2662564003490044,
                                              'Matched Test Unknown Recall': 0.4094036697247706,
                                              'Fit N': 2125236,
                                              'Calibration N': 531310,
                                              'Test N': 1595993,
                                              'Selected Features': 'IAT, Tot sum, Tot size, Magnitue, Max, '
                                                                   'AVG, Header_Length, Srate, Rate, '
                                                                   'rst_count, Min, psh_flag_number, '
                                                                   'Variance, Radius, Std'},
              'Maximum confidence': {'Calibration Target': 0.0410739492951384,
                                     'Calibration Rejection (realized)': 0.0410777135758784,
                                     'Test Known Rejection': 0.2301027003937277,
                                     'Unknown Recall': 0.7603211009174312,
                                     'OOD AUROC': 0.8896890729433842,
                                     'OOD AP': 0.0421605622033592,
                                     'Matched Test Known Rejection': 0.2662564003490044,
                                     'Matched Test Unknown Recall': 0.9994266055045872,
                                     'Fit N': 2125236,
                                     'Calibration N': 531310,
                                     'Test N': 1595993,
                                     'Selected Features': 'IAT, Tot sum, Tot size, Magnitue, Max, AVG, '
                                                          'Header_Length, Srate, Rate, rst_count, Min, '
                                                          'psh_flag_number, Variance, Radius, Std'}}}

if __name__ == '__main__':
    required = ['train_df', 'test_df', 'select_top_features', 'build_preprocessor']
    for name in required:
        if name not in globals():
            raise RuntimeError(f'Missing {name}. Run the original notebook through Cell 11, then %run -i.')
    energy_rejection_df = run(train_df, test_df, select_top_features, build_preprocessor)
