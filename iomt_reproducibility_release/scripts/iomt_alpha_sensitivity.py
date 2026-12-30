"""IEEE TCE revision: prespecified conformal alpha sensitivity.
Run in the original Colab notebook after Cell 11 (train_df, test_df,
select_top_features, build_preprocessor). Five fits total; no refit per alpha.
Official test labels are used only for retrospective evaluation, not tuning.
"""
import gc
import json
import os
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import sklearn
import lightgbm
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split

SWEEP_SEED = 42
SWEEP_HOLDOUTS = ('DDoS', 'DoS', 'MQTT', 'Recon', 'Spoofing')
# Fixed before this experiment; denser sampling below the original alpha.
SWEEP_ALPHAS = (0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005,
                0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05,
                0.075, 0.10, 0.15, 0.20)
SWEEP_OUT = '/content/iomt_alpha_sensitivity'
# Submitted Table V: (known rejection, Unknown recall, aggregate known coverage).
SWEEP_REFERENCE = {
    'DDoS': (0.0699, 0.0109, 0.9244),
    'DoS': (0.0177, 0.9983, 0.9794),
    'MQTT': (0.2545, 0.9771, 0.7437),
    'Recon': (0.2528, 0.7994, 0.7455),
    'Spoofing': (0.2663, 0.4094, 0.7337),
}


def sweep_one_holdout(held_out):
    print(f'\n===== {held_out} =====', flush=True)
    # Reuse the original 80/20 protocol, MI sampling, fit and calibration.
    known_train = train_df[train_df['label'] != held_out].copy()
    fit_df, cal_df = train_test_split(
        known_train, test_size=0.20, stratify=known_train['label'],
        random_state=SWEEP_SEED)
    del known_train
    features, _ = select_top_features(
        fit_df.drop(columns='label'), fit_df['label'], k=15,
        sample_size=200_000, seed=SWEEP_SEED)
    pre = build_preprocessor(fit_df[features])
    X_fit = np.asarray(pre.fit_transform(fit_df[features]), dtype=np.float32)
    X_cal = np.asarray(pre.transform(cal_df[features]), dtype=np.float32)
    X_test = np.asarray(pre.transform(test_df[features]), dtype=np.float32)
    y_fit = fit_df['label'].to_numpy()
    y_cal = cal_df['label'].to_numpy()
    y_test = test_df['label'].to_numpy()
    del fit_df, cal_df, pre
    gc.collect()
    assert held_out not in y_fit and held_out not in y_cal
    model = LGBMClassifier(n_estimators=300, learning_rate=0.05,
        num_leaves=31, subsample=0.9, colsample_bytree=0.9,
        class_weight='balanced', n_jobs=-1, random_state=SWEEP_SEED,
        verbosity=-1).fit(X_fit, y_fit)
    classes = np.asarray(model.classes_)
    assert set(classes) == set(y_cal) == set(y_test) - {held_out}
    assert 'Benign' in classes
    n_fit, n_cal, n_test = len(y_fit), len(y_cal), len(y_test)
    del X_fit
    prob_cal = model.predict_proba(X_cal)
    prob_test = model.predict_proba(X_test)
    del X_cal, X_test, model
    for prob in (prob_cal, prob_test):
        assert np.isfinite(prob).all() and np.allclose(prob.sum(axis=1), 1.0)
    # Exact original nonconformity, >= ties, +1 correction and float32 p-values.
    p = np.empty(prob_test.shape, dtype=np.float32)
    class_info = []
    for j, c in enumerate(classes):
        scores = np.sort(1.0 - prob_cal[y_cal == c, j])
        assert len(scores) > 0
        pos = np.searchsorted(scores, 1.0 - prob_test[:, j], side='left')
        p[:, j] = (1.0 + len(scores) - pos) / (len(scores) + 1.0)
        mask = y_test == c
        assert mask.any()
        class_info.append((str(c), int(np.sum(y_fit == c)), len(scores), mask,
                           p[mask, j].copy()))
    assert np.isfinite(p).all() and np.all((p > 0) & (p <= 1))
    pmax = p.max(axis=1)
    del p, prob_cal, prob_test, y_fit, y_cal
    unknown = y_test == held_out
    known = ~unknown
    benign = y_test == 'Benign'
    n_unknown, n_known, n_benign = map(int, (unknown.sum(), known.sum(), benign.sum()))
    assert min(n_unknown, n_known, n_benign) > 0
    rows, class_rows = [], []
    for alpha in SWEEP_ALPHAS:
        # Empty set iff all p-values <= alpha; true-label coverage iff p_true > alpha.
        # Keep float32 comparison semantics identical to the submitted notebook.
        rejected = pmax <= alpha
        n_kr = int(rejected[known].sum())
        n_ur = int(rejected[unknown].sum())
        n_br = int(rejected[benign].sum())
        covered_total = 0
        for c, fit_count, cal_count, mask, p_true in class_info:
            count = len(p_true)
            covered = int((p_true > alpha).sum())
            n_rej = int(rejected[mask].sum())
            assert n_rej + covered <= count
            covered_total += covered
            class_rows.append({
                'held_out': held_out, 'alpha': alpha, 'known_class': c,
                'n_fit_class': fit_count, 'n_calibration_class': cal_count,
                'n_test_class': count, 'covered_count': covered,
                'coverage': covered / count, 'nominal_coverage': 1 - alpha,
                'rejected_count': n_rej, 'class_rejection': n_rej / count,
            })
        assert covered_total + n_kr <= n_known
        rows.append({
            'held_out': held_out, 'alpha': alpha, 'n_fit': n_fit,
            'n_calibration': n_cal, 'n_test': n_test, 'n_known': n_known,
            'n_unknown': n_unknown, 'n_benign': n_benign,
            'known_rejected_count': n_kr, 'unknown_rejected_count': n_ur,
            'benign_rejected_count': n_br, 'known_covered_count': covered_total,
            'known_rejection': n_kr / n_known, 'unknown_recall': n_ur / n_unknown,
            'benign_rejection': n_br / n_benign,
            'aggregate_known_coverage': covered_total / n_known,
            'nominal_coverage': 1 - alpha,
        })
    frame = pd.DataFrame(rows)
    # Nested prediction sets imply nondecreasing rejection and nonincreasing coverage.
    for col in ('known_rejection', 'unknown_recall', 'benign_rejection'):
        assert (frame[col].diff().dropna() >= -1e-12).all(), col
    for _, sub in pd.DataFrame(class_rows).groupby('known_class'):
        assert (sub['coverage'].diff().dropna() <= 1e-12).all()
    ref = frame.loc[frame.alpha == 0.05].iloc[0]
    print('alpha=0.05:', ref[['known_rejection', 'unknown_recall',
          'aggregate_known_coverage', 'benign_rejection']].to_dict(), flush=True)
    return rows, class_rows, [{'held_out': held_out, 'rank': k+1, 'feature': f}
                              for k, f in enumerate(features)]


def sweep_plot(df, out):
    # Direct empirical trade-off; no interpolation or threshold optimization.
    # Lines join the prespecified alpha points for visualization only.
    fig, ax = plt.subplots(figsize=(6.8, 4.1), constrained_layout=True)
    markers = ('o', 's', '^', 'D', 'v')
    for held_out, marker in zip(SWEEP_HOLDOUTS, markers):
        s = df[df.held_out == held_out].sort_values('alpha')
        line, = ax.plot(s.known_rejection, s.unknown_recall, marker=marker,
                        markersize=3, linewidth=1.2, label=held_out)
        ref = s[s.alpha == 0.05]
        ax.scatter(ref.known_rejection, ref.unknown_recall, marker=marker,
                   s=68, facecolors='none', edgecolors=line.get_color(),
                   linewidths=1.5, zorder=5)
    ax.set(xlabel='Known-traffic rejection', ylabel='Unknown recall',
           xlim=(0, max(0.02, min(1.0, df.known_rejection.max()*1.05))),
           ylim=(-0.015, 1.025))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=0.22)
    ax.legend(title=r'Held-out attack ($\alpha=0.05$: outlined)',
              loc='best', fontsize=8, title_fontsize=8)
    fig.savefig(os.path.join(out, 'alpha_tradeoff.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(out, 'alpha_tradeoff.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def run_alpha_sensitivity():
    assert all(c in train_df['label'].unique() and c in test_df['label'].unique()
               for c in ('Benign', *SWEEP_HOLDOUTS))
    os.makedirs(SWEEP_OUT, exist_ok=True)
    print('Prespecified alpha grid:', SWEEP_ALPHAS, flush=True)
    metadata = {'seed': SWEEP_SEED, 'alphas': SWEEP_ALPHAS,
                'holdouts': SWEEP_HOLDOUTS, 'fit_fraction': 0.8,
                'calibration_fraction': 0.2, 'mi_k': 15,
                'mi_sample_size': 200000, 'numpy': np.__version__,
                'pandas': pd.__version__, 'sklearn': sklearn.__version__,
                'lightgbm': lightgbm.__version__,
                'purpose': 'retrospective test sensitivity; no alpha selection'}
    with open(os.path.join(SWEEP_OUT, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    rows, class_rows, features = [], [], []
    for held_out in SWEEP_HOLDOUTS:
        r, c, f = sweep_one_holdout(held_out)
        rows.extend(r); class_rows.extend(c); features.extend(f)
        # Checkpoint completed hold-outs.
        pd.DataFrame(rows).to_csv(os.path.join(SWEEP_OUT, 'alpha_metrics.csv'), index=False)
        pd.DataFrame(class_rows).to_csv(os.path.join(SWEEP_OUT, 'alpha_class_coverage.csv'), index=False)
        pd.DataFrame(features).to_csv(os.path.join(SWEEP_OUT, 'alpha_features.csv'), index=False)
        gc.collect()
    df = pd.DataFrame(rows)
    assert len(df) == len(SWEEP_HOLDOUTS) * len(SWEEP_ALPHAS)
    assert len(class_rows) == len(df) * 5
    checks = []
    for _, r in df[df.alpha == 0.05].iterrows():
        for metric, expected in zip(('known_rejection', 'unknown_recall',
                                     'aggregate_known_coverage'), SWEEP_REFERENCE[r.held_out]):
            actual = float(r[metric])
            checks.append({'held_out': r.held_out, 'metric': metric,
                           'published': expected, 'recomputed': actual,
                           'match_4dp': f'{actual:.4f}' == f'{expected:.4f}'})
    ref = pd.DataFrame(checks)
    ref.to_csv(os.path.join(SWEEP_OUT, 'alpha_reference_check.csv'), index=False)
    print('\nReference matches:', int(ref.match_4dp.sum()), '/', len(ref))
    if not ref.match_4dp.all():
        print('WARNING: reference discrepancy; investigate before interpreting sweep.')
        print(ref[~ref.match_4dp].to_string(index=False))
    sweep_plot(df, SWEEP_OUT)
    # Print every prespecified point for MQTT and Recon; no test-based selection.
    cols = ['held_out', 'alpha', 'known_rejection', 'unknown_recall',
            'benign_rejection', 'aggregate_known_coverage']
    print('\nMQTT and Recon sensitivity:\n', df[df.held_out.isin(['MQTT', 'Recon'])][cols]
          .to_string(index=False, float_format=lambda x: f'{x:.6f}'))
    path = shutil.make_archive(SWEEP_OUT, 'zip', SWEEP_OUT)
    print('\nSaved:', path)
    return df


alpha_sensitivity_df = run_alpha_sensitivity()
