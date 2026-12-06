# experiments/exp_023_pseudo_label.py
"""
exp023 -- pseudo-labeling with both classes, labelled per fold.

The labeller is the SPLINE GLM (base + one-hot + spline block + TE -> LR),
not the plain LR. It scores 0.94640 standalone against the LR's 0.94511, so
the pseudo rows are chosen by a stronger model and the top/bottom 1% should
be cleaner.

Three variants per fold:

    clean      no pseudo rows (baseline)
    pos_only   top TOP_FRAC of test rows as fraud
    both       top TOP_FRAC as fraud AND bottom BOT_FRAC as legit

Labels come from the fold's OWN model applied to TEST rows. The validation
fold is never used for labelling, so the comparison is leak-free.

Note: the refit model has the pseudo rows in its training set, so its test
predictions on those rows are overconfident. That affects the submission, not
the OOF measurement.

Writes:
    data/processed/v2/oof_pseudo_<model>_<mode>.npy
    data/processed/v2/test_pseudo_<model>_<mode>.npy
    data/processed/v2/foldauc_pseudo_<model>_<mode>.npy
    data/processed/v2/exp023_report.json
"""

import os
import sys
import json
import time
import gc

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.preprocessing import MEstimateTargetEncoder

# ============================================================
# CONFIG
# ============================================================
BASE_DIR = os.path.join(os.path.dirname(__file__), '..')
ART = os.path.join(BASE_DIR, 'data', 'processed', 'v2')
SUB_DIR = os.path.join(BASE_DIR, 'submissions')
TEST_CSV = os.path.join(BASE_DIR, 'data', 'raw', 'test.csv')
os.makedirs(SUB_DIR, exist_ok=True)

EXP = 'exp023'

DESIGN_GROUPS = ['base', 'temporal', 'interactions', 'log', 'digits', 'counts']
TE_MS = (5, 20, 100)
SEED = 42

RUN_MODELS = ['spline']

PSEUDO_MODES = ['clean', 'pos_only', 'both']
TOP_FRAC = 0.01      # top 1% of test rows labelled fraud  -> ~3000 rows
BOT_FRAC = 0.01      # bottom 1% labelled legit             -> ~3000 rows

# ---- spline block ----
SPLINE_CANDIDATES = [
    'amount_usd', 'account_balance_usd', 'hours_since_last_txn',
    'velocity_score', 'distance_from_home_km',
    'merchant_risk_score', 'customer_age', 'card_age_months',
]
SPLINE_MIN_UNIQUE = 50
SPLINE_KWARGS = dict(n_knots=8, degree=3, knots='quantile',
                     extrapolation='linear', include_bias=False)

# ---- model ----
LR_PARAMS = dict(C=0.1, class_weight='balanced', solver='lbfgs',
                 max_iter=500, tol=1e-4, random_state=SEED)

REFERENCE_AUC = 0.94836     # glmboost_raw_spline

# ============================================================
# 1. LOAD
# ============================================================
print("=" * 74)
print(f"  {EXP} -- PSEUDO-LABELING  (models={RUN_MODELS}, modes={PSEUDO_MODES})")
print("=" * 74)

with open(os.path.join(ART, 'meta.json')) as f:
    meta = json.load(f)

GROUPS = meta['groups']
CAT = meta['cat_cols']
KEY_COLS = meta['key_cols']


def select(*names):
    cols = []
    for n in names:
        cols.extend(GROUPS[n])
    return cols


NUM_COLS = [c for c in select(*DESIGN_GROUPS) if c not in CAT]

df_clean = pd.read_parquet(os.path.join(ART, 'fe_train.parquet'))
df_test = pd.read_parquet(os.path.join(ART, 'fe_test.parquet'))
y = np.load(os.path.join(ART, 'y_clean.npy')).astype(np.int8)
folds = np.load(os.path.join(ART, 'folds.npy'), allow_pickle=True)
test_ids = pd.read_csv(TEST_CSV, usecols=['id'])['id'].to_numpy()

n_clean, n_test = len(df_clean), len(df_test)
n_pos = int(TOP_FRAC * n_test)
n_neg = int(BOT_FRAC * n_test)

SPLINE_COLS = [c for c in SPLINE_CANDIDATES
               if c in df_clean.columns
               and df_clean[c].nunique() >= SPLINE_MIN_UNIQUE]

print(f"  clean: {df_clean.shape}   test: {df_test.shape}")
print(f"  spline cols ({len(SPLINE_COLS)}): {SPLINE_COLS}")
print(f"  pseudo budget: {n_pos} positives, {n_neg} negatives "
      f"({n_pos / n_test:.2%} / {n_neg / n_test:.2%} of test)")
print(f"  reference: {REFERENCE_AUC:.5f}")

assert len(df_clean) == len(y), "fe_train and y_clean disagree"
assert len(df_test) == len(test_ids), "fe_test and test.csv disagree"

# ============================================================
# 2. FOLD-INDEPENDENT DESIGN
# ============================================================
cat_all = pd.concat([df_clean[CAT], df_test[CAT]], axis=0, ignore_index=True)
oh_all = pd.get_dummies(cat_all.astype('category'), dtype=np.int8)
oh_clean = oh_all.iloc[:n_clean].reset_index(drop=True)
oh_test = oh_all.iloc[n_clean:].reset_index(drop=True)

Xb_clean = pd.concat([df_clean[NUM_COLS], oh_clean], axis=1) \
             .to_numpy(dtype=np.float32)
Xb_test = pd.concat([df_test[NUM_COLS], oh_test], axis=1) \
            .to_numpy(dtype=np.float32)

SP_CLEAN = df_clean[SPLINE_COLS].to_numpy(dtype=np.float64)
SP_TEST = df_test[SPLINE_COLS].to_numpy(dtype=np.float64)

print(f"  Xb_clean: {Xb_clean.shape}   Xb_test: {Xb_test.shape}")
print(f"  spline inputs: {SP_CLEAN.shape}")

del oh_all, oh_clean, oh_test, cat_all
gc.collect()

# ============================================================
# 3. MODEL HELPERS
# ============================================================
def fit_predict(model_name, X_tr, y_tr, X_preds):
    """Fit one model, return (fitted, [proba for each X in X_preds])."""
    if model_name != 'spline':
        raise ValueError(f"unknown model {model_name!r}")

    sc = StandardScaler()
    A = sc.fit_transform(X_tr)
    m = LogisticRegression(**LR_PARAMS)
    m.fit(A, y_tr)
    out = [m.predict_proba(sc.transform(P))[:, 1] for P in X_preds]
    return (m, sc), out


# ============================================================
# 4. CROSS VALIDATION
# ============================================================
results = {}
for mname in RUN_MODELS:
    for mode in PSEUDO_MODES:
        results[(mname, mode)] = {
            'oof': np.zeros(n_clean, dtype=np.float32),
            'test': np.zeros(n_test, dtype=np.float64),
            'fa': [],
            'n_pseudo': [],
        }

t_cv = time.time()

for k, (tr, va) in enumerate(folds):
    t_fold = time.time()
    y_tr = y[tr]
    print(f"\n{'=' * 74}")
    print(f"  fold {k}: train={len(tr)}  valid={len(va)}")
    print(f"{'=' * 74}")

    # ---- target encoding, fit once on the clean training rows ----
    enc = MEstimateTargetEncoder(ms=TE_MS, n_inner=5, seed=SEED)
    te_tr = enc.fit_transform(
        df_clean.iloc[tr][KEY_COLS].reset_index(drop=True), y_tr
    ).to_numpy(dtype=np.float32)
    te_va = enc.transform(
        df_clean.iloc[va][KEY_COLS].reset_index(drop=True)
    ).to_numpy(dtype=np.float32)
    te_te = enc.transform(
        df_test[KEY_COLS].reset_index(drop=True)
    ).to_numpy(dtype=np.float32)
    del enc
    gc.collect()

    # ---- spline block, fit on the training rows only ----
    spl = SplineTransformer(**SPLINE_KWARGS)
    spl.fit(SP_CLEAN[tr])
    S_tr = spl.transform(SP_CLEAN[tr]).astype(np.float32)
    S_va = spl.transform(SP_CLEAN[va]).astype(np.float32)
    S_te = spl.transform(SP_TEST).astype(np.float32)
    del spl
    gc.collect()

    X_tr = np.hstack([Xb_clean[tr], S_tr, te_tr])
    X_va = np.hstack([Xb_clean[va], S_va, te_va])
    X_te = np.hstack([Xb_test, S_te, te_te])

    del S_tr, S_va, S_te
    gc.collect()

    for mname in RUN_MODELS:
        t0 = time.time()

        # ---- base model: labels the test rows ----
        state, (p_va_clean, p_te_clean) = fit_predict(
            mname, X_tr, y_tr, [X_va, X_te])

        auc_clean = float(roc_auc_score(y[va], p_va_clean))
        results[(mname, 'clean')]['oof'][va] = p_va_clean
        results[(mname, 'clean')]['test'] += p_te_clean / len(folds)
        results[(mname, 'clean')]['fa'].append(auc_clean)
        results[(mname, 'clean')]['n_pseudo'].append(0)

        # ---- pseudo selection from the base model's test predictions ----
        order = np.argsort(-p_te_clean)
        idx_pos = order[:n_pos]
        idx_neg = order[-n_neg:]

        print(f"  {mname:<7} clean     AUC={auc_clean:.5f}  "
              f"cols={X_tr.shape[1]}")

        for mode in ['pos_only', 'both']:
            if mode == 'pos_only':
                aug_idx = idx_pos
                aug_y = np.ones(len(idx_pos), dtype=np.int8)
            else:
                aug_idx = np.concatenate([idx_pos, idx_neg])
                aug_y = np.concatenate([np.ones(len(idx_pos), dtype=np.int8),
                                        np.zeros(len(idx_neg), dtype=np.int8)])

            X_aug = np.vstack([X_tr, X_te[aug_idx]])
            y_aug = np.concatenate([y_tr, aug_y])

            _, (p_va, p_te) = fit_predict(mname, X_aug, y_aug, [X_va, X_te])

            auc = float(roc_auc_score(y[va], p_va))
            results[(mname, mode)]['oof'][va] = p_va
            results[(mname, mode)]['test'] += p_te / len(folds)
            results[(mname, mode)]['fa'].append(auc)
            results[(mname, mode)]['n_pseudo'].append(len(aug_idx))

            print(f"  {mname:<7} {mode:<9} AUC={auc:.5f}  "
                  f"({auc - auc_clean:+.5f})  pseudo={len(aug_idx)}  "
                  f"[{time.time() - t0:.0f}s]")

        del state, X_tr, X_va, X_te, te_tr, te_va, te_te
        gc.collect()

    print(f"  fold total: {time.time() - t_fold:.0f}s")

print(f"\n  CV time: {time.time() - t_cv:.0f}s")

# ============================================================
# 5. RESULTS
# ============================================================
print(f"\n{'=' * 74}")
print("  RESULTS")
print(f"{'=' * 74}")

summary = {}
for mname in RUN_MODELS:
    clean_auc = float(roc_auc_score(y, results[(mname, 'clean')]['oof']))
    clean_fa = np.array(results[(mname, 'clean')]['fa'])
    print(f"\n  {mname}: clean OOF={clean_auc:.5f}  "
          f"folds={np.round(clean_fa, 5)}")

    summary[mname] = {'clean': {'oof': clean_auc,
                                'fold_auc': clean_fa.tolist()}}

    for mode in ['pos_only', 'both']:
        r = results[(mname, mode)]
        auc = float(roc_auc_score(y, r['oof']))
        fa = np.array(r['fa'])
        n_better = int((fa > clean_fa).sum())

        print(f"\n    {mode:<9} OOF={auc:.5f}  ({auc - clean_auc:+.5f})  "
              f"folds better={n_better}/5")
        print(f"    {'fold':<6}{'clean':>10}{mode:>11}{'delta':>10}")
        for k in range(len(folds)):
            print(f"    {k:<6}{clean_fa[k]:>10.5f}{fa[k]:>11.5f}"
                  f"{fa[k] - clean_fa[k]:>+10.5f}")

        summary[mname][mode] = {'oof': auc, 'fold_auc': fa.tolist(),
                                'delta': auc - clean_auc,
                                'folds_better': n_better}

# ============================================================
# 6. VERDICT
# ============================================================
print(f"\n{'=' * 74}")
print("  VERDICT")
print(f"{'=' * 74}")

for mname in RUN_MODELS:
    for mode in ['pos_only', 'both']:
        s = summary[mname][mode]
        ok = s['delta'] >= 0.0003 and s['folds_better'] >= 4
        print(f"  {mname:<7} {mode:<9} delta={s['delta']:+.5f}  "
              f"folds={s['folds_better']}/5  "
              f"{'ADOPT' if ok else 'reject'}")

    if 'pos_only' in summary[mname] and 'both' in summary[mname]:
        extra = summary[mname]['both']['oof'] - summary[mname]['pos_only']['oof']
        print(f"  {mname:<7} negatives add: {extra:+.5f} over positives-only")

print(f"\n  reference: {REFERENCE_AUC:.5f} (glmboost_raw_spline)")
print(f"  baseline to beat: spline_raw clean = 0.94640")

# ============================================================
# 7. SAVE
# ============================================================
print(f"\n{'=' * 74}")
print("  SAVE")
print(f"{'=' * 74}")

for (mname, mode), r in results.items():
    tag = f'{mname}_{mode}'
    np.save(os.path.join(ART, f'oof_pseudo_{tag}.npy'), r['oof'])
    np.save(os.path.join(ART, f'test_pseudo_{tag}.npy'),
            r['test'].astype(np.float32))
    np.save(os.path.join(ART, f'foldauc_pseudo_{tag}.npy'), np.array(r['fa']))
    print(f"  oof_pseudo_{tag}.npy  test_pseudo_{tag}.npy")

with open(os.path.join(ART, 'exp023_report.json'), 'w') as f:
    json.dump({'models': RUN_MODELS, 'modes': PSEUDO_MODES,
               'spline_cols': SPLINE_COLS,
               'top_frac': TOP_FRAC, 'bot_frac': BOT_FRAC,
               'n_pos': n_pos, 'n_neg': n_neg,
               'reference_auc': REFERENCE_AUC,
               'summary': summary}, f, indent=2)

print(f"  exp023_report.json")
print("=" * 74)
