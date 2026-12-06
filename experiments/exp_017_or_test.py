# experiments/exp_017_or_test.py
"""
exp017 -- does outlier removal actually help?

Both models are scored on the SAME unfiltered validation rows, because that
is what the test set looks like. The OR model is additionally scored on the
clean subset, to show how much optimism the filtered metric was hiding.

A  with OR     trained on (fold train rows INTERSECT clean_index)
B  no OR       trained on all fold train rows

Writes:
    data/processed/v2/or_test_report.json
"""

import os
import sys
import json
import time
import gc

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import IsolationForest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.features import FraudFeatureEngineerV2
from src.preprocessing import MEstimateTargetEncoder

# ============================================================
# CONFIG
# ============================================================
TRAIN_PATH = "E:/random/Credit-Card-Fraud_prediction/data/raw/train.csv"
TEST_PATH = "E:/random/Credit-Card-Fraud_prediction/data/raw/test.csv"

BASE_DIR = os.path.join(os.path.dirname(__file__), '..')
ART = os.path.join(BASE_DIR, 'data', 'processed', 'v2')
os.makedirs(ART, exist_ok=True)

EXP = 'exp017'

N_FOLDS = 5
SEED = 42

DESIGN_GROUPS = ['base', 'temporal', 'interactions', 'log', 'digits', 'counts']
TE_MS = (5, 20, 100)

LR_PARAMS = dict(C=0.1, class_weight='balanced', solver='lbfgs',
                 max_iter=500, tol=1e-4, random_state=SEED)

# optional: also test other IsolationForest contamination levels,
# refitting on the v2 features. Costs ~4 extra minutes per level.
RUN_CONTAMINATION_SWEEP = False
CONTAMINATIONS = [0.01, 0.02, 0.05]

# ============================================================
# 1. LOAD + FE ON ALL ROWS
# ============================================================
print("=" * 70)
print(f"  {EXP} -- DOES OUTLIER REMOVAL HELP?")
print("=" * 70)

t0 = time.time()
train_raw = pd.read_csv(TRAIN_PATH)
test_raw = pd.read_csv(TEST_PATH)
print(f"  train: {train_raw.shape}   test: {test_raw.shape}")

fe = FraudFeatureEngineerV2(one_hot=False)
df_all = fe.fit_transform(train_raw, test_raw)
df_test = fe.transform(test_raw)

y = train_raw['is_fraud'].astype(np.int8).to_numpy()
n_all, n_test = len(df_all), len(df_test)
print(f"  FE built on all rows in {time.time() - t0:.0f}s")
print(f"  full: {n_all} rows, fraud {int(y.sum())} ({y.mean():.4%})")

assert not df_all.isna().any().any(), "NaNs in the train frame"

# ============================================================
# 2. THE OR MASK FROM YOUR EXISTING PIPELINE
# ============================================================
clean_index = np.load(os.path.join(ART, 'clean_index.npy'))

mask_clean = np.zeros(n_all, dtype=bool)
mask_clean[clean_index] = True

n_removed = int((~mask_clean).sum())
print(f"\n  clean_index: {len(clean_index)} rows kept")
print(f"  removed:     {n_removed} rows "
      f"({n_removed / n_all:.2%}), fraud among them = {int(y[~mask_clean].sum())}")
print(f"  fraud rate:  full {y.mean():.4%}  "
      f"clean {y[mask_clean].mean():.4%}")

assert y[~mask_clean].sum() == 0, "removed rows should be legit only"

# ============================================================
# 3. FOLDS ON ALL ROWS
# ============================================================
print(f"\n{'=' * 70}")
print("  FOLDS (on all rows, stratified)")
print(f"{'=' * 70}")

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
folds = [(tr, va) for tr, va in skf.split(np.zeros(n_all), y)]

for k, (tr, va) in enumerate(folds):
    n_clean_tr = int(mask_clean[tr].sum())
    print(f"  fold {k}: train={len(tr):>6} (clean {n_clean_tr:>6})  "
          f"valid={len(va):>6}  fraud(valid)={int(y[va].sum()):>5}")

# ============================================================
# 4. FOLD-INDEPENDENT DESIGN
# ============================================================
CAT = fe.cat_cols
KEY_COLS = fe.key_cols
NUM_COLS = [c for c in fe.select(*DESIGN_GROUPS) if c not in CAT]

cat_all = pd.concat([df_all[CAT], df_test[CAT]], axis=0, ignore_index=True)
oh_all = pd.get_dummies(cat_all.astype('category'), dtype=np.int8)
oh_tr = oh_all.iloc[:n_all].reset_index(drop=True)
oh_te = oh_all.iloc[n_all:].reset_index(drop=True)

Xb_all = pd.concat([df_all[NUM_COLS], oh_tr], axis=1) \
           .to_numpy(dtype=np.float32)
Xb_test = pd.concat([df_test[NUM_COLS], oh_te], axis=1) \
            .to_numpy(dtype=np.float32)

print(f"\n  Xb_all:  {Xb_all.shape}")
print(f"  Xb_test: {Xb_test.shape}")

del oh_all, oh_tr, oh_te
gc.collect()

# ============================================================
# 5. RUN ONE LR CONFIG
# ============================================================
def run_lr(name, train_mask_fn, fold_list=None):
    """
    train_mask_fn(tr) -> boolean over tr, selecting rows to train on.
    Both models are scored on ALL validation rows.
    """
    fold_list = fold_list if fold_list is not None else range(len(folds))
    oof = np.full(n_all, np.nan, dtype=np.float32)
    test_pred = np.zeros(n_test, dtype=np.float64)
    fold_aucs = []

    for k in fold_list:
        tr, va = folds[k]
        t0 = time.time()

        keep = train_mask_fn(tr)
        tr_use = tr[keep]
        y_use = y[tr_use]

        keys_tr = df_all.iloc[tr_use][KEY_COLS].reset_index(drop=True)
        enc = MEstimateTargetEncoder(ms=TE_MS, n_inner=5, seed=SEED)

        X_tr = np.hstack([
            Xb_all[tr_use],
            enc.fit_transform(keys_tr, y_use).to_numpy(dtype=np.float32),
        ])
        X_va = np.hstack([
            Xb_all[va],
            enc.transform(df_all.iloc[va][KEY_COLS]
                          .reset_index(drop=True)).to_numpy(dtype=np.float32),
        ])
        X_te = np.hstack([
            Xb_test,
            enc.transform(df_test[KEY_COLS]
                          .reset_index(drop=True)).to_numpy(dtype=np.float32),
        ])

        sc = StandardScaler()
        Xt = sc.fit_transform(X_tr)
        Xv = sc.transform(X_va)
        Xs = sc.transform(X_te)

        model = LogisticRegression(**LR_PARAMS)
        model.fit(Xt, y_use)

        oof[va] = model.predict_proba(Xv)[:, 1]
        test_pred += model.predict_proba(Xs)[:, 1] / len(fold_list)

        auc = float(roc_auc_score(y[va], oof[va]))
        fold_aucs.append(auc)
        print(f"  {name} fold {k}: AUC={auc:.5f}  "
              f"n_train={len(tr_use):>6}  [{time.time() - t0:.0f}s]")

        del X_tr, X_va, X_te, Xt, Xv, Xs, model, enc, keys_tr
        gc.collect()

    return oof, test_pred, fold_aucs


# ============================================================
# 6. THE COMPARISON
# ============================================================
print(f"\n{'=' * 70}")
print("  MODEL A -- with outlier removal")
print(f"{'=' * 70}")
oof_or, test_or, fa_or = run_lr('with_or', lambda tr: mask_clean[tr])

print(f"\n{'=' * 70}")
print("  MODEL B -- no outlier removal")
print(f"{'=' * 70}")
oof_no, test_no, fa_no = run_lr('no_or', lambda tr: np.ones(len(tr), bool))

print(f"\n{'=' * 70}")
print("  RESULTS")
print(f"{'=' * 70}")

auc_or_full = float(roc_auc_score(y, oof_or))
auc_no_full = float(roc_auc_score(y, oof_no))
auc_or_clean = float(roc_auc_score(y[mask_clean], oof_or[mask_clean]))
auc_no_clean = float(roc_auc_score(y[mask_clean], oof_no[mask_clean]))

print(f"\n  scored on ALL {n_all} rows  (the honest comparison)")
print(f"    with OR: {auc_or_full:.5f}")
print(f"    no OR:   {auc_no_full:.5f}")
print(f"    delta:   {auc_no_full - auc_or_full:+.5f}   "
      f"(positive = OR hurts)")

print(f"\n  scored on the {len(clean_index)} clean rows  (what you've been measuring)")
print(f"    with OR: {auc_or_clean:.5f}")
print(f"    no OR:   {auc_no_clean:.5f}")
print(f"    delta:   {auc_no_clean - auc_or_clean:+.5f}")

print(f"\n  optimism hidden by the filtered metric")
print(f"    with OR: {auc_or_clean - auc_or_full:+.5f}")
print(f"    no OR:   {auc_no_clean - auc_no_full:+.5f}")

print(f"\n  per-fold AUC on all validation rows")
print(f"    {'fold':<6}{'with OR':>10}{'no OR':>10}{'delta':>10}")
n_better = 0
for k in range(len(folds)):
    d = fa_no[k] - fa_or[k]
    n_better += int(d > 0)
    print(f"    {k:<6}{fa_or[k]:>10.5f}{fa_no[k]:>10.5f}{d:>+10.5f}")
print(f"  folds where no-OR is better: {n_better}/{len(folds)}")

verdict = ("OR HELPS" if auc_or_full > auc_no_full + 0.0005
           else "OR HURTS" if auc_no_full > auc_or_full + 0.0005
           else "OR MAKES NO DIFFERENCE")
print(f"\n  VERDICT: {verdict}")

# ============================================================
# 7. OPTIONAL CONTAMINATION SWEEP
# ============================================================
sweep_results = {}
if RUN_CONTAMINATION_SWEEP:
    print(f"\n{'=' * 70}")
    print("  CONTAMINATION SWEEP  (IsolationForest refit on v2 features)")
    print(f"{'=' * 70}")

    iso_cols = [c for c in fe.numeric_cols if c in df_all.columns]
    X_iso = df_all[iso_cols].to_numpy(dtype=np.float32)
    legit = y == 0

    for cont in CONTAMINATIONS:
        t0 = time.time()
        iso = IsolationForest(n_estimators=200, contamination=cont,
                              random_state=SEED, n_jobs=-1)
        iso.fit(X_iso[legit])
        keep = iso.predict(X_iso[legit]) == 1

        m = np.zeros(n_all, dtype=bool)
        m[np.where(legit)[0][keep]] = True
        m[y == 1] = True

        print(f"\n  contamination={cont}: kept {int(m.sum())} rows "
              f"({int((~m).sum())} removed)  [{time.time() - t0:.0f}s]")

        oof_c, _, fa_c = run_lr(f'cont_{cont}', lambda tr, m=m: m[tr])
        auc_full = float(roc_auc_score(y, oof_c))
        sweep_results[str(cont)] = {
            'auc_full': auc_full,
            'n_kept': int(m.sum()),
            'fold_auc': fa_c,
        }
        print(f"  contamination={cont}: AUC on all rows = {auc_full:.5f} "
              f"({auc_full - auc_no_full:+.5f} vs no OR)")

    del X_iso
    gc.collect()

# ============================================================
# 8. SAVE
# ============================================================
report = {
    'n_all': int(n_all),
    'n_clean': int(len(clean_index)),
    'n_removed': n_removed,
    'auc_all_rows': {'with_or': auc_or_full, 'no_or': auc_no_full,
                     'delta_no_minus_or': auc_no_full - auc_or_full},
    'auc_clean_rows': {'with_or': auc_or_clean, 'no_or': auc_no_clean,
                       'delta_no_minus_or': auc_no_clean - auc_or_clean},
    'optimism': {'with_or': auc_or_clean - auc_or_full,
                 'no_or': auc_no_clean - auc_no_full},
    'fold_auc_all_rows': {'with_or': fa_or, 'no_or': fa_no},
    'folds_no_or_better': n_better,
    'verdict': verdict,
    'contamination_sweep': sweep_results,
}
with open(os.path.join(ART, 'or_test_report.json'), 'w') as f:
    json.dump(report, f, indent=2)

np.save(os.path.join(ART, 'oof_or_test_with_or.npy'), oof_or)
np.save(os.path.join(ART, 'oof_or_test_no_or.npy'), oof_no)

print(f"\n  or_test_report.json")
print(f"  oof_or_test_with_or.npy  oof_or_test_no_or.npy")
print("=" * 70)
