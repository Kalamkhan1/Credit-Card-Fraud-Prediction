# experiments/exp_012_spline_glm.py
"""
exp012 -- M2: spline GLM.

Same design as exp_011, plus a cubic spline basis on the numeric columns.
Splines are fit inside each fold's training rows only.

    spline block: SplineTransformer(n_knots=8, degree=3, knots='quantile',
                                    extrapolation='linear')

Writes:
    data/processed/v2/oof_spline_<DATASET>.npy
    data/processed/v2/test_spline_<DATASET>.npy
    data/processed/v2/foldauc_spline_<DATASET>.npy
    submissions/exp012_spline_<DATASET>.csv

If oof_lr_<DATASET>.npy exists from exp_011, the per-fold comparison is
printed automatically and folds-improved is counted.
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

EXP = 'exp012'

# ---- the one switch ----
DATASET = 'raw'          # 'raw' | 'pseudo' | 'relabel' | 'pseudo_relabel'

# ---- design ----
DESIGN_GROUPS = ['base', 'temporal', 'interactions', 'log', 'digits', 'counts']
TE_MS = (5, 20, 100)

# ---- splines ----
SPLINE_CANDIDATES = [
    'amount_usd', 'account_balance_usd', 'hours_since_last_txn',
    'velocity_score', 'distance_from_home_km',
    'merchant_risk_score', 'customer_age', 'card_age_months',
]
SPLINE_MIN_UNIQUE = 50        # skip columns with too few distinct values
SPLINE_KWARGS = dict(n_knots=8, degree=3, knots='quantile',
                     extrapolation='linear', include_bias=False)

# ---- model ----
LR_PARAMS = dict(C=0.1, class_weight='balanced', solver='lbfgs',
                 max_iter=500, tol=1e-4, random_state=42)

REFERENCE_AUC = 0.9453       # your old LR OOF

DATASET_SPEC = {
    'raw':            {'labels': 'y_clean',  'aug': None},
    'pseudo':         {'labels': 'y_clean',  'aug': 'pseudo'},
    'relabel':        {'labels': 'y_relabel', 'aug': None},
    'pseudo_relabel': {'labels': 'y_relabel', 'aug': 'pseudo_relabel'},
}

assert DATASET in DATASET_SPEC, f"unknown DATASET {DATASET!r}"
SPEC = DATASET_SPEC[DATASET]
RUN_NAME = f'spline_{DATASET}'
BASE_NAME = f'lr_{DATASET}'

# ============================================================
# 1. LOAD
# ============================================================
print("=" * 70)
print(f"  {EXP} -- SPLINE GLM  (DATASET={DATASET})")
print("=" * 70)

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
y = np.load(os.path.join(ART, 'y_clean.npy'))
folds = np.load(os.path.join(ART, 'folds.npy'), allow_pickle=True)

test_ids = pd.read_csv(TEST_CSV, usecols=['id'])['id'].to_numpy()

SPLINE_COLS = [c for c in SPLINE_CANDIDATES
               if c in df_clean.columns
               and df_clean[c].nunique() >= SPLINE_MIN_UNIQUE]

print(f"  clean: {df_clean.shape}   test: {df_test.shape}")
print(f"  numeric design cols: {len(NUM_COLS)}")
print(f"  key cols:            {len(KEY_COLS)}")
print(f"  spline cols ({len(SPLINE_COLS)}): {SPLINE_COLS}")

assert len(df_clean) == len(y), "fe_train and y_clean disagree"
assert len(df_test) == len(test_ids), "fe_test and test.csv disagree"

# ---- labels ----
lab_path = os.path.join(ART, f"{SPEC['labels']}.npy")
if not os.path.exists(lab_path):
    raise FileNotFoundError(f"{lab_path} not found; check exp_010 output")
y_train_all = np.load(lab_path).astype(np.int8)
print(f"  labels: {SPEC['labels']}  "
      f"({int((y_train_all != y).sum())} rows differ from original)")

# ---- augmentation ----
aug_df, aug_y = None, None
if SPEC['aug'] is not None:
    aug_path = os.path.join(ART, f"aug_{SPEC['aug']}.parquet")
    aug_y_path = os.path.join(ART, f"aug_{SPEC['aug']}_y.npy")
    if not os.path.exists(aug_path):
        raise FileNotFoundError(f"{aug_path} not found; check exp_010 output")
    aug_df = pd.read_parquet(aug_path)
    aug_y = np.load(aug_y_path).astype(np.int8)
    print(f"  aug: {SPEC['aug']}  {len(aug_df)} rows  "
          f"fraud={int(aug_y.sum())} ({aug_y.mean():.4%})")

# ============================================================
# 2. FOLD-INDEPENDENT PART OF THE DESIGN
# ============================================================
print(f"\n{'=' * 70}")
print("  DESIGN")
print(f"{'=' * 70}")

frames = [df_clean] + ([aug_df] if aug_df is not None else []) + [df_test]
cat_all = pd.concat([f[CAT] for f in frames], axis=0, ignore_index=True)
oh_all = pd.get_dummies(cat_all.astype('category'), dtype=np.int8)

oh_parts, start = [], 0
for f in frames:
    oh_parts.append(oh_all.iloc[start:start + len(f)].reset_index(drop=True))
    start += len(f)

oh_clean = oh_parts[0]
oh_aug = oh_parts[1] if aug_df is not None else None
oh_test = oh_parts[-1]

print(f"  one-hot block: {oh_clean.shape[1]} columns")


def base_matrix(df, oh):
    return pd.concat([df[NUM_COLS], oh], axis=1).to_numpy(dtype=np.float32)


Xb_clean = base_matrix(df_clean, oh_clean)
Xb_test = base_matrix(df_test, oh_test)
Xb_aug = base_matrix(aug_df, oh_aug) if aug_df is not None else None

# spline inputs, pre-sliced as float64
SP_CLEAN = df_clean[SPLINE_COLS].to_numpy(dtype=np.float64)
SP_TEST = df_test[SPLINE_COLS].to_numpy(dtype=np.float64)
SP_AUG = aug_df[SPLINE_COLS].to_numpy(dtype=np.float64) \
    if aug_df is not None else None

print(f"  Xb_clean: {Xb_clean.shape}")
print(f"  Xb_test:  {Xb_test.shape}")
print(f"  spline inputs: {SP_CLEAN.shape}")

del oh_all, oh_clean, oh_aug, oh_test
gc.collect()

# ============================================================
# 3. CROSS VALIDATION
# ============================================================
print(f"\n{'=' * 70}")
print(f"  {len(folds)}-FOLD CV")
print(f"{'=' * 70}")

oof = np.zeros(len(df_clean), dtype=np.float32)
test_pred = np.zeros(len(df_test), dtype=np.float64)
fold_aucs = []

t_cv = time.time()

for k, (tr, va) in enumerate(folds):
    t0 = time.time()

    y_tr = y_train_all[tr]
    Xb_tr = Xb_clean[tr]
    keys_tr = df_clean.iloc[tr][KEY_COLS].reset_index(drop=True)

    sp_tr = SP_CLEAN[tr]

    if aug_df is not None:
        Xb_tr = np.vstack([Xb_tr, Xb_aug])
        y_tr = np.concatenate([y_tr, aug_y])
        keys_tr = pd.concat(
            [keys_tr, aug_df[KEY_COLS].reset_index(drop=True)],
            ignore_index=True,
        )
        sp_tr = np.vstack([sp_tr, SP_AUG])

    # ---- spline block, fit on this fold's training rows ----
    blocks_tr, blocks_va, blocks_te = [Xb_tr], [Xb_clean[va]], [Xb_test]

    if SPLINE_COLS:
        spl = SplineTransformer(**SPLINE_KWARGS)
        spl.fit(sp_tr)
        blocks_tr.append(spl.transform(sp_tr).astype(np.float32))
        blocks_va.append(spl.transform(SP_CLEAN[va]).astype(np.float32))
        blocks_te.append(spl.transform(SP_TEST).astype(np.float32))
        n_spl = blocks_tr[-1].shape[1]
        del spl

    # ---- target encoding, fit on this fold's training rows ----
    if TE_MS:
        enc = MEstimateTargetEncoder(ms=TE_MS, n_inner=5, seed=42)
        blocks_tr.append(
            enc.fit_transform(keys_tr, y_tr).to_numpy(dtype=np.float32))
        blocks_va.append(
            enc.transform(df_clean.iloc[va][KEY_COLS]
                          .reset_index(drop=True)).to_numpy(dtype=np.float32))
        blocks_te.append(
            enc.transform(df_test[KEY_COLS]
                          .reset_index(drop=True)).to_numpy(dtype=np.float32))
        del enc

    X_tr = np.hstack(blocks_tr)
    X_va = np.hstack(blocks_va)
    X_te = np.hstack(blocks_te)

    sc = StandardScaler()
    Xt = sc.fit_transform(X_tr)
    Xv = sc.transform(X_va)
    Xs = sc.transform(X_te)

    model = LogisticRegression(**LR_PARAMS)
    model.fit(Xt, y_tr)

    p_va = model.predict_proba(Xv)[:, 1]
    p_te = model.predict_proba(Xs)[:, 1]

    oof[va] = p_va
    test_pred += p_te / len(folds)
    auc = roc_auc_score(y[va], p_va)
    fold_aucs.append(auc)

    print(f"  fold {k}: AUC={auc:.5f}  n_tr={len(X_tr):>6}  "
          f"cols={X_tr.shape[1]:>4}  [{time.time() - t0:.0f}s]")

    del X_tr, X_va, X_te, Xt, Xv, Xs, model, Xb_tr, keys_tr, sp_tr
    del blocks_tr, blocks_va, blocks_te
    gc.collect()

oof_auc = roc_auc_score(y, oof)
fold_aucs = np.array(fold_aucs)

print(f"\n  OOF AUC:  {oof_auc:.5f}")
print(f"  folds:    {np.round(fold_aucs, 5)}")
print(f"  mean+-sd: {fold_aucs.mean():.5f} +- {fold_aucs.std():.5f}")
print(f"  vs ref:   {oof_auc - REFERENCE_AUC:+.5f}  (ref={REFERENCE_AUC})")
print(f"  CV time:  {time.time() - t_cv:.0f}s")

# ============================================================
# 4. COMPARISON AGAINST exp_011
# ============================================================
base_fa_path = os.path.join(ART, f'foldauc_{BASE_NAME}.npy')
base_oof_path = os.path.join(ART, f'oof_{BASE_NAME}.npy')

if os.path.exists(base_fa_path):
    base_fa = np.load(base_fa_path)
    print(f"\n{'=' * 70}")
    print(f"  vs {BASE_NAME}")
    print(f"{'=' * 70}")
    print(f"  {'fold':<6}{'LR':>10}{'spline':>10}{'delta':>10}")
    for k in range(len(fold_aucs)):
        print(f"  {k:<6}{base_fa[k]:>10.5f}{fold_aucs[k]:>10.5f}"
              f"{fold_aucs[k] - base_fa[k]:>+10.5f}")
    n_better = int((fold_aucs > base_fa).sum())
    print(f"  folds improved: {n_better}/{len(fold_aucs)}")

    if os.path.exists(base_oof_path):
        base_oof = np.load(base_oof_path)
        base_auc = roc_auc_score(y, base_oof)
        print(f"  OOF: LR={base_auc:.5f}  spline={oof_auc:.5f}  "
              f"delta={oof_auc - base_auc:+.5f}")
        verdict = "ADOPT" if (n_better >= 4 and oof_auc > base_auc) else "REJECT"
        print(f"  verdict (>=4/5 folds and higher OOF): {verdict}")
else:
    print(f"\n  ({BASE_NAME} not found -- run exp_011 first for the comparison)")

# ============================================================
# 5. SAVE
# ============================================================
print(f"\n{'=' * 70}")
print("  SAVE")
print(f"{'=' * 70}")

np.save(os.path.join(ART, f'oof_{RUN_NAME}.npy'), oof)
np.save(os.path.join(ART, f'test_{RUN_NAME}.npy'), test_pred.astype(np.float32))
np.save(os.path.join(ART, f'foldauc_{RUN_NAME}.npy'), fold_aucs)

sub_path = os.path.join(SUB_DIR, f'{EXP}_{RUN_NAME}.csv')
pd.DataFrame({'id': test_ids, 'is_fraud': test_pred}).to_csv(sub_path,
                                                             index=False)

print(f"  oof_{RUN_NAME}.npy")
print(f"  test_{RUN_NAME}.npy")
print(f"  foldauc_{RUN_NAME}.npy")
print(f"  {sub_path}")

print(f"\n  test preds: min={test_pred.min():.6f} "
      f"max={test_pred.max():.6f} mean={test_pred.mean():.6f}")
print("=" * 70)
