# experiments/exp_014_glm_boost.py
"""
exp014 -- M5: GLM boost.

Per fold:
    1. fit the base logistic model on the training rows
    2. take its raw logit (decision_function)
    3. fit a 4-leaf LightGBM with that logit as init_score
    4. predict sigmoid(base_logit + tree_raw_score)

predict_proba() does NOT include the init_score -- it is added by hand.
No scale_pos_weight: the base model already carries the imbalance shift.

Writes:
    data/processed/v2/oof_glmboost_<DATASET>.npy
    data/processed/v2/test_glmboost_<DATASET>.npy
    data/processed/v2/foldauc_glmboost_<DATASET>.npy
    submissions/exp014_glmboost_<DATASET>.csv
"""

import os
import sys
import json
import time
import gc

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import expit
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

EXP = 'exp014'

# ---- switches ----
DATASET = 'raw'          # 'raw' | 'pseudo' | 'relabel' | 'pseudo_relabel'
BASE_MODEL = 'lr'        # 'lr' or 'spline' -- which logit starts the trees

# ---- design ----
DESIGN_GROUPS = ['base', 'temporal', 'interactions', 'log', 'digits', 'counts']
TE_MS = (5, 20, 100)

SPLINE_CANDIDATES = [
    'amount_usd', 'account_balance_usd', 'hours_since_last_txn',
    'velocity_score', 'distance_from_home_km',
    'merchant_risk_score', 'customer_age', 'card_age_months',
]
SPLINE_MIN_UNIQUE = 50
SPLINE_KWARGS = dict(n_knots=8, degree=3, knots='quantile',
                     extrapolation='linear', include_bias=False)

# ---- base model ----
LR_PARAMS = dict(C=0.1, class_weight='balanced', solver='lbfgs',
                 max_iter=500, tol=1e-4, random_state=42)

# ---- booster ----
BOOST_PARAMS = dict(
    n_estimators=500,
    num_leaves=4,
    max_depth=3,
    learning_rate=0.05,
    min_child_samples=100,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=42,
    verbose=-1,
)

REFERENCE_AUC = 0.94915     # exp_011 OOF

DATASET_SPEC = {
    'raw':            {'labels': 'y_clean',  'aug': None},
    'pseudo':         {'labels': 'y_clean',  'aug': 'pseudo'},
    'relabel':        {'labels': 'y_relabel', 'aug': None},
    'pseudo_relabel': {'labels': 'y_relabel', 'aug': 'pseudo_relabel'},
}

assert DATASET in DATASET_SPEC, f"unknown DATASET {DATASET!r}"
assert BASE_MODEL in ('lr', 'spline'), f"unknown BASE_MODEL {BASE_MODEL!r}"
SPEC = DATASET_SPEC[DATASET]
RUN_NAME = f'glmboost_{DATASET}_{BASE_MODEL}'
BASE_NAME = f'lr_{DATASET}'

# ============================================================
# 1. LOAD
# ============================================================
print("=" * 70)
print(f"  {EXP} -- GLM BOOST  (DATASET={DATASET}, BASE={BASE_MODEL})")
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
               and df_clean[c].nunique() >= SPLINE_MIN_UNIQUE] \
    if BASE_MODEL == 'spline' else []

print(f"  clean: {df_clean.shape}   test: {df_test.shape}")
print(f"  numeric design cols: {len(NUM_COLS)}")
print(f"  key cols:            {len(KEY_COLS)}")
if BASE_MODEL == 'spline':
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

SP_CLEAN = df_clean[SPLINE_COLS].to_numpy(dtype=np.float64) \
    if SPLINE_COLS else None
SP_TEST = df_test[SPLINE_COLS].to_numpy(dtype=np.float64) \
    if SPLINE_COLS else None
SP_AUG = aug_df[SPLINE_COLS].to_numpy(dtype=np.float64) \
    if (SPLINE_COLS and aug_df is not None) else None

print(f"  Xb_clean: {Xb_clean.shape}")
print(f"  Xb_test:  {Xb_test.shape}")

del oh_all, oh_clean, oh_aug, oh_test
gc.collect()

# ============================================================
# 3. CROSS VALIDATION
# ============================================================
print(f"\n{'=' * 70}")
print(f"  {len(folds)}-FOLD CV")
print(f"{'=' * 70}")

oof = np.zeros(len(df_clean), dtype=np.float32)
base_oof = np.zeros(len(df_clean), dtype=np.float32)
test_pred = np.zeros(len(df_test), dtype=np.float64)
fold_aucs = []
base_fold_aucs = []
tree_contrib = []

t_cv = time.time()

for k, (tr, va) in enumerate(folds):
    t0 = time.time()

    y_tr = y_train_all[tr]
    Xb_tr = Xb_clean[tr]
    keys_tr = df_clean.iloc[tr][KEY_COLS].reset_index(drop=True)
    sp_tr = SP_CLEAN[tr] if SP_CLEAN is not None else None

    if aug_df is not None:
        Xb_tr = np.vstack([Xb_tr, Xb_aug])
        y_tr = np.concatenate([y_tr, aug_y])
        keys_tr = pd.concat(
            [keys_tr, aug_df[KEY_COLS].reset_index(drop=True)],
            ignore_index=True,
        )
        if SP_AUG is not None:
            sp_tr = np.vstack([sp_tr, SP_AUG])

    blocks_tr, blocks_va, blocks_te = [Xb_tr], [Xb_clean[va]], [Xb_test]

    if SPLINE_COLS:
        spl = SplineTransformer(**SPLINE_KWARGS)
        spl.fit(sp_tr)
        blocks_tr.append(spl.transform(sp_tr).astype(np.float32))
        blocks_va.append(spl.transform(SP_CLEAN[va]).astype(np.float32))
        blocks_te.append(spl.transform(SP_TEST).astype(np.float32))
        del spl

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

    # ---- base logistic model ----
    base = LogisticRegression(**LR_PARAMS)
    base.fit(Xt, y_tr)

    logit_tr = base.decision_function(Xt)
    logit_va = base.decision_function(Xv)
    logit_te = base.decision_function(Xs)

    base_oof[va] = expit(logit_va)

    # ---- booster on the residual ----
    booster = lgb.LGBMClassifier(**BOOST_PARAMS)
    booster.fit(Xt, y_tr, init_score=logit_tr)

    raw_va = booster.booster_.predict(Xv, raw_score=True)
    raw_te = booster.booster_.predict(Xs, raw_score=True)

    p_va = expit(logit_va + raw_va)
    p_te = expit(logit_te + raw_te)

    oof[va] = p_va
    test_pred += p_te / len(folds)

    auc = roc_auc_score(y[va], p_va)
    base_auc = roc_auc_score(y[va], base_oof[va])
    fold_aucs.append(auc)
    base_fold_aucs.append(base_auc)
    tree_contrib.append({
        'mean': float(raw_va.mean()),
        'std': float(raw_va.std()),
    })

    print(f"  fold {k}: base={base_auc:.5f}  boost={auc:.5f}  "
          f"({auc - base_auc:+.5f})  "
          f"tree_mean={tree_contrib[-1]['mean']:+.3f} "
          f"tree_std={tree_contrib[-1]['std']:.3f}  "
          f"cols={X_tr.shape[1]}  [{time.time() - t0:.0f}s]")


    del X_tr, X_va, X_te, Xt, Xv, Xs, base, booster, Xb_tr, keys_tr
    del blocks_tr, blocks_va, blocks_te, sp_tr
    gc.collect()

oof_auc = roc_auc_score(y, oof)
base_oof_auc = roc_auc_score(y, base_oof)
fold_aucs = np.array(fold_aucs)
base_fold_aucs = np.array(base_fold_aucs)

print(f"\n  OOF AUC:        {oof_auc:.5f}")
print(f"  base LR OOF:    {base_oof_auc:.5f}")
print(f"  boost gain:     {oof_auc - base_oof_auc:+.5f}")
print(f"  folds:          {np.round(fold_aucs, 5)}")
print(f"  mean+-sd:       {fold_aucs.mean():.5f} +- {fold_aucs.std():.5f}")
print(f"  vs exp011 ref:  {oof_auc - REFERENCE_AUC:+.5f}  "
      f"(ref={REFERENCE_AUC})")
tm = float(np.mean([t['mean'] for t in tree_contrib]))
ts = float(np.mean([t['std'] for t in tree_contrib]))
print(f"  tree mean:      {tm:+.4f}  "
      f"(intercept shift; -log(pos_w) = {-np.log(57.7):+.4f})")
print(f"  tree std:       {ts:.4f}  "
      f"(actual refinement -- this is what can change AUC)")

print(f"  CV time:        {time.time() - t_cv:.0f}s")

# ============================================================
# 4. COMPARISON
# ============================================================
print(f"\n{'=' * 70}")
print("  FOLD-BY-FOLD vs BASE LR (same run)")
print(f"{'=' * 70}")
print(f"  {'fold':<6}{'base':>10}{'boost':>10}{'delta':>10}")
for k in range(len(fold_aucs)):
    print(f"  {k:<6}{base_fold_aucs[k]:>10.5f}{fold_aucs[k]:>10.5f}"
          f"{fold_aucs[k] - base_fold_aucs[k]:>+10.5f}")
n_better = int((fold_aucs > base_fold_aucs).sum())
print(f"  folds improved: {n_better}/{len(fold_aucs)}")

base_oof_path = os.path.join(ART, f'oof_{BASE_NAME}.npy')
if os.path.exists(base_oof_path):
    ext = np.load(base_oof_path)
    print(f"\n  rank corr with {BASE_NAME}: "
          f"{pd.Series(ext).corr(pd.Series(oof), method='spearman'):.6f}")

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
