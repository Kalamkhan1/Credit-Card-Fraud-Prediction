# experiments/exp_013_tiny_lgbm.py
"""
exp013 -- M3: 4-leaf LightGBM with native categoricals.

Same folds, same labels, same target encoding as exp_011.
The 5 categorical columns go in as pandas `category` dtype instead of
one-hot dummies, so LightGBM splits them natively.

Writes:
    data/processed/v2/oof_lgbm_<DATASET>.npy
    data/processed/v2/test_lgbm_<DATASET>.npy
    data/processed/v2/foldauc_lgbm_<DATASET>.npy
    submissions/exp013_lgbm_<DATASET>.csv

No early stopping: that would use the validation fold to pick the tree count.
"""

import os
import sys
import json
import time
import gc

import numpy as np
import pandas as pd
import lightgbm as lgb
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

EXP = 'exp013'

# ---- the one switch ----
DATASET = 'raw'

# ---- design ----
DESIGN_GROUPS = ['base', 'temporal', 'interactions', 'log', 'digits', 'counts']
TE_MS = (5, 20, 100)

# ---- model ----
LGBM_PARAMS = dict(
    n_estimators=1000,
    num_leaves=4,
    max_depth=3,
    learning_rate=0.05,
    min_child_samples=50,
    subsample=0.9,
    subsample_freq=1,
    colsample_bytree=0.9,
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
SPEC = DATASET_SPEC[DATASET]
RUN_NAME = f'lgbm_{DATASET}'
BASE_NAME = f'lr_{DATASET}'

# ============================================================
# 1. LOAD
# ============================================================
print("=" * 70)
print(f"  {EXP} -- 4-LEAF LGBM, NATIVE CATS  (DATASET={DATASET})")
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

print(f"  clean: {df_clean.shape}   test: {df_test.shape}")
print(f"  numeric design cols: {len(NUM_COLS)}")
print(f"  native categoricals: {len(CAT)} -> {CAT}")
print(f"  key cols:            {len(KEY_COLS)}")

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

# fixed category lists, built from all frames combined (no labels involved)
cat_all = pd.concat([f[CAT] for f in frames], axis=0, ignore_index=True)
CAT_DTYPES = {
    c: pd.CategoricalDtype(categories=pd.Index(cat_all[c].dropna().unique()))
    for c in CAT
}
print(f"  categorical cardinalities: "
      f"{ {c: len(CAT_DTYPES[c].categories) for c in CAT} }")


def base_frame(df):
    """Numeric columns + the 5 categoricals as category dtype."""
    out = df[NUM_COLS].copy()
    for c in CAT:
        out[c] = df[c].astype(CAT_DTYPES[c])
    return out


Xb_clean = base_frame(df_clean)
Xb_test = base_frame(df_test)
Xb_aug = base_frame(aug_df) if aug_df is not None else None

print(f"  Xb_clean: {Xb_clean.shape}  (numeric + categorical, no one-hot)")
print(f"  Xb_test:  {Xb_test.shape}")

# ============================================================
# 3. CROSS VALIDATION
# ============================================================
print(f"\n{'=' * 70}")
print(f"  {len(folds)}-FOLD CV")
print(f"{'=' * 70}")

oof = np.zeros(len(df_clean), dtype=np.float32)
test_pred = np.zeros(len(df_test), dtype=np.float64)
fold_aucs = []
last_model = None

t_cv = time.time()

for k, (tr, va) in enumerate(folds):
    t0 = time.time()

    y_tr = y_train_all[tr]
    Xb_tr = Xb_clean.iloc[tr].reset_index(drop=True)
    keys_tr = df_clean.iloc[tr][KEY_COLS].reset_index(drop=True)

    if aug_df is not None:
        Xb_tr = pd.concat([Xb_tr, Xb_aug], axis=0, ignore_index=True)
        y_tr = np.concatenate([y_tr, aug_y])
        keys_tr = pd.concat(
            [keys_tr, aug_df[KEY_COLS].reset_index(drop=True)],
            ignore_index=True,
        )

    parts_tr = [Xb_tr]
    parts_va = [Xb_clean.iloc[va].reset_index(drop=True)]
    parts_te = [Xb_test]

    if TE_MS:
        enc = MEstimateTargetEncoder(ms=TE_MS, n_inner=5, seed=42)
        parts_tr.append(enc.fit_transform(keys_tr, y_tr))
        parts_va.append(enc.transform(
            df_clean.iloc[va][KEY_COLS].reset_index(drop=True)))
        parts_te.append(enc.transform(
            df_test[KEY_COLS].reset_index(drop=True)))
        del enc

    X_tr = pd.concat(parts_tr, axis=1)
    X_va = pd.concat(parts_va, axis=1)
    X_te = pd.concat(parts_te, axis=1)

    pos_weight = float((y_tr == 0).sum()) / max(float((y_tr == 1).sum()), 1.0)

    model = lgb.LGBMClassifier(scale_pos_weight=pos_weight, **LGBM_PARAMS)
    model.fit(X_tr, y_tr, categorical_feature=CAT)

    p_va = model.predict_proba(X_va)[:, 1]
    p_te = model.predict_proba(X_te)[:, 1]

    oof[va] = p_va
    test_pred += p_te / len(folds)
    auc = roc_auc_score(y[va], p_va)
    fold_aucs.append(auc)
    last_model = model

    print(f"  fold {k}: AUC={auc:.5f}  n_tr={len(X_tr):>6}  "
          f"cols={X_tr.shape[1]:>4}  pos_w={pos_weight:.1f}  "
          f"[{time.time() - t0:.0f}s]")

    del X_tr, X_va, X_te, Xb_tr, keys_tr, parts_tr, parts_va, parts_te
    gc.collect()

oof_auc = roc_auc_score(y, oof)
fold_aucs = np.array(fold_aucs)

print(f"\n  OOF AUC:  {oof_auc:.5f}")
print(f"  folds:    {np.round(fold_aucs, 5)}")
print(f"  mean+-sd: {fold_aucs.mean():.5f} +- {fold_aucs.std():.5f}")
print(f"  vs ref:   {oof_auc - REFERENCE_AUC:+.5f}  (ref={REFERENCE_AUC})")
print(f"  CV time:  {time.time() - t_cv:.0f}s")

# ============================================================
# 4. FEATURE IMPORTANCE  (did the categoricals get used?)
# ============================================================
print(f"\n{'=' * 70}")
print("  TOP 20 BY GAIN  (last fold)")
print(f"{'=' * 70}")

imp = pd.DataFrame({
    'feature': last_model.feature_name_,
    'gain': last_model.booster_.feature_importance(importance_type='gain'),
}).sort_values('gain', ascending=False).reset_index(drop=True)
imp.insert(0, 'rank', np.arange(1, len(imp) + 1))

print(imp.head(20).to_string(index=False))

cat_ranks = {c: int(imp.loc[imp['feature'] == c, 'rank'].iloc[0])
             for c in CAT if c in set(imp['feature'])}
print(f"\n  categorical ranks (by gain): {cat_ranks}")
print(f"  out of {len(imp)} features")


# ============================================================
# 5. COMPARISON AGAINST exp_011
# ============================================================
base_fa_path = os.path.join(ART, f'foldauc_{BASE_NAME}.npy')
base_oof_path = os.path.join(ART, f'oof_{BASE_NAME}.npy')

if os.path.exists(base_fa_path):
    base_fa = np.load(base_fa_path)
    print(f"\n{'=' * 70}")
    print(f"  vs {BASE_NAME}")
    print(f"{'=' * 70}")
    print(f"  {'fold':<6}{'LR':>10}{'lgbm':>10}{'delta':>10}")
    for k in range(len(fold_aucs)):
        print(f"  {k:<6}{base_fa[k]:>10.5f}{fold_aucs[k]:>10.5f}"
              f"{fold_aucs[k] - base_fa[k]:>+10.5f}")
    n_better = int((fold_aucs > base_fa).sum())
    print(f"  folds improved: {n_better}/{len(fold_aucs)}")

    if os.path.exists(base_oof_path):
        base_oof = np.load(base_oof_path)
        base_auc = roc_auc_score(y, base_oof)
        print(f"  OOF: LR={base_auc:.5f}  lgbm={oof_auc:.5f}  "
              f"delta={oof_auc - base_auc:+.5f}")
        print(f"  rank corr with LR: "
              f"{pd.Series(base_oof).corr(pd.Series(oof), method='spearman'):.6f}")
        print("  (LGBM does not need to beat LR to earn a stack slot -- "
              "it needs to disagree with it)")
else:
    print(f"\n  ({BASE_NAME} not found -- run exp_011 first)")

# ============================================================
# 6. SAVE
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
