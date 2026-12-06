# experiments/exp_010_build_features.py
"""
exp010 -- build the v2 feature frame, the folds, and run the FE ablation.

Outlier removal is OFF. exp_017 measured it: removing 13,766 legit rows cost
+0.00035 AUC on the full row set (no-OR better in 5 of 5 folds). It also
inflated every OOF score by ~0.0036, because scoring on the filtered rows is
easier than scoring on the real distribution.

Everything is now built and scored on all 699,960 rows.

Outputs (data/processed/v2/):
    fe_train.parquet     FE frame, all train rows
    fe_test.parquet      FE frame, all test rows
    y_clean.npy          labels, all train rows
    clean_index.npy      row indices used (all rows while USE_OR is False)
    folds.npy            5 x (train_idx, valid_idx) into fe_train
    meta.json            shapes, groups, column lists
    ablation.json        FE ladder results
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.features import FraudFeatureEngineerV2
from src.preprocessing import MEstimateTargetEncoder

# ============================================================
# CONFIG
# ============================================================
TRAIN_PATH = "E:/random/Credit-Card-Fraud_prediction/data/raw/train.csv"
TEST_PATH = "E:/random/Credit-Card-Fraud_prediction/data/raw/test.csv"

BASE_DIR = os.path.join(os.path.dirname(__file__), '..')
NPZ_DIR = os.path.join(BASE_DIR, 'data', 'processed', 'LR-Version')
ART = os.path.join(BASE_DIR, 'data', 'processed', 'v2')
os.makedirs(ART, exist_ok=True)

EXP = 'exp010'

N_FOLDS = 5
SEED = 42

# outlier removal is off -- see exp_017
USE_OR = False

# relabel / pseudo variants are off -- both measured worse on the leaderboard
# (relabel -0.0047, pseudo -0.0003 against their own baselines)
INCLUDE_LABEL_VARIANTS = False

# fold 0 only = fast screen. Use range(N_FOLDS) for the full comparison.
ABLATION_FOLDS = [0]

LR_PARAMS = dict(C=0.1, class_weight='balanced', solver='lbfgs',
                 max_iter=500, tol=1e-4, random_state=SEED)

CONFIGS = [
    ('1_base',           ['base']),
    ('2_temporal_inter', ['base', 'temporal', 'interactions']),
    ('3_log',            ['base', 'temporal', 'interactions', 'log']),
    ('4_digits',         ['base', 'temporal', 'interactions', 'log', 'digits']),
    ('5_counts',         ['base', 'temporal', 'interactions', 'log', 'digits',
                          'counts']),
]

NPZ_FILES = ['dataset_pseudo', 'dataset_relabel', 'dataset_pseudo_relabel']


# ============================================================
# HELPERS
# ============================================================
def make_folds(y, n_splits=N_FOLDS, seed=SEED):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(tr, va) for tr, va in skf.split(np.zeros(len(y)), y)]


def save_folds(path, folds):
    arr = np.empty(len(folds), dtype=object)
    for i, f in enumerate(folds):
        arr[i] = f
    np.save(path, arr, allow_pickle=True)


def print_folds(folds, y):
    for k, (tr, va) in enumerate(folds):
        print(f"    fold {k}: train={len(tr):>6}  valid={len(va):>6}  "
              f"fraud={int(y[va].sum()):>5}")


# ============================================================
# 1. LOAD + FE
# ============================================================
print("=" * 70)
print(f"  {EXP} -- LOAD + FEATURE ENGINEERING")
print("=" * 70)

t0 = time.time()
train_raw = pd.read_csv(TRAIN_PATH)
test_raw = pd.read_csv(TEST_PATH)
print(f"  train: {train_raw.shape}   test: {test_raw.shape}")

fe = FraudFeatureEngineerV2(one_hot=False)
df_all = fe.fit_transform(train_raw, test_raw)
df_test = fe.transform(test_raw)

fe.summary()
print(f"  built in {time.time() - t0:.1f}s")

assert len(df_all) == len(train_raw), "FE changed the train row count"
assert len(df_test) == len(test_raw), "FE changed the test row count"
assert not df_all.isna().any().any(), "NaNs in the train frame"

y_csv = train_raw['is_fraud'].astype(np.int8).to_numpy()

CAT = fe.cat_cols
OH_ALL = pd.get_dummies(df_all[CAT].astype('category'), dtype=np.int8)
OH_COLS = list(OH_ALL.columns)
print(f"  one-hot block: {len(OH_COLS)} columns")


def get_oh(df):
    return pd.get_dummies(df[CAT].astype('category'), dtype=np.int8) \
             .reindex(columns=OH_COLS, fill_value=0)


# ============================================================
# 2. ROW SELECTION
# ============================================================
print(f"\n{'=' * 70}")
print(f"  ROW SELECTION  (USE_OR={USE_OR})")
print(f"{'=' * 70}")

if USE_OR:
    nz_idx = np.load(os.path.join(NPZ_DIR, 'dataset_relabel.npz'),
                     allow_pickle=True)
    ti = nz_idx['train_indices']
    assert len(np.unique(ti)) == len(ti), "train_indices has duplicates"
    assert ti.max() < len(train_raw), "train_indices out of range"

    order = np.argsort(ti)
    clean_index = ti[order]
    print(f"  using npz train_indices: {len(clean_index)} rows")
else:
    clean_index = np.arange(len(train_raw))
    print(f"  using all rows: {len(clean_index)}")

y_clean = y_csv[clean_index].astype(np.int8)
print(f"  rows: {len(clean_index)}  fraud={int(y_clean.sum())} "
      f"({y_clean.mean():.4%})")

df_clean = df_all.iloc[clean_index].reset_index(drop=True)
OH_CLEAN = OH_ALL.iloc[clean_index].reset_index(drop=True)

# ============================================================
# 3. LABEL VARIANTS  (off by default)
# ============================================================
y_relabel = None
aug_sets = {}

if INCLUDE_LABEL_VARIANTS:
    print(f"\n{'=' * 70}")
    print("  LABEL VARIANTS")
    print(f"{'=' * 70}")

    nz = {}
    for name in NPZ_FILES:
        path = os.path.join(NPZ_DIR, f'{name}.npz')
        if not os.path.exists(path):
            print(f"  MISSING {name}")
            continue
        nz[name] = np.load(path, allow_pickle=True)
        print(f"  loaded {name}: X={nz[name]['X'].shape}")

    # relabeled labels, mapped back onto the full row space
    if 'dataset_relabel' in nz:
        d = nz['dataset_relabel']
        ti_rel = d['train_indices']
        n_npz = len(ti_rel)
        o = np.argsort(ti_rel)
        rel_idx = ti_rel[o]
        rel_lab = d['y'][:n_npz][o].astype(np.int8)

        y_relabel = y_csv.copy()
        y_relabel[rel_idx] = rel_lab
        n_flip = int((y_relabel != y_csv).sum())
        n_decl = len(d['relabel_indices']) if 'relabel_indices' in d.files else -1
        print(f"  relabeled rows: {n_flip}  (npz says {n_decl})")
        if n_flip == 0:
            y_relabel = None
            print("  -> no rows differ; y_relabel disabled")

    # pseudo rows: test rows appended with assigned labels.
    # slice with each file's own train_indices length, not the clean-set size
    for name, key in [('dataset_pseudo', 'pseudo'),
                      ('dataset_pseudo_relabel', 'pseudo_relabel')]:
        if name not in nz:
            continue
        d = nz[name]
        if 'test_indices' not in d.files:
            continue

        n_npz = len(d['train_indices'])
        tei = d['test_indices']
        y_aug = d['y'][n_npz:].astype(np.int8)
        assert len(tei) == len(y_aug), \
            f"{name}: {len(tei)} test_indices vs {len(y_aug)} labels"

        o = np.argsort(tei)
        tei, y_aug = tei[o], y_aug[o]

        df_aug = fe.transform(test_raw.iloc[tei]).reset_index(drop=True)
        aug_sets[key] = {'df': df_aug, 'oh': get_oh(df_aug), 'y': y_aug}
        print(f"  {key}: {len(df_aug)} rows  fraud={int(y_aug.sum())} "
              f"({y_aug.mean():.4%})")
else:
    print("  label variants disabled (INCLUDE_LABEL_VARIANTS=False)")

del df_all, OH_ALL
gc.collect()

# ============================================================
# 4. FOLDS  (on all selected rows)
# ============================================================
print(f"\n{'=' * 70}")
print("  FOLDS")
print(f"{'=' * 70}")

folds = make_folds(y_clean)
print_folds(folds, y_clean)

# ============================================================
# 5. SAVE
# ============================================================
print(f"\n{'=' * 70}")
print("  SAVE")
print(f"{'=' * 70}")

df_clean.to_parquet(os.path.join(ART, 'fe_train.parquet'), index=False)
df_test.to_parquet(os.path.join(ART, 'fe_test.parquet'), index=False)
np.save(os.path.join(ART, 'y_clean.npy'), y_clean)
np.save(os.path.join(ART, 'clean_index.npy'), clean_index)
save_folds(os.path.join(ART, 'folds.npy'), folds)

if y_relabel is not None:
    np.save(os.path.join(ART, 'y_relabel.npy'), y_relabel)

for key, s in aug_sets.items():
    s['df'].to_parquet(os.path.join(ART, f'aug_{key}.parquet'), index=False)
    np.save(os.path.join(ART, f'aug_{key}_y.npy'), s['y'])

meta = {
    'n_train_raw': int(len(train_raw)),
    'n_test': int(len(test_raw)),
    'n_clean': int(len(df_clean)),
    'n_fraud': int(y_clean.sum()),
    'use_or': bool(USE_OR),
    'n_folds': N_FOLDS,
    'seed': SEED,
    'one_hot_in_frame': False,
    'cat_cols': list(fe.cat_cols),
    'key_cols': list(fe.key_cols),
    'numeric_cols': list(fe.numeric_cols),
    'spline_cols': list(fe.spline_cols),
    'one_hot_columns': OH_COLS,
    'groups': {k: list(v) for k, v in fe.groups.items()},
    'available': {'y_relabel': y_relabel is not None,
                  'aug': sorted(aug_sets)},
    'naming': {'oof': 'oof_<name>.npy', 'test': 'test_<name>.npy',
               'foldauc': 'foldauc_<name>.npy'},
}
with open(os.path.join(ART, 'meta.json'), 'w') as f:
    json.dump(meta, f, indent=2)

print(f"  fe_train.parquet  {df_clean.shape}")
print(f"  fe_test.parquet   {df_test.shape}")
print(f"  y_clean.npy  clean_index.npy  folds.npy  meta.json")
for key, s in aug_sets.items():
    print(f"  aug_{key}.parquet  {s['df'].shape}")
print(f"  wrote to {ART}")

# ============================================================
# 6. ABLATION
# ============================================================
print(f"\n{'=' * 70}")
print(f"  ABLATION  (LR, folds={ABLATION_FOLDS})")
print("=" * 70)


def run_config(label, groups, df_c, oh_c, y_orig, y_train_vec,
               fold_list, use_te, aug=None):
    num = [c for c in fe.select(*groups) if c not in fe.cat_cols]
    aucs, n_cols = [], None

    for k in fold_list:
        tr, va = folds[k]

        df_tr = df_c.iloc[tr]
        oh_tr = oh_c.iloc[tr]
        y_tr = y_train_vec[tr]

        if aug is not None:
            df_tr = pd.concat([df_tr, aug['df']], axis=0, ignore_index=True)
            oh_tr = pd.concat([oh_tr, aug['oh']], axis=0, ignore_index=True)
            y_tr = np.concatenate([y_tr, aug['y']])

        df_va = df_c.iloc[va]
        oh_va = oh_c.iloc[va]
        y_va = y_orig[va]

        X_tr = pd.concat([df_tr[num], oh_tr], axis=1)
        X_va = pd.concat([df_va[num], oh_va], axis=1)

        if use_te:
            enc = MEstimateTargetEncoder(ms=(5, 20, 100), n_inner=5, seed=SEED)
            X_tr = pd.concat(
                [X_tr, enc.fit_transform(df_tr[fe.key_cols], y_tr)], axis=1)
            X_va = pd.concat(
                [X_va, enc.transform(df_va[fe.key_cols])], axis=1)

        n_cols = X_tr.shape[1]

        sc = StandardScaler()
        Xt = sc.fit_transform(X_tr.to_numpy(dtype=np.float32))
        Xv = sc.transform(X_va.to_numpy(dtype=np.float32))

        model = LogisticRegression(**LR_PARAMS)
        model.fit(Xt, y_tr)
        aucs.append(float(roc_auc_score(y_va, model.predict_proba(Xv)[:, 1])))

        del X_tr, X_va, Xt, Xv, model, df_tr, oh_tr
        gc.collect()

    return float(np.mean(aucs)), n_cols


ablation = {}
t_abl = time.time()

print("\n  -- FE ladder --")
prev = None
for label, groups in CONFIGS:
    t0 = time.time()
    auc, n_cols = run_config(label, groups, df_clean, OH_CLEAN,
                             y_clean, y_clean, ABLATION_FOLDS, use_te=False)
    delta = '' if prev is None else f"  ({auc - prev:+.5f})"
    print(f"  {label:<20} cols={n_cols:>4}  AUC={auc:.5f}{delta}"
          f"   [{time.time() - t0:.0f}s]")
    ablation[label] = {'auc': auc, 'n_cols': n_cols, 'groups': groups,
                       'use_te': False, 'aug': None}
    prev = auc

FULL = CONFIGS[-1][1]

t0 = time.time()
auc, n_cols = run_config('6_te', FULL, df_clean, OH_CLEAN,
                         y_clean, y_clean, ABLATION_FOLDS, use_te=True)
print(f"  {'6_te':<20} cols={n_cols:>4}  AUC={auc:.5f}"
      f"  ({auc - prev:+.5f})   [{time.time() - t0:.0f}s]")
ablation['6_te'] = {'auc': auc, 'n_cols': n_cols, 'groups': FULL,
                    'use_te': True, 'aug': None}
base_te = auc

if INCLUDE_LABEL_VARIANTS:
    print("\n  -- label variants, full design --")
    variants = []
    if y_relabel is not None:
        variants.append(('7_te_relabel', y_relabel, None))
    if 'pseudo' in aug_sets:
        variants.append(('8_te_pseudo', y_clean, 'pseudo'))
    if 'pseudo_relabel' in aug_sets and y_relabel is not None:
        variants.append(('9_te_pseudo_relabel', y_relabel, 'pseudo_relabel'))

    for label, yvec, aug_key in variants:
        t0 = time.time()
        auc, n_cols = run_config(label, FULL, df_clean, OH_CLEAN,
                                 y_clean, yvec, ABLATION_FOLDS, use_te=True,
                                 aug=aug_sets.get(aug_key))
        print(f"  {label:<20} cols={n_cols:>4}  AUC={auc:.5f}"
              f"  ({auc - base_te:+.5f} vs 6_te)   [{time.time() - t0:.0f}s]")
        ablation[label] = {'auc': auc, 'n_cols': n_cols, 'groups': FULL,
                           'use_te': True, 'aug': aug_key}

print(f"\n  ablation wall time: {time.time() - t_abl:.0f}s")

with open(os.path.join(ART, 'ablation.json'), 'w') as f:
    json.dump({'folds': list(ABLATION_FOLDS),
               'use_or': bool(USE_OR),
               'lr_params': {k: str(v) for k, v in LR_PARAMS.items()},
               'results': ablation}, f, indent=2)

# ============================================================
# 7. SUMMARY
# ============================================================
print(f"\n{'=' * 70}")
print("  SUMMARY")
print(f"{'=' * 70}")
print(f"  rows:         {len(df_clean)}  fraud {int(y_clean.sum())} "
      f"({y_clean.mean():.4%})")
print(f"  test:         {len(df_test)}")
print(f"  outlier removal: {'ON' if USE_OR else 'OFF'}")
print(f"  folds:        {N_FOLDS} x StratifiedKFold(seed={SEED})")
print(f"  ablation on:  folds {ABLATION_FOLDS}")
print("\n  Results:")
for label, r in ablation.items():
    print(f"    {label:<20} {r['auc']:.5f}  cols={r['n_cols']}")
print("""
  These numbers are now on the honest row set -- they should read close to
  the leaderboard, roughly 0.0036 lower than the old filtered numbers.

  What to look at:
    - 6_te vs 5_counts  -> value of the target encoding
    - any rung below the one before it is dead weight

  Next: exp_011 through exp_016, unchanged. They read meta.json for the
  column groups and folds.npy for the splits, so nothing needs editing.
""")
print("=" * 70)
