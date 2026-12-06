# experiments/exp_026_build_and_stack.py
"""
exp026 -- rebuild every stack member with tuned params (optionally pseudo-
labelled), then stack, then search every member subset.

Three levels of caching, so nothing is ever recomputed:

  1. Per fold, per model -- data/processed/v2/ckpt/fold<k>_<model>_<mode>_*.npy
     Written the instant that fold finishes. A crash at fold 3 resumes at 3.
  2. Per model -- oof_<model>_<mode>_tuned.npy
     Assembled from the fold checkpoints once all 5 exist.
  3. The stack -- recomputed from the member files (it takes ~2 min).

Subset search: every combination of SEARCH_SIZES members is scored with
SEARCH_STACKER. The search computes OOF only (no test prediction), which is
~2.5x faster; test predictions are only produced for the winner at each size.

Writes:
    data/processed/v2/ckpt/fold<k>_<model>_<mode>_{va,te}.npy + .json
    data/processed/v2/oof_<model>_<mode>_tuned.npy   (+ test, foldauc)
    submissions/exp026_stack_<mode>_<stacker>_all.csv
    submissions/exp026_stack_<mode>_<stacker>_n{k}.csv   (per searched size)
    data/processed/v2/exp026_report.json
"""

import os
import sys
import json
import time
import gc
from itertools import combinations

import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier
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
CKPT_DIR = os.path.join(ART, 'ckpt')
SUB_DIR = os.path.join(BASE_DIR, 'submissions')
TEST_CSV = os.path.join(BASE_DIR, 'data', 'raw', 'test.csv')
PARAMS_PATH = os.path.join(ART, 'tuned_params.json')
os.makedirs(SUB_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

EXP = 'exp026'

DATA_MODE = 'pseudo'          # 'raw' | 'pseudo'
PSEUDO_MODE = 'both'   # 'pos_only' | 'both'  (only when DATA_MODE='pseudo')
STACKER = 'lr'           # 'lr' | 'lgbm'  -- used for the final submissions
FORCE_BUILD = True

# ---- subset search ----
SEARCH = True
SEARCH_SIZES = [5, 6]   # int or list; capped at the member count
SEARCH_STACKER = 'lr'               # 'lr' searches fast; 'lgbm' is ~5x slower
SEARCH_WRITE_SUBS = True            # write one csv per searched size

TOP_FRAC = 0.01
BOT_FRAC = 0.01

MODELS = ['lr', 'spline', 'lgbm', 'glmboost_lr', 'glmboost_spline',
          'catboost']

ORIG = {
    'lr': 'lr_raw',
    'spline': 'spline_raw',
    'lgbm': 'lgbm_raw',
    'glmboost_lr': 'glmboost_raw_lr',
    'glmboost_spline': 'glmboost_raw_spline',
    'catboost': 'catboost_raw',
}

DESIGN_GROUPS = ['base', 'temporal', 'interactions', 'log', 'digits', 'counts']
TE_MS = (5, 20, 100)
SEED = 42

SPLINE_CANDIDATES = [
    'amount_usd', 'account_balance_usd', 'hours_since_last_txn',
    'velocity_score', 'distance_from_home_km',
    'merchant_risk_score', 'customer_age', 'card_age_months',
]
SPLINE_MIN_UNIQUE = 50
SPLINE_KWARGS = dict(n_knots=8, degree=3, knots='quantile',
                     extrapolation='linear', include_bias=False)

EXPECTED_SPLINE_COLS = 332

LR_C_FIXED = 0.1
LOGIT_CLIP = 1e-6

DEFAULTS = {
    'lr': {'C': 0.1},
    'spline': {'C': 0.1},
    'lgbm': {'n_estimators': 1000, 'learning_rate': 0.05,
             'min_child_samples': 50, 'subsample': 0.9,
             'colsample_bytree': 0.9, 'reg_lambda': 0.0,
             'cat_smooth': 10.0, 'min_data_per_group': 100},
    'glmboost': {'n_estimators': 1000, 'learning_rate': 0.05,
                 'min_child_samples': 50, 'subsample': 0.9,
                 'colsample_bytree': 0.9, 'reg_lambda': 0.0},
    'catboost': {'iterations': 1000, 'learning_rate': 0.05,
                 'l2_leaf_reg': 3.0, 'rsm': 0.9},
}

LGBM_PINNED = dict(num_leaves=4, max_depth=3, subsample_freq=1,
                   random_state=SEED, verbose=-1)
CB_PINNED = dict(depth=3, bootstrap_type='Bernoulli', subsample=0.9,
                 loss_function='Logloss', thread_count=-1)

LR_STACK_PARAMS = dict(C=1.0, class_weight='balanced', solver='lbfgs',
                       max_iter=1000, tol=1e-4, random_state=42)
LGBM_STACK_PARAMS = dict(num_leaves=4, max_depth=2, n_estimators=200,
                         learning_rate=0.05, min_child_samples=20000,
                         subsample=0.8, subsample_freq=1,
                         colsample_bytree=0.8, reg_lambda=1.0,
                         random_state=42, verbose=-1)

assert DATA_MODE in ('raw', 'pseudo')
assert STACKER in ('lr', 'lgbm')
assert SEARCH_STACKER in ('lr', 'lgbm')
if DATA_MODE == 'pseudo':
    assert PSEUDO_MODE in ('pos_only', 'both')

if isinstance(SEARCH_SIZES, int):
    SEARCH_SIZES = [SEARCH_SIZES]


def short(m):
    return m.replace('_raw', '')


def to_logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), LOGIT_CLIP, 1.0 - LOGIT_CLIP)
    return np.log(p / (1.0 - p))


def take_rows(X, idx):
    return X.iloc[idx] if hasattr(X, 'iloc') else X[idx]


def stack_rows(A, B):
    if hasattr(A, 'iloc'):
        return pd.concat([A, B], axis=0, ignore_index=True)
    return np.vstack([A, B])


# ============================================================
# 1. LOAD
# ============================================================
print("=" * 78)
print(f"  {EXP} -- BUILD + STACK   (DATA_MODE={DATA_MODE}, STACKER={STACKER})")
print("=" * 78)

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
n_folds = len(folds)
n_pos = int(TOP_FRAC * n_test)
n_neg = int(BOT_FRAC * n_test)

SPLINE_COLS = [c for c in SPLINE_CANDIDATES
               if c in df_clean.columns
               and df_clean[c].nunique() >= SPLINE_MIN_UNIQUE]

print(f"  clean: {df_clean.shape}   test: {df_test.shape}")
print(f"  folds: {n_folds}   spline cols: {len(SPLINE_COLS)}")

assert len(df_clean) == len(y), "fe_train and y_clean disagree"
assert len(df_test) == len(test_ids), "fe_test and test.csv disagree"

if os.path.exists(PARAMS_PATH):
    with open(PARAMS_PATH) as f:
        tuned = json.load(f)
    print(f"  tuned params: {list(tuned.keys())}")
else:
    tuned = {}
    print("  tuned params NOT found -- using defaults")


def get_params(key):
    if key in tuned:
        return {k: v for k, v in tuned[key].items() if not k.startswith('_')}
    return dict(DEFAULTS[key])


# ============================================================
# 2. CACHE / CHECKPOINT PLANNING
# ============================================================
def paths_for(m):
    return (os.path.join(ART, f'oof_{m}_{DATA_MODE}_tuned.npy'),
            os.path.join(ART, f'test_{m}_{DATA_MODE}_tuned.npy'),
            os.path.join(ART, f'foldauc_{m}_{DATA_MODE}_tuned.npy'))


def ckpt_paths(k, m):
    base = os.path.join(CKPT_DIR, f'fold{k}_{m}_{DATA_MODE}')
    return base + '_va.npy', base + '_te.npy', base + '.json'


def fold_done(k, m):
    pv, pt, pj = ckpt_paths(k, m)
    return os.path.exists(pv) and os.path.exists(pt) and os.path.exists(pj)


print("\n  plan:")
build_plan = {}
for m in MODELS:
    po, pt, _ = paths_for(m)
    if not FORCE_BUILD and os.path.exists(po) and os.path.exists(pt):
        print(f"    {m:<18} cached (member files)")
        continue

    missing = [k for k in range(n_folds)
               if FORCE_BUILD or not fold_done(k, m)]
    build_plan[m] = missing
    if missing:
        print(f"    {m:<18} folds to run: {missing}")
    else:
        print(f"    {m:<18} all folds cached -- assemble only")

if not build_plan:
    print("\n  nothing to build -- going straight to the stack.")

# ============================================================
# 3. FOLD-INDEPENDENT DESIGN
# ============================================================
cat_all = pd.concat([df_clean[CAT], df_test[CAT]], axis=0, ignore_index=True)
oh_all = pd.get_dummies(cat_all.astype('category'), dtype=np.int8)

Xb_all = pd.concat([df_clean[NUM_COLS].reset_index(drop=True),
                    oh_all.iloc[:n_clean].reset_index(drop=True)],
                   axis=1).to_numpy(dtype=np.float32)
Xb_test = pd.concat([df_test[NUM_COLS].reset_index(drop=True),
                     oh_all.iloc[n_clean:].reset_index(drop=True)],
                    axis=1).to_numpy(dtype=np.float32)

SP_CLEAN = df_clean[SPLINE_COLS].to_numpy(dtype=np.float64)
SP_TEST = df_test[SPLINE_COLS].to_numpy(dtype=np.float64)

CAT_CATEGORIES = {c: pd.concat([df_clean[c], df_test[c]], ignore_index=True)
                  .astype('category').cat.categories for c in CAT}

print(f"\n  Xb_all: {Xb_all.shape}   Xb_test: {Xb_test.shape}")

del oh_all, cat_all
gc.collect()

# ============================================================
# 4. MODEL RUNNERS
# ============================================================
def lgbm_kwargs(params):
    return {**LGBM_PINNED, **params}


def select_pseudo(p_te):
    order = np.argsort(-p_te)
    idx_pos = order[:n_pos]
    if PSEUDO_MODE == 'pos_only':
        return idx_pos, np.ones(len(idx_pos), dtype=np.int8)
    idx_neg = order[-n_neg:]
    return (np.concatenate([idx_pos, idx_neg]),
            np.concatenate([np.ones(len(idx_pos), dtype=np.int8),
                            np.zeros(len(idx_neg), dtype=np.int8)]))


def run_plain(model, X_tr, y_tr, X_va, X_te, params, pseudo):
    if model in ('lr', 'spline'):
        def fit_pred(A, b, preds):
            sc = StandardScaler()
            B = sc.fit_transform(A)
            m = LogisticRegression(class_weight='balanced', solver='lbfgs',
                                   max_iter=500, tol=1e-4, random_state=SEED,
                                   **params)
            m.fit(B, b)
            return [m.predict_proba(sc.transform(P))[:, 1] for P in preds]

    elif model == 'lgbm':
        def fit_pred(A, b, preds):
            pw = float((b == 0).sum()) / max(float((b == 1).sum()), 1.0)
            m = lgb.LGBMClassifier(scale_pos_weight=pw, **lgbm_kwargs(params))
            m.fit(A, b)
            return [m.predict_proba(P)[:, 1] for P in preds]

    elif model == 'catboost':
        def fit_pred(A, b, preds):
            m = CatBoostClassifier(cat_features=CAT, verbose=0,
                                   random_seed=SEED,
                                   **{**CB_PINNED, **params})
            m.fit(A, b)
            return [m.predict_proba(P)[:, 1] for P in preds]
    else:
        raise ValueError(model)

    p_va, p_te = fit_pred(X_tr, y_tr, [X_va, X_te])
    n_used = 0

    if pseudo:
        aug_idx, aug_y = select_pseudo(p_te)
        X_aug = stack_rows(X_tr, take_rows(X_te, aug_idx))
        y_aug = np.concatenate([y_tr, aug_y])
        p_va, p_te = fit_pred(X_aug, y_aug, [X_va, X_te])
        n_used = len(aug_idx)

    return p_va, p_te, n_used


def run_glmboost(model, X_tr, y_tr, X_va, X_te, params, pseudo):
    sc = StandardScaler()
    A = sc.fit_transform(X_tr)
    lr = LogisticRegression(C=LR_C_FIXED, class_weight='balanced',
                            solver='lbfgs', max_iter=500, tol=1e-4,
                            random_state=SEED)
    lr.fit(A, y_tr)

    base_tr = lr.decision_function(A)
    base_va = lr.decision_function(sc.transform(X_va))
    base_te = lr.decision_function(sc.transform(X_te))

    b = lgb.LGBMClassifier(**lgbm_kwargs(params))
    b.fit(X_tr, y_tr, init_score=base_tr)
    p_va = expit(base_va + b.booster_.predict(X_va, raw_score=True))
    p_te = expit(base_te + b.booster_.predict(X_te, raw_score=True))
    n_used = 0

    if pseudo:
        aug_idx, aug_y = select_pseudo(p_te)
        X_aug = np.vstack([X_tr, X_te[aug_idx]])
        y_aug = np.concatenate([y_tr, aug_y])
        init_aug = np.concatenate([base_tr, base_te[aug_idx]])

        b2 = lgb.LGBMClassifier(**lgbm_kwargs(params))
        b2.fit(X_aug, y_aug, init_score=init_aug)
        p_va = expit(base_va + b2.booster_.predict(X_va, raw_score=True))
        p_te = expit(base_te + b2.booster_.predict(X_te, raw_score=True))
        n_used = len(aug_idx)

    return p_va, p_te, n_used


# ============================================================
# 5. BUILD  (one fold at a time, checkpointed immediately)
# ============================================================
t_build = time.time()

for k, (tr, va) in enumerate(folds):
    active = [m for m in build_plan if k in build_plan[m]]
    if not active:
        print(f"\n  fold {k}: nothing to run (all cached)")
        continue

    t_fold = time.time()
    y_tr = y[tr]
    print(f"\n{'=' * 78}")
    print(f"  fold {k}: train={len(tr)}  valid={len(va)}   models={active}")
    print(f"{'=' * 78}")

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

    need_spline = any(m in ('spline', 'glmboost_spline') for m in active)
    S_tr = S_va = S_te = None
    if need_spline:
        spl = SplineTransformer(**SPLINE_KWARGS)
        spl.fit(SP_CLEAN[tr])
        S_tr = spl.transform(SP_CLEAN[tr]).astype(np.float32)
        S_va = spl.transform(SP_CLEAN[va]).astype(np.float32)
        S_te = spl.transform(SP_TEST).astype(np.float32)
        del spl
        gc.collect()

        if k == 0:
            w = Xb_all.shape[1] + S_tr.shape[1] + te_tr.shape[1]
            print(f"  spline design width: {w} "
                  f"(base {Xb_all.shape[1]} + spline {S_tr.shape[1]} "
                  f"+ te {te_tr.shape[1]})")
            if w != EXPECTED_SPLINE_COLS:
                raise ValueError(
                    f"spline design is {w} columns but exp_021/exp_023 "
                    f"used {EXPECTED_SPLINE_COLS}. SPLINE_KWARGS "
                    f"({SPLINE_KWARGS}) does not match exp_012."
                )

    TE_COLS = [f'te_{i}' for i in range(te_tr.shape[1])]

    def native_frame(df, te_arr, cats_as_str, idx=None):
        src = df if idx is None else df.iloc[idx]
        b = src[NUM_COLS + CAT].reset_index(drop=True).copy()
        for c in CAT:
            if cats_as_str:
                b[c] = b[c].astype(str)
            else:
                b[c] = pd.Categorical(b[c], categories=CAT_CATEGORIES[c])
        return pd.concat([b, pd.DataFrame(te_arr, columns=TE_COLS)], axis=1)

    for m in active:
        t0 = time.time()

        if m == 'lr':
            Xt = np.hstack([Xb_all[tr], te_tr])
            Xv = np.hstack([Xb_all[va], te_va])
            Xs = np.hstack([Xb_test, te_te])
            params = get_params('lr')
        elif m == 'spline':
            Xt = np.hstack([Xb_all[tr], S_tr, te_tr])
            Xv = np.hstack([Xb_all[va], S_va, te_va])
            Xs = np.hstack([Xb_test, S_te, te_te])
            params = get_params('spline')
        elif m == 'lgbm':
            Xt = native_frame(df_clean, te_tr, False, idx=tr)
            Xv = native_frame(df_clean, te_va, False, idx=va)
            Xs = native_frame(df_test, te_te, False)
            params = get_params('lgbm')
        elif m == 'glmboost_lr':
            Xt = np.hstack([Xb_all[tr], te_tr])
            Xv = np.hstack([Xb_all[va], te_va])
            Xs = np.hstack([Xb_test, te_te])
            params = get_params('glmboost')
        elif m == 'glmboost_spline':
            Xt = np.hstack([Xb_all[tr], S_tr, te_tr])
            Xv = np.hstack([Xb_all[va], S_va, te_va])
            Xs = np.hstack([Xb_test, S_te, te_te])
            params = get_params('glmboost')
        elif m == 'catboost':
            Xt = native_frame(df_clean, te_tr, True, idx=tr)
            Xv = native_frame(df_clean, te_va, True, idx=va)
            Xs = native_frame(df_test, te_te, True)
            params = get_params('catboost')
        else:
            raise ValueError(m)

        pseudo = (DATA_MODE == 'pseudo')

        if m.startswith('glmboost'):
            p_va, p_te, n_used = run_glmboost(
                m, Xt, y_tr, Xv, Xs, params, pseudo)
        else:
            p_va, p_te, n_used = run_plain(
                m, Xt, y_tr, Xv, Xs, params, pseudo)

        auc = float(roc_auc_score(y[va], p_va))

        pv, pt, pj = ckpt_paths(k, m)
        np.save(pv, p_va.astype(np.float32))
        np.save(pt, p_te.astype(np.float32))
        with open(pj, 'w') as f:
            json.dump({'auc': auc, 'n_pseudo': int(n_used),
                       'n_val': int(len(va)), 'n_test': int(n_test)}, f)

        print(f"  {m:<18} AUC={auc:.5f}  cols={Xt.shape[1]:>4}  "
              f"pseudo={n_used:<5} [{time.time() - t0:.0f}s]  -> ckpt")

        del Xt, Xv, Xs, p_va, p_te
        gc.collect()

    del te_tr, te_va, te_te
    if need_spline:
        del S_tr, S_va, S_te
    gc.collect()

    print(f"  fold {k} total: {time.time() - t_fold:.0f}s")

if build_plan:
    print(f"\n  build time: {time.time() - t_build:.0f}s")

# ============================================================
# 6. ASSEMBLE MEMBER FILES FROM CHECKPOINTS
# ============================================================
print(f"\n{'=' * 78}")
print("  ASSEMBLE MEMBERS")
print(f"{'=' * 78}")

for m in build_plan:
    oof = np.zeros(n_clean, dtype=np.float32)
    test = np.zeros(n_test, dtype=np.float64)
    fa = []
    complete = True

    for k, (tr, va) in enumerate(folds):
        pv, pt, pj = ckpt_paths(k, m)
        if not (os.path.exists(pv) and os.path.exists(pt)
                and os.path.exists(pj)):
            print(f"  {m:<18} INCOMPLETE -- fold {k} missing, skipping")
            complete = False
            break
        oof[va] = np.load(pv)
        test += np.load(pt) / n_folds
        with open(pj) as f:
            fa.append(json.load(f)['auc'])

    if not complete:
        continue

    po, pt_path, pf = paths_for(m)
    np.save(po, oof)
    np.save(pt_path, test.astype(np.float32))
    np.save(pf, np.array(fa))

    print(f"  {m:<18} OOF={roc_auc_score(y, oof):.5f}  "
          f"folds={np.round(fa, 5)}  saved")

# ============================================================
# 7. COMPARISON vs UNTUNED
# ============================================================
print(f"\n{'=' * 78}")
print("  TUNED vs UNTUNED  (folds 1-4 only -- fold 0 trained the search)")
print(f"{'=' * 78}")
print(f"  {'model':<18}{'orig f1-4':>11}{'tuned f1-4':>12}{'delta':>10}"
      f"{'folds':>8}")

comparison = {}
for m in MODELS:
    po, pt, pf = paths_for(m)
    if not os.path.exists(pf):
        continue

    new_fa = np.load(pf)
    old_pf = os.path.join(ART, f'foldauc_{ORIG[m]}.npy')
    if not os.path.exists(old_pf):
        print(f"  {m:<18} (no baseline foldauc)")
        continue

    old_fa = np.load(old_pf)
    o = float(old_fa[1:].mean())
    n = float(new_fa[1:].mean())
    n_better = int((new_fa[1:] > old_fa[1:]).sum())

    print(f"  {m:<18}{o:>11.5f}{n:>12.5f}{n - o:>+10.5f}{n_better:>6}/4")

    comparison[m] = {'orig_f1_4': o, 'tuned_f1_4': n,
                     'delta': n - o, 'folds_better': n_better}

# ============================================================
# 8. STACK MATRIX
# ============================================================
print(f"\n{'=' * 78}")
print("  STACK")
print(f"{'=' * 78}")

MEMBERS = [(m, paths_for(m)[0], paths_for(m)[1]) for m in MODELS]
MEMBERS.append(('tabpfn', os.path.join(ART, 'oof_tabpfn_raw.npy'),
                os.path.join(ART, 'test_tabpfn_raw.npy')))

oof_logits, test_logits, names = [], [], []
for name, po, pt in MEMBERS:
    if os.path.exists(po) and os.path.exists(pt):
        oof_logits.append(to_logit(np.load(po)))
        test_logits.append(to_logit(np.load(pt)))
        names.append(name)
    else:
        print(f"  SKIP {name}: missing predictions")

if len(names) < 2:
    raise RuntimeError("need at least 2 members to stack")

print(f"  members ({len(names)}): {names}")

X_STACK = np.column_stack(oof_logits)
XT_STACK = np.column_stack(test_logits)


def make_stacker(kind):
    return (LogisticRegression(**LR_STACK_PARAMS) if kind == 'lr'
            else lgb.LGBMClassifier(**LGBM_STACK_PARAMS))


def run_stack(cols, kind, want_test=True):
    """cols = column indices into X_STACK. want_test=False skips the 300k
    prediction, which is the expensive part -- used for the search."""
    X = X_STACK[:, cols]
    XT = XT_STACK[:, cols] if want_test else None

    oof = np.zeros(n_clean, dtype=np.float64)
    tp = np.zeros(n_test, dtype=np.float64) if want_test else None
    fa, coefs = [], []

    for tr, va in folds:
        sc = StandardScaler()
        A = sc.fit_transform(X[tr])
        B = sc.transform(X[va])

        st = make_stacker(kind)
        st.fit(A, y[tr])
        oof[va] = st.predict_proba(B)[:, 1]

        if want_test:
            tp += st.predict_proba(sc.transform(XT))[:, 1] / n_folds
        if kind == 'lr':
            coefs.append(st.coef_.ravel())

        fa.append(float(roc_auc_score(y[va], oof[va])))

    return (float(roc_auc_score(y, oof)), np.array(fa), oof, tp,
            np.mean(coefs, axis=0) if coefs else None)


# ---- full stack, both stackers ----
all_cols = list(range(len(names)))
full_results = {}
for kind in ['lr', 'lgbm']:
    t0 = time.time()
    auc, fa, oof_s, tp_s, coef = run_stack(all_cols, kind)
    full_results[kind] = {'oof': auc, 'fold_auc': fa.tolist(),
                          'oof_arr': oof_s, 'test_arr': tp_s,
                          'coef': None if coef is None else coef.tolist()}

    print(f"\n  full stack, stacker={kind}  OOF={auc:.5f}  "
          f"[{time.time() - t0:.0f}s]")
    print(f"    folds: {np.round(fa, 5)}")
    if coef is not None:
        print("    coef:  " + "  ".join(
            f"{short(n)}={c:+.3f}" for n, c in zip(names, coef)))
        if np.any(coef < 0):
            print("    (has a negative weight)")

# ============================================================
# 9. SUBSET SEARCH
# ============================================================
search_results = {}

if SEARCH:
    sizes = sorted({min(s, len(names)) for s in SEARCH_SIZES})
    total = sum(len(list(combinations(range(len(names)), s))) for s in sizes)

    print(f"\n{'=' * 78}")
    print(f"  SUBSET SEARCH  ({total} subsets, sizes {sizes}, "
          f"stacker={SEARCH_STACKER})")
    print(f"{'=' * 78}")

    t0 = time.time()
    rows = []

    for size in sizes:
        t_size = time.time()
        for combo in combinations(range(len(names)), size):
            auc, fa, _, _, coef = run_stack(list(combo), SEARCH_STACKER,
                                            want_test=False)
            rows.append({
                'cols': list(combo),
                'members': [names[i] for i in combo],
                'size': size,
                'oof': auc,
                'fold_auc': fa.tolist(),
                'coef': None if coef is None else coef.tolist(),
                'all_positive': (None if coef is None
                                 else bool(np.all(coef > 0))),
            })
        print(f"  size {size}: {len(list(combinations(range(len(names)), size)))}"
              f" subsets  [{time.time() - t_size:.0f}s]")

    print(f"  searched {len(rows)} subsets in {time.time() - t0:.0f}s")

    # ---- best of each size ----
    print(f"\n  {'=' * 74}")
    print("  BEST OF EACH SIZE")
    print(f"  {'=' * 74}")
    print(f"  {'n':<4}{'OOF':>10}{'vs full':>10}{'coef+':>8}  members")
    print(f"  {'-' * 72}")

    full_oof = full_results[SEARCH_STACKER]['oof']

    for size in sizes:
        at_size = [r for r in rows if r['size'] == size]
        best = max(at_size, key=lambda r: r['oof'])
        search_results[size] = best

        cpos = ('  yes' if best['all_positive'] else '   NO'
                if best['all_positive'] is not None else '   --')
        print(f"  {size:<4}{best['oof']:>10.5f}"
              f"{best['oof'] - full_oof:>+10.5f}{cpos:>8}  "
              f"{', '.join(short(m) for m in best['members'])}")

    # ---- top 10 overall ----
    print(f"\n  {'=' * 74}")
    print("  TOP 10 OVERALL")
    print(f"  {'=' * 74}")
    print(f"  {'n':<4}{'OOF':>10}{'coef+':>8}  members")
    for r in sorted(rows, key=lambda x: -x['oof'])[:10]:
        cpos = ('  yes' if r['all_positive'] else '   NO'
                if r['all_positive'] is not None else '   --')
        print(f"  {r['size']:<4}{r['oof']:>10.5f}{cpos:>8}  "
              f"{', '.join(short(m) for m in r['members'])}")

# ============================================================
# 10. SAVE SUBMISSIONS
# ============================================================
print(f"\n{'=' * 78}")
print("  SAVE")
print(f"{'=' * 78}")

# ---- full stack ----
chosen = full_results[STACKER]
sub_path = os.path.join(SUB_DIR,
                        f'{EXP}_stack_{DATA_MODE}_{STACKER}_all.csv')
pd.DataFrame({'id': test_ids, 'is_fraud': chosen['test_arr']}).to_csv(
    sub_path, index=False)

np.save(os.path.join(ART, f'oof_stack_{DATA_MODE}_{STACKER}_all.npy'),
        chosen['oof_arr'].astype(np.float32))
np.save(os.path.join(ART, f'test_stack_{DATA_MODE}_{STACKER}_all.npy'),
        chosen['test_arr'].astype(np.float32))

print(f"  all ({len(names)} members)  OOF={chosen['oof']:.5f}")
print(f"    {sub_path}")

# ---- one per searched size ----
if SEARCH and SEARCH_WRITE_SUBS:
    print()
    for size, best in sorted(search_results.items()):
        cols = best['cols']
        auc, fa, oof_s, tp_s, coef = run_stack(cols, STACKER, want_test=True)

        sub = os.path.join(
            SUB_DIR, f'{EXP}_stack_{DATA_MODE}_{STACKER}_n{size}.csv')
        pd.DataFrame({'id': test_ids, 'is_fraud': tp_s}).to_csv(
            sub, index=False)

        np.save(os.path.join(
            ART, f'oof_stack_{DATA_MODE}_{STACKER}_n{size}.npy'),
            oof_s.astype(np.float32))
        np.save(os.path.join(
            ART, f'test_stack_{DATA_MODE}_{STACKER}_n{size}.npy'),
            tp_s.astype(np.float32))

        print(f"  n={size}  OOF={auc:.5f}  "
              f"{[short(m) for m in best['members']]}")
        print(f"    {sub}")

# ============================================================
# 11. REPORT
# ============================================================
with open(os.path.join(ART, 'exp026_report.json'), 'w') as f:
    json.dump({
        'data_mode': DATA_MODE, 'pseudo_mode': PSEUDO_MODE,
        'members': names,
        'comparison': comparison,
        'full_stack': {k: {'oof': v['oof'], 'fold_auc': v['fold_auc'],
                           'coef': v['coef']}
                       for k, v in full_results.items()},
        'search': {
            'sizes': sorted(search_results.keys()),
            'stacker': SEARCH_STACKER,
            'best_per_size': {
                str(s): {'members': r['members'], 'oof': r['oof'],
                         'fold_auc': r['fold_auc'], 'coef': r['coef']}
                for s, r in search_results.items()},
            'all': [{k: v for k, v in r.items() if k != 'fold_auc'}
                    for r in sorted(rows, key=lambda x: -x['oof'])]
            if SEARCH else [],
        },
    }, f, indent=2)

print(f"\n  exp026_report.json")
print("=" * 78)
