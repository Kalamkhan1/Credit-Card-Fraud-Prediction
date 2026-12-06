# experiments/exp_025_tune.py
"""
exp025 -- Optuna tuning for each stack member, on fold 0.

Tuning split: fold 0's own train/val, i.e. train on folds 1-4, validate on
fold 0. Fold 0 is therefore excluded from every later comparison of tuned vs
untuned members.

Idempotent: results accumulate in tuned_params.json. A model already present
is skipped unless FORCE=True, so you can run one model per invocation.

Pinned, not searched:
    LGBM     num_leaves=4, max_depth=3, subsample_freq=1
    CatBoost depth=3

glmboost_raw_lr reuses the 'glmboost' entry -- its stack weight is ~0.03.
tabpfn_raw is not tuned; its .npy files are reused unchanged.

Requires src/tuning.py with OptunaTuner._prep preserving DataFrames
(native categoricals need their dtypes), and an _evaluate that takes 1-D
probabilities -- which is what the wrappers below return.

Writes:
    data/processed/v2/tuned_params.json
    src/plots/OptunaTuner_<model>.png
"""

import os
import sys
import json
import time
import gc

import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.preprocessing import MEstimateTargetEncoder
from src.tuning import OptunaTuner

# ============================================================
# CONFIG
# ============================================================
BASE_DIR = os.path.join(os.path.dirname(__file__), '..')
ART = os.path.join(BASE_DIR, 'data', 'processed', 'v2')
PLOT_DIR = os.path.join(BASE_DIR, 'src', 'plots')
PARAMS_PATH = os.path.join(ART, 'tuned_params.json')

EXP = 'exp025'

MODELS = ['lr', 'spline', 'lgbm', 'glmboost', 'catboost']
FORCE = False           # True re-tunes everything, ignoring cached results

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

# exp_021 and exp_023 both printed cols=332 for the spline design.
# 110 base + 159 TE + N splines = 332  ->  N = 63  ->  9 splines per column.
# n_knots=8, degree=3 gives 8+3-1 = 10 per column = 70, i.e. 339 total.
# The assert below catches the mismatch instead of silently tuning a
# different model. Set SPLINE_KWARGS to whatever exp_012 actually uses.
EXPECTED_SPLINE_COLS = 332

LR_C_FIXED = 0.1        # the base LR inside glmboost is not tuned

# ============================================================
# 1. LOAD
# ============================================================
print("=" * 76)
print(f"  {EXP} -- OPTUNA TUNING  (models={MODELS}, FORCE={FORCE})")
print("=" * 76)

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
y = np.load(os.path.join(ART, 'y_clean.npy')).astype(np.int8)
folds = np.load(os.path.join(ART, 'folds.npy'), allow_pickle=True)

SPLINE_COLS = [c for c in SPLINE_CANDIDATES
               if c in df_clean.columns
               and df_clean[c].nunique() >= SPLINE_MIN_UNIQUE]

print(f"  clean: {df_clean.shape}")
print(f"  folds: {len(folds)}")
print(f"  spline cols ({len(SPLINE_COLS)}): {SPLINE_COLS}")

# ---- cached results ----
if os.path.exists(PARAMS_PATH):
    with open(PARAMS_PATH) as f:
        tuned = json.load(f)
    print(f"  cached: {list(tuned.keys())}")
else:
    tuned = {}
    print("  cached: none")

todo = [m for m in MODELS if FORCE or m not in tuned]
if not todo:
    print("\n  nothing to do -- every model is already tuned.")
    print(f"  set FORCE=True to re-tune, or delete {PARAMS_PATH}")
    sys.exit(0)

print(f"  to tune: {todo}")

# ============================================================
# 2. TUNING SPLIT -- fold 0
# ============================================================
tr, va = folds[0]
print(f"\n  tuning split: train={len(tr)}  val={len(va)}  (fold 0 held out)")
print(f"  train fraud={int(y[tr].sum())} ({y[tr].mean():.4%})  "
      f"val fraud={int(y[va].sum())} ({y[va].mean():.4%})")

# ---- target encoding, fit on the tuning training rows ----
t0 = time.time()
enc = MEstimateTargetEncoder(ms=TE_MS, n_inner=5, seed=SEED)
te_tr = enc.fit_transform(
    df_clean.iloc[tr][KEY_COLS].reset_index(drop=True), y[tr]
).to_numpy(dtype=np.float32)
te_va = enc.transform(
    df_clean.iloc[va][KEY_COLS].reset_index(drop=True)
).to_numpy(dtype=np.float32)
del enc
gc.collect()
print(f"  TE: {te_tr.shape}  [{time.time() - t0:.0f}s]")

# ---- one-hot base block ----
cat_all = df_clean[CAT].astype('category')
oh_all = pd.get_dummies(cat_all, dtype=np.int8)
Xb_all = pd.concat([df_clean[NUM_COLS].reset_index(drop=True),
                    oh_all.reset_index(drop=True)], axis=1) \
           .to_numpy(dtype=np.float32)
Xb_tr, Xb_va = Xb_all[tr], Xb_all[va]
print(f"  one-hot base: {Xb_tr.shape}")

del oh_all, cat_all
gc.collect()

# ---- spline block ----
spl = SplineTransformer(**SPLINE_KWARGS)
spl.fit(df_clean.iloc[tr][SPLINE_COLS].to_numpy(dtype=np.float64))
S_tr = spl.transform(
    df_clean.iloc[tr][SPLINE_COLS].to_numpy(dtype=np.float64)
).astype(np.float32)
S_va = spl.transform(
    df_clean.iloc[va][SPLINE_COLS].to_numpy(dtype=np.float64)
).astype(np.float32)
del spl
gc.collect()
print(f"  spline block: {S_tr.shape}")

n_spline_design = Xb_tr.shape[1] + S_tr.shape[1] + te_tr.shape[1]
print(f"  spline design width: {n_spline_design}  "
      f"(base {Xb_tr.shape[1]} + spline {S_tr.shape[1]} + te {te_tr.shape[1]})")
if 'spline' in todo and n_spline_design != EXPECTED_SPLINE_COLS:
    raise ValueError(
        f"spline design is {n_spline_design} columns but exp_021/exp_023 "
        f"used {EXPECTED_SPLINE_COLS}. SPLINE_KWARGS does not match "
        f"exp_012. Fix SPLINE_KWARGS (currently {SPLINE_KWARGS}) before "
        f"tuning, otherwise the tuned model is not the one you measured."
    )

# ---- categorical dtypes taken from the FULL frame, so every subset agrees ----
CAT_CATEGORIES = {c: df_clean[c].astype('category').cat.categories
                  for c in CAT}

TE_COLS = [f'te_{i}' for i in range(te_tr.shape[1])]


def native_frame(idx, te_arr, cats_as_str):
    base = df_clean.iloc[idx][NUM_COLS + CAT].reset_index(drop=True).copy()
    for c in CAT:
        if cats_as_str:
            base[c] = base[c].astype(str)
        else:
            base[c] = pd.Categorical(base[c], categories=CAT_CATEGORIES[c])
    te = pd.DataFrame(te_arr, columns=TE_COLS)
    return pd.concat([base, te], axis=1)


# frames built lazily -- only for models that are actually being tuned
FRAMES = {}
if 'lgbm' in todo:
    print("  building native-categorical frames (lgbm)...")
    FRAMES['lgbm'] = (native_frame(tr, te_tr, False),
                      native_frame(va, te_va, False))
if 'catboost' in todo:
    print("  building native-categorical frames (catboost)...")
    FRAMES['catboost'] = (native_frame(tr, te_tr, True),
                          native_frame(va, te_va, True))

# ============================================================
# 3. MODEL WRAPPERS
#     predict_proba returns 1-D probabilities -- the tuner calls
#     roc_auc_score(y_val, scores), which rejects (n, 2).
# ============================================================
class LRWrapper:
    """StandardScaler -> LogisticRegression. Design already has splines/TE."""

    def __init__(self, params):
        self.params = params

    def fit(self, X, y):
        self.sc = StandardScaler()
        A = self.sc.fit_transform(X)
        self.m = LogisticRegression(class_weight='balanced', solver='lbfgs',
                                    max_iter=500, tol=1e-4, random_state=SEED,
                                    **self.params)
        self.m.fit(A, y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(self.sc.transform(X))[:, 1]


class LGBMWrapper:
    """4-leaf LGBM on numeric + native categoricals + TE."""

    def __init__(self, params):
        self.params = params

    def fit(self, X, y):
        if not hasattr(X, 'iloc'):
            raise TypeError(
                "LGBMWrapper needs a DataFrame (native categoricals). "
                "Check that OptunaTuner._prep does not call np.asarray."
            )
        pw = float((y == 0).sum()) / max(float((y == 1).sum()), 1.0)
        self.m = lgb.LGBMClassifier(scale_pos_weight=pw, **self.params)
        self.m.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)[:, 1]


class GLMBoostWrapper:
    """LR base on the full design, then a 4-leaf LGBM on the residual."""

    def __init__(self, params, lr_C=LR_C_FIXED):
        self.params = params
        self.lr_C = lr_C

    def fit(self, X, y):
        self.sc = StandardScaler()
        A = self.sc.fit_transform(X)
        self.lr = LogisticRegression(C=self.lr_C, class_weight='balanced',
                                     solver='lbfgs', max_iter=500, tol=1e-4,
                                     random_state=SEED)
        self.lr.fit(A, y)
        base = self.lr.decision_function(A)
        self.booster = lgb.LGBMClassifier(**self.params)
        self.booster.fit(X, y, init_score=base)
        return self

    def predict_proba(self, X):
        base = self.lr.decision_function(self.sc.transform(X))
        raw = self.booster.booster_.predict(X, raw_score=True)
        return expit(base + raw)


class CatBoostWrapper:
    def __init__(self, params, cat_cols):
        self.params = params
        self.cat_cols = cat_cols

    def fit(self, X, y):
        if not hasattr(X, 'iloc'):
            raise TypeError(
                "CatBoostWrapper needs a DataFrame (cat_features by name). "
                "Check that OptunaTuner._prep does not call np.asarray."
            )
        self.m = CatBoostClassifier(cat_features=self.cat_cols,
                                    verbose=0, random_seed=SEED,
                                    **self.params)
        self.m.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)[:, 1]


# ============================================================
# 4. SPECS
# ============================================================
def lgbm_suggest(t):
    return {
        'n_estimators':      t.suggest_int('n_estimators', 200, 1500, step=100),
        'learning_rate':     t.suggest_float('learning_rate', 0.01, 0.10, log=True),
        'min_child_samples': t.suggest_int('min_child_samples', 20, 300, log=True),
        'subsample':         t.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree':  t.suggest_float('colsample_bytree', 0.6, 1.0),
        'reg_lambda':        t.suggest_float('reg_lambda', 1e-3, 10.0, log=True),
    }


def lgbm_native_suggest(t):
    p = lgbm_suggest(t)
    p['cat_smooth'] = t.suggest_float('cat_smooth', 1.0, 50.0, log=True)
    p['min_data_per_group'] = t.suggest_int('min_data_per_group', 20, 200)
    return p


LGBM_PINNED = dict(num_leaves=4, max_depth=3, subsample_freq=1,
                   random_state=SEED, verbose=-1)
CB_PINNED = dict(depth=3, bootstrap_type='Bernoulli', subsample=0.9,
                 loss_function='Logloss', thread_count=-1)


def make_lgbm(params):
    return LGBMWrapper({**LGBM_PINNED, **params})


def make_glmboost(params):
    return GLMBoostWrapper({**LGBM_PINNED, **params})


def make_catboost(params):
    return CatBoostWrapper({**CB_PINNED, **params}, cat_cols=CAT)


SPECS = {
    'lr': {
        'X_tr': lambda: np.hstack([Xb_tr, te_tr]),
        'X_va': lambda: np.hstack([Xb_va, te_va]),
        'factory': lambda p: LRWrapper(p),
        'suggest': lambda t: {'C': t.suggest_float('C', 1e-3, 10.0, log=True)},
        'trials': 15, 'timeout': 900,
    },
    'spline': {
        'X_tr': lambda: np.hstack([Xb_tr, S_tr, te_tr]),
        'X_va': lambda: np.hstack([Xb_va, S_va, te_va]),
        'factory': lambda p: LRWrapper(p),
        'suggest': lambda t: {'C': t.suggest_float('C', 1e-3, 10.0, log=True)},
        'trials': 15, 'timeout': 900,
    },
    'lgbm': {
        'X_tr': lambda: FRAMES['lgbm'][0],
        'X_va': lambda: FRAMES['lgbm'][1],
        'factory': make_lgbm,
        'suggest': lgbm_native_suggest,
        'trials': 25, 'timeout': 3600,
    },
    'glmboost': {
        'X_tr': lambda: np.hstack([Xb_tr, S_tr, te_tr]),
        'X_va': lambda: np.hstack([Xb_va, S_va, te_va]),
        'factory': make_glmboost,
        'suggest': lgbm_suggest,
        'trials': 25, 'timeout': 3000,
    },
    'catboost': {
        'X_tr': lambda: FRAMES['catboost'][0],
        'X_va': lambda: FRAMES['catboost'][1],
        'factory': make_catboost,
        'suggest': lambda t: {
            'iterations':    t.suggest_int('iterations', 300, 1500, step=100),
            'learning_rate': t.suggest_float('learning_rate', 0.02, 0.15, log=True),
            'l2_leaf_reg':   t.suggest_float('l2_leaf_reg', 1.0, 30.0, log=True),
            'rsm':           t.suggest_float('rsm', 0.6, 1.0),
        },
        'trials': 20, 'timeout': 3600,
    },
}

# ============================================================
# 5. RUN
# ============================================================
for name in todo:
    spec = SPECS[name]
    t0 = time.time()

    X_t = spec['X_tr']()
    X_v = spec['X_va']()
    print(f"\n  {name}: X={getattr(X_t, 'shape', None)}")

    tuner = OptunaTuner(
        name=name,
        model_factory=spec['factory'],
        suggest_params=spec['suggest'],
        n_trials=spec['trials'],
        seed=SEED,
        plot_dir=PLOT_DIR,
        timeout=spec['timeout'],
        scoring='auc_prob',
    )

    best = tuner.fit(X_t, y[tr], X_v, y[va])

    tuned[name] = {**best,
                   '_score': (float(tuner.best_score)
                              if tuner.best_score is not None else None),
                   '_n_trials': int(spec['trials']),
                   '_elapsed_s': round(time.time() - t0, 1)}

    with open(PARAMS_PATH, 'w') as f:
        json.dump(tuned, f, indent=2)
    print(f"  saved to {PARAMS_PATH}")

    try:
        tuner.plot()
    except Exception as e:
        print(f"  plot skipped: {e}")

    del X_t, X_v, tuner
    gc.collect()

# ============================================================
# 6. SUMMARY
# ============================================================
print(f"\n{'=' * 76}")
print("  TUNED PARAMS")
print(f"{'=' * 76}")

for name in MODELS:
    if name not in tuned:
        print(f"\n  {name}: not tuned")
        continue
    d = tuned[name]
    score = d.get('_score')
    s = f"{score:.5f}" if isinstance(score, float) else "n/a"
    print(f"\n  {name}:  fold0 val AUC={s}")
    for k, v in d.items():
        if k.startswith('_'):
            continue
        if isinstance(v, float):
            print(f"    {k:24s} = {v:.6g}")
        else:
            print(f"    {k:24s} = {v}")

print(f"\n  {PARAMS_PATH}")
print("=" * 76)
