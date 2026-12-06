# experiments/exp_020_stack_boost.py
"""
exp020 -- boost the STACK's logit instead of the LR's.

exp014 boosts the logistic regression. This boosts the five-member stack,
which is the best model you have (OOF 0.94889). The stack's residual is the
part none of the five members can express.

init_score is built with a NESTED inner loop: a training row's stack logit
comes from a stacker that never saw that row, and never saw the outer
validation fold. Without that, the booster learns the validation labels.

Residual optimism remains: the members' OOF values came from models that saw
the outer validation fold, so this metric is still ~0.0003-0.0005 optimistic.
The adoption bar is raised to absorb that.

5 folds only. Switching to 7 would invalidate every OOF array on disk.

Writes:
    data/processed/v2/oof_stackboost.npy
    data/processed/v2/test_stackboost.npy
    data/processed/v2/foldauc_stackboost.npy
    submissions/exp020_stackboost.csv   (or the plain stack, if rejected)
"""

import os
import sys
import json
import time
import gc

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import expit, spearmanr
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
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

EXP = 'exp020'

# the current best stack. set True to add catboost (it added +0.00007)
INCLUDE_CATBOOST = False

MEMBERS = ['glmboost_raw_lr', 'lgbm_raw', 'spline_raw', 'lr_raw',
           'glmboost_raw_spline']
if INCLUDE_CATBOOST:
    MEMBERS = MEMBERS + ['catboost_raw']

DESIGN_GROUPS = ['base', 'temporal', 'interactions', 'log', 'digits', 'counts']
TE_MS = (5, 20, 100)

N_INNER = 5
SEED = 42

STACK_PARAMS = dict(C=1.0, class_weight='balanced', solver='lbfgs',
                    max_iter=1000, tol=1e-4, random_state=SEED)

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
    random_state=SEED,
    verbose=-1,
)

LOGIT_CLIP = 1e-6

MIN_GAIN = 0.0005      # higher than usual, this metric is optimistic
MIN_FOLDS = 4

# ============================================================
# 1. LOAD
# ============================================================
print("=" * 70)
print(f"  {EXP} -- STACK BOOST")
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
y = np.load(os.path.join(ART, 'y_clean.npy')).astype(np.int8)
folds = np.load(os.path.join(ART, 'folds.npy'), allow_pickle=True)
test_ids = pd.read_csv(TEST_CSV, usecols=['id'])['id'].to_numpy()

n_clean, n_test = len(df_clean), len(df_test)

print(f"  clean: {df_clean.shape}   test: {df_test.shape}")
print(f"  folds: {len(folds)}")
assert len(folds) == 5, "expected 5 folds from exp_010"

member_oof, member_test, member_fa = [], [], []
for m in MEMBERS:
    po = os.path.join(ART, f'oof_{m}.npy')
    pt = os.path.join(ART, f'test_{m}.npy')
    pf = os.path.join(ART, f'foldauc_{m}.npy')
    if not (os.path.exists(po) and os.path.exists(pt)):
        raise FileNotFoundError(f"{m} missing -- run its experiment first")
    member_oof.append(np.load(po))
    member_test.append(np.load(pt))
    member_fa.append(np.load(pf) if os.path.exists(pf) else None)

assert len(df_clean) == len(y), "fe_train and y_clean disagree"
assert len(df_test) == len(test_ids), "fe_test and test.csv disagree"

# ============================================================
# 2. SINGLE MODELS
# ============================================================
print(f"\n{'=' * 70}")
print("  SINGLE MODELS")
print(f"{'=' * 70}")

single_auc = {}
for m, o, fa in zip(MEMBERS, member_oof, member_fa):
    single_auc[m] = float(roc_auc_score(y, o))
    fa_s = np.round(fa, 5) if fa is not None else 'n/a'
    print(f"  {m:<24} OOF={single_auc[m]:.5f}  folds={fa_s}")

best_m = max(single_auc, key=single_auc.get)
print(f"\n  best single: {best_m}  {single_auc[best_m]:.5f}")

# ============================================================
# 3. PAIRWISE CORRELATION
# ============================================================
if len(MEMBERS) > 1:
    print(f"\n{'=' * 70}")
    print("  PAIRWISE SPEARMAN (OOF)")
    print(f"{'=' * 70}")
    print(f"  {'':<24}" + "".join(f"{m[:11]:>13}" for m in MEMBERS))
    for i, a in enumerate(MEMBERS):
        row = f"  {a:<24}"
        for j, b in enumerate(MEMBERS):
            row += f"{spearmanr(member_oof[i], member_oof[j]).statistic:>13.4f}"
        print(row)

# ============================================================
# 4. DESIGN  (numeric + one-hot; TE added per fold)
# ============================================================
print(f"\n{'=' * 70}")
print("  DESIGN")
print(f"{'=' * 70}")

cat_all = pd.concat([df_clean[CAT], df_test[CAT]], axis=0, ignore_index=True)
oh_all = pd.get_dummies(cat_all.astype('category'), dtype=np.int8)
oh_clean = oh_all.iloc[:n_clean].reset_index(drop=True)
oh_test = oh_all.iloc[n_clean:].reset_index(drop=True)

Xb_clean = pd.concat([df_clean[NUM_COLS], oh_clean], axis=1) \
             .to_numpy(dtype=np.float32)
Xb_test = pd.concat([df_test[NUM_COLS], oh_test], axis=1) \
            .to_numpy(dtype=np.float32)

print(f"  numeric: {len(NUM_COLS)}   one-hot: {oh_clean.shape[1]}")
print(f"  Xb_clean: {Xb_clean.shape}   Xb_test: {Xb_test.shape}")

del oh_all, oh_clean, oh_test, cat_all
gc.collect()

# ============================================================
# 5. STACK MATRIX + HELPERS
# ============================================================
def to_logit(p):
    p = np.clip(p.astype(np.float64), LOGIT_CLIP, 1.0 - LOGIT_CLIP)
    return np.log(p / (1.0 - p))


X_stack = np.column_stack([to_logit(o) for o in member_oof])
X_stack_test = np.column_stack([to_logit(t) for t in member_test])

print(f"\n  stack matrix: {X_stack.shape}")


def fit_stack(X_tr, y_tr):
    sc = StandardScaler()
    A = sc.fit_transform(X_tr)
    st = LogisticRegression(**STACK_PARAMS)
    st.fit(A, y_tr)
    return st, sc


# ============================================================
# 6. BASELINE -- the plain stack
# ============================================================
print(f"\n{'=' * 70}")
print("  BASELINE -- plain stack")
print(f"{'=' * 70}")

stack_oof = np.zeros(n_clean, dtype=np.float64)
stack_test = np.zeros(n_test, dtype=np.float64)
stack_fa = []

for k, (tr, va) in enumerate(folds):
    st, sc = fit_stack(X_stack[tr], y[tr])
    stack_oof[va] = st.predict_proba(sc.transform(X_stack[va]))[:, 1]
    stack_test += st.predict_proba(sc.transform(X_stack_test))[:, 1] / len(folds)
    stack_fa.append(float(roc_auc_score(y[va], stack_oof[va])))

stack_auc = float(roc_auc_score(y, stack_oof))
stack_fa = np.array(stack_fa)

print(f"  OOF:   {stack_auc:.5f}")
print(f"  folds: {np.round(stack_fa, 5)}")

# ============================================================
# 7. STACK BOOST
# ============================================================
print(f"\n{'=' * 70}")
print("  STACK BOOST  (4-leaf LGBM on the stack's residual)")
print(f"{'=' * 70}")

oof = np.zeros(n_clean, dtype=np.float32)
test_pred = np.zeros(n_test, dtype=np.float64)
fold_aucs = []
tree_std = []

t_cv = time.time()

for k, (tr, va) in enumerate(folds):
    t0 = time.time()
    y_tr = y[tr]

    # ---- outer stack logit: validation rows and test rows ----
    st_o, sc_o = fit_stack(X_stack[tr], y_tr)
    logit_va = st_o.decision_function(sc_o.transform(X_stack[va]))
    logit_te = st_o.decision_function(sc_o.transform(X_stack_test))

    # ---- nested stack logit for the TRAINING rows ----
    # each training row's logit comes from a stacker that never saw it,
    # and the inner loop only uses rows from tr, so fold k never leaks
    inner_logit = np.zeros(len(tr), dtype=np.float64)
    inner = StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=SEED)
    for itr, iva in inner.split(np.zeros(len(tr)), y_tr):
        st_i, sc_i = fit_stack(X_stack[tr][itr], y_tr[itr])
        inner_logit[iva] = st_i.decision_function(
            sc_i.transform(X_stack[tr][iva]))

    # ---- features + TE for this fold ----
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

    X_tr = np.hstack([Xb_clean[tr], te_tr])
    X_va = np.hstack([Xb_clean[va], te_va])
    X_te = np.hstack([Xb_test, te_te])

    booster = lgb.LGBMClassifier(**BOOST_PARAMS)
    booster.fit(X_tr, y_tr, init_score=inner_logit)

    raw_va = booster.booster_.predict(X_va, raw_score=True)
    raw_te = booster.booster_.predict(X_te, raw_score=True)

    oof[va] = expit(logit_va + raw_va)
    test_pred += expit(logit_te + raw_te) / len(folds)

    auc = float(roc_auc_score(y[va], oof[va]))
    fold_aucs.append(auc)
    tree_std.append(float(raw_va.std()))

    print(f"  fold {k}: stack={stack_fa[k]:.5f}  boost={auc:.5f}  "
          f"({auc - stack_fa[k]:+.5f})  tree_std={tree_std[-1]:.3f}  "
          f"[{time.time() - t0:.0f}s]")

    del X_tr, X_va, X_te, booster, te_tr, te_va, te_te
    gc.collect()

oof_auc = float(roc_auc_score(y, oof))
fold_aucs = np.array(fold_aucs)

print(f"\n  OOF AUC:        {oof_auc:.5f}")
print(f"  stack baseline: {stack_auc:.5f}")
print(f"  gain:           {oof_auc - stack_auc:+.5f}")
print(f"  mean tree std:  {np.mean(tree_std):.3f}  "
      f"(near zero = the stack has no residual left)")
print(f"  CV time:        {time.time() - t_cv:.0f}s")

# ============================================================
# 8. COMPARISON
# ============================================================
print(f"\n{'=' * 70}")
print("  FOLD-BY-FOLD")
print(f"{'=' * 70}")
print(f"  {'fold':<6}{'stack':>10}{'boost':>10}{'delta':>10}")
n_better = 0
for k in range(len(folds)):
    d = fold_aucs[k] - stack_fa[k]
    n_better += int(d > 0)
    print(f"  {k:<6}{stack_fa[k]:>10.5f}{fold_aucs[k]:>10.5f}{d:>+10.5f}")
print(f"  folds improved: {n_better}/{len(folds)}")

# ============================================================
# 9. DECISION
# ============================================================
print(f"\n{'=' * 70}")
print("  DECISION")
print(f"{'=' * 70}")

gain = oof_auc - stack_auc
adopt = gain >= MIN_GAIN and n_better >= MIN_FOLDS

print(f"  gain {gain:+.5f}   bar +{MIN_GAIN:.4f}   "
      f"folds {n_better}/{len(folds)}   ->  "
      f"{'ADOPT' if adopt else 'REJECT'}")
print(f"\n  this metric is optimistic by ~0.0003-0.0005, because the members'")
print(f"  OOF values came from models that saw the outer validation fold.")
print(f"  the bar is raised to absorb that.")

# ============================================================
# 10. SAVE
# ============================================================
np.save(os.path.join(ART, 'oof_stackboost.npy'), oof)
np.save(os.path.join(ART, 'test_stackboost.npy'), test_pred.astype(np.float32))
np.save(os.path.join(ART, 'foldauc_stackboost.npy'), fold_aucs)

if adopt:
    sub = os.path.join(SUB_DIR, f'{EXP}_stackboost.csv')
    pd.DataFrame({'id': test_ids, 'is_fraud': test_pred}).to_csv(
        sub, index=False)
    print(f"\n  adopted -- boosted stack")
else:
    sub = os.path.join(SUB_DIR, f'{EXP}_stack.csv')
    pd.DataFrame({'id': test_ids, 'is_fraud': stack_test}).to_csv(
        sub, index=False)
    print(f"\n  rejected -- writing the plain stack instead")

print(f"  {sub}")
print(f"  oof_stackboost.npy  test_stackboost.npy  foldauc_stackboost.npy")

with open(os.path.join(ART, 'exp020_report.json'), 'w') as f:
    json.dump({'members': MEMBERS,
               'single_auc': single_auc,
               'stack_auc': stack_auc,
               'boost_auc': oof_auc,
               'gain': gain,
               'folds_improved': n_better,
               'adopted': bool(adopt),
               'mean_tree_std': float(np.mean(tree_std))}, f, indent=2)

print(f"  exp020_report.json")
print("=" * 70)
