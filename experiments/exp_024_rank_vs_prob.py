# experiments/exp_024_rank_vs_prob.py
"""
exp024 -- does averaging the fold-stackers by rank beat averaging by probability?

Part A  bootstrap simulation on held-out folds, giving an OOF-comparable AUC
        for single / bagged-probability / bagged-rank.
Part B  how far apart the two averaging schemes are on the test set.
Part C  both submissions written, so you can A/B them on the leaderboard.

Writes:
    data/processed/v2/test_stack_prob.npy
    data/processed/v2/test_stack_rank.npy
    submissions/exp024_prob.csv
    submissions/exp024_rank.csv
    data/processed/v2/exp024_report.json
"""

import os
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

# ============================================================
# CONFIG
# ============================================================
BASE_DIR = os.path.join(os.path.dirname(__file__), '..')
ART = os.path.join(BASE_DIR, 'data', 'processed', 'v2')
SUB_DIR = os.path.join(BASE_DIR, 'submissions')
TEST_CSV = os.path.join(BASE_DIR, 'data', 'raw', 'test.csv')
os.makedirs(SUB_DIR, exist_ok=True)

EXP = 'exp024'

# the stack that produced your 0.94975
MEMBERS = ['glmboost_raw_spline', 'glmboost_raw_lr', 'lgbm_raw',
           'spline_raw', 'catboost_raw']

STACK_PARAMS = dict(C=1.0, class_weight='balanced', solver='lbfgs',
                    max_iter=1000, tol=1e-4, random_state=42)

LOGIT_CLIP = 1e-6
N_BAG = 5              # stackers per bag, mirrors the fold count
BAG_FRAC = 0.8         # each bagged stacker sees 80% of the training rows
SEED = 42


def short(m):
    return m.replace('_raw', '')


def to_logit(p):
    p = np.clip(p.astype(np.float64), LOGIT_CLIP, 1.0 - LOGIT_CLIP)
    return np.log(p / (1.0 - p))


def rank_avg(preds):
    """Average predictions after converting each to a rank in [0, 1]."""
    out = np.zeros(len(preds[0]), dtype=np.float64)
    for p in preds:
        out += (rankdata(p) - 1.0) / max(len(p) - 1, 1)
    return out / len(preds)


# ============================================================
# 1. LOAD
# ============================================================
print("=" * 78)
print(f"  {EXP} -- RANK AVERAGING vs PROBABILITY AVERAGING")
print("=" * 78)

y = np.load(os.path.join(ART, 'y_clean.npy')).astype(np.int8)
folds = np.load(os.path.join(ART, 'folds.npy'), allow_pickle=True)
test_ids = pd.read_csv(TEST_CSV, usecols=['id'])['id'].to_numpy()
n_clean, n_test = len(y), len(test_ids)

oof_d, test_d = {}, {}
available = []
for m in MEMBERS:
    po = os.path.join(ART, f'oof_{m}.npy')
    pt = os.path.join(ART, f'test_{m}.npy')
    if os.path.exists(po) and os.path.exists(pt):
        oof_d[m] = np.load(po)
        test_d[m] = np.load(pt)
        available.append(m)
    else:
        print(f"  SKIP {m}")

print(f"  clean: {n_clean}   test: {n_test}   folds: {len(folds)}")
print(f"  members: {available}")

X_ALL = np.column_stack([to_logit(oof_d[m]) for m in available])
XT_ALL = np.column_stack([to_logit(test_d[m]) for m in available])


def fit_stack(X_tr, y_tr):
    sc = StandardScaler()
    A = sc.fit_transform(X_tr)
    st = LogisticRegression(**STACK_PARAMS)
    st.fit(A, y_tr)
    return st, sc


# ============================================================
# 2. PART A -- bootstrap simulation on held-out folds
# ============================================================
print(f"\n{'=' * 78}")
print(f"  PART A -- bootstrap simulation  ({N_BAG} bags, {BAG_FRAC:.0%} each)")
print(f"{'=' * 78}")

oof_single = np.zeros(n_clean, dtype=np.float64)
oof_bag_prob = np.zeros(n_clean, dtype=np.float64)
oof_bag_rank = np.zeros(n_clean, dtype=np.float64)

fa_single, fa_bag_prob, fa_bag_rank = [], [], []

t0 = time.time()
rng = np.random.RandomState(SEED)

for k, (tr, va) in enumerate(folds):
    # single stacker on all training rows
    st, sc = fit_stack(X_ALL[tr], y[tr])
    p_single = st.predict_proba(sc.transform(X_ALL[va]))[:, 1]

    # bagged stackers on subsamples of the training rows
    n_sub = int(BAG_FRAC * len(tr))
    bag_preds = []
    for b in range(N_BAG):
        idx = rng.choice(tr, n_sub, replace=False)
        st_b, sc_b = fit_stack(X_ALL[idx], y[idx])
        bag_preds.append(st_b.predict_proba(sc.transform(X_ALL[va]))[:, 1])

    p_bag_prob = np.mean(bag_preds, axis=0)
    p_bag_rank = rank_avg(bag_preds)

    oof_single[va] = p_single
    oof_bag_prob[va] = p_bag_prob
    oof_bag_rank[va] = p_bag_rank

    a1 = float(roc_auc_score(y[va], p_single))
    a2 = float(roc_auc_score(y[va], p_bag_prob))
    a3 = float(roc_auc_score(y[va], p_bag_rank))
    fa_single.append(a1)
    fa_bag_prob.append(a2)
    fa_bag_rank.append(a3)

    print(f"  fold {k}: single={a1:.5f}  bag_prob={a2:.5f}  "
          f"bag_rank={a3:.5f}   (rank-prob {a3 - a2:+.5f})  "
          f"[{time.time() - t0:.0f}s]")

auc_single = float(roc_auc_score(y, oof_single))
auc_bag_prob = float(roc_auc_score(y, oof_bag_prob))
auc_bag_rank = float(roc_auc_score(y, oof_bag_rank))

fa_single = np.array(fa_single)
fa_bag_prob = np.array(fa_bag_prob)
fa_bag_rank = np.array(fa_bag_rank)

print(f"\n  {'variant':<14}{'OOF':>10}{'vs single':>12}")
print(f"  {'single':<14}{auc_single:>10.5f}{0.0:>+12.5f}")
print(f"  {'bag_prob':<14}{auc_bag_prob:>10.5f}"
      f"{auc_bag_prob - auc_single:>+12.5f}")
print(f"  {'bag_rank':<14}{auc_bag_rank:>10.5f}"
      f"{auc_bag_rank - auc_single:>+12.5f}")

n_rank_better = int((fa_bag_rank > fa_bag_prob).sum())
print(f"\n  rank beats prob in {n_rank_better}/{len(folds)} folds")
print(f"  rank - prob OOF delta: {auc_bag_rank - auc_bag_prob:+.5f}")
print(f"  bagging gain over single: "
      f"{auc_bag_prob - auc_single:+.5f}")

# ============================================================
# 3. PART B -- how far apart on the test set?
# ============================================================
print(f"\n{'=' * 78}")
print("  PART B -- test-set divergence")
print(f"{'=' * 78}")

oof_stack = np.zeros(n_clean, dtype=np.float64)
test_stackers = []

for k, (tr, va) in enumerate(folds):
    st, sc = fit_stack(X_ALL[tr], y[tr])
    oof_stack[va] = st.predict_proba(sc.transform(X_ALL[va]))[:, 1]
    test_stackers.append(st.predict_proba(sc.transform(XT_ALL))[:, 1])

test_prob = np.mean(test_stackers, axis=0)
test_rank = rank_avg(test_stackers)

auc_stack = float(roc_auc_score(y, oof_stack))
print(f"  stack OOF: {auc_stack:.5f}")

print(f"\n  correlation among the {len(test_stackers)} fold-stackers' test preds")
print(f"  {'':<6}" + "".join(f"{f'f{j}':>10}" for j in range(len(test_stackers))))
for i, p in enumerate(test_stackers):
    row = f"  f{i:<5}"
    for j, q in enumerate(test_stackers):
        row += f"{spearmanr(p, q).statistic:>10.5f}"
    print(row)

sp = spearmanr(test_prob, test_rank).statistic
print(f"\n  prob-avg vs rank-avg on test:")
print(f"    spearman        = {sp:.8f}")
print(f"    max |diff| rank = "
      f"{np.max(np.abs(rankdata(test_prob) - rankdata(test_rank))):.0f} "
      f"positions out of {n_test}")

# fraction of row pairs whose relative order changes
r_p = rankdata(test_prob)
r_r = rankdata(test_rank)
flip = np.mean(np.sign(r_p - r_p.mean()) != np.sign(r_r - r_r.mean()))
print(f"    rows on the opposite side of the median: {flip:.4%}")

if sp > 0.9999:
    print("\n  -> the two schemes are effectively identical. "
          "No submission needed.")
elif sp > 0.999:
    print("\n  -> nearly identical. A single submission would not resolve "
          "the difference.")
else:
    print("\n  -> meaningfully different. Worth submitting both.")

# ============================================================
# 4. PART C -- save both
# ============================================================
print(f"\n{'=' * 78}")
print("  PART C -- submissions")
print(f"{'=' * 78}")

np.save(os.path.join(ART, 'test_stack_prob.npy'), test_prob.astype(np.float32))
np.save(os.path.join(ART, 'test_stack_rank.npy'), test_rank.astype(np.float32))

for name, pred in (('prob', test_prob), ('rank', test_rank)):
    path = os.path.join(SUB_DIR, f'{EXP}_{name}.csv')
    pd.DataFrame({'id': test_ids, 'is_fraud': pred}).to_csv(path,
                                                            index=False)
    print(f"  {path}")

report = {
    'members': available,
    'part_a': {
        'single': auc_single, 'bag_prob': auc_bag_prob,
        'bag_rank': auc_bag_rank,
        'rank_minus_prob': auc_bag_rank - auc_bag_prob,
        'bagging_gain': auc_bag_prob - auc_single,
        'fold_single': fa_single.tolist(),
        'fold_bag_prob': fa_bag_prob.tolist(),
        'fold_bag_rank': fa_bag_rank.tolist(),
        'folds_rank_better': n_rank_better,
        'n_bag': N_BAG, 'bag_frac': BAG_FRAC,
    },
    'part_b': {
        'stack_oof': auc_stack,
        'spearman_prob_vs_rank': float(sp),
        'rows_flipped': float(flip),
    },
}
with open(os.path.join(ART, 'exp024_report.json'), 'w') as f:
    json.dump(report, f, indent=2)

print(f"  exp024_report.json")
print("=" * 78)
