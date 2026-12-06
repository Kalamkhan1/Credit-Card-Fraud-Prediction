# experiments/exp_022_stack_subsets.py
"""
exp022 -- best subset at each size, one submission file per size.

REPARAM=True replaces each GLM-boost member with its residual over the base
model it was built on:

    resid_spline = logit(glmboost_raw_spline) - logit(spline_raw)
    resid_lr     = logit(glmboost_raw_lr)     - logit(lr_raw)

That removes the exact algebraic dependence between a boosted model and its
base, which the stacker was resolving with a large opposite-signed pair. Same
model space, different basis, different L2 penalty.

Set REPARAM=False to reproduce the original run.

Writes:
    submissions/exp022_best_n{2,3,4,5,6}.csv
    data/processed/v2/exp022_report.json
"""

import os
import json
import time
from itertools import combinations

import numpy as np
import pandas as pd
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

EXP = 'exp022'

BASE_MEMBERS = ['glmboost_raw_spline', 'glmboost_raw_lr', 'lgbm_raw',
                'spline_raw', 'catboost_raw', 'lr_raw', 'tabpfn_raw']

# boosted member -> derived residual name
DERIVED = [
    ('spline_raw', 'glmboost_raw_spline', 'resid_spline'),
    ('lr_raw',     'glmboost_raw_lr',     'resid_lr'),
]

REPARAM = True          # swap glmboost_* for resid_*

STACK_PARAMS = dict(C=1.0, class_weight='balanced', solver='lbfgs',
                    max_iter=1000, tol=1e-4, random_state=42)

LOGIT_CLIP = 1e-6
MIN_SIZE, MAX_SIZE = 7, 7

SWAP = {boost: resid for _, boost, resid in DERIVED}
MEMBERS = [SWAP.get(m, m) if REPARAM else m for m in BASE_MEMBERS]


def short(m):
    return m.replace('_raw', '')


# ============================================================
# 1. LOAD
# ============================================================
print("=" * 78)
print(f"  {EXP} -- BEST SUBSET AT EACH SIZE   (REPARAM={REPARAM})")
print("=" * 78)

y = np.load(os.path.join(ART, 'y_clean.npy')).astype(np.int8)
folds = np.load(os.path.join(ART, 'folds.npy'), allow_pickle=True)
test_ids = pd.read_csv(TEST_CSV, usecols=['id'])['id'].to_numpy()
n_clean, n_test = len(y), len(test_ids)


def to_logit(p):
    p = np.clip(p.astype(np.float64), LOGIT_CLIP, 1.0 - LOGIT_CLIP)
    return np.log(p / (1.0 - p))


# every candidate column, already in logit space
XCOLS = {}
for m in BASE_MEMBERS:
    po = os.path.join(ART, f'oof_{m}.npy')
    pt = os.path.join(ART, f'test_{m}.npy')
    if os.path.exists(po) and os.path.exists(pt):
        XCOLS[m] = (to_logit(np.load(po)), to_logit(np.load(pt)))
    else:
        print(f"  SKIP {m}")

# derived residual columns
for base, boost, name in DERIVED:
    if base in XCOLS and boost in XCOLS:
        XCOLS[name] = (XCOLS[boost][0] - XCOLS[base][0],
                       XCOLS[boost][1] - XCOLS[base][1])

available = [m for m in MEMBERS if m in XCOLS]

print(f"  clean: {n_clean}   test: {n_test}   folds: {len(folds)}")
print(f"  members: {available}")

if len(available) < 2:
    raise RuntimeError("need at least 2 members")

# ============================================================
# 2. HELPERS
# ============================================================
X_ALL = np.column_stack([XCOLS[m][0] for m in available])
XT_ALL = np.column_stack([XCOLS[m][1] for m in available])
IDX = {m: i for i, m in enumerate(available)}


def stack_subset(names, want_test=False):
    cols = [IDX[m] for m in names]
    X = X_ALL[:, cols]
    XT = XT_ALL[:, cols] if want_test else None

    oof = np.zeros(n_clean, dtype=np.float64)
    tp = np.zeros(n_test, dtype=np.float64) if want_test else None
    f_auc, coefs = [], []

    for tr, va in folds:
        sc = StandardScaler()
        A = sc.fit_transform(X[tr])
        B = sc.transform(X[va])
        st = LogisticRegression(**STACK_PARAMS)
        st.fit(A, y[tr])
        oof[va] = st.predict_proba(B)[:, 1]
        f_auc.append(float(roc_auc_score(y[va], oof[va])))
        coefs.append(st.coef_.ravel())
        if want_test:
            tp += st.predict_proba(sc.transform(XT))[:, 1] / len(folds)

    return (float(roc_auc_score(y, oof)), np.array(f_auc),
            np.mean(coefs, axis=0), oof, tp)


# ============================================================
# 3. SEARCH
# ============================================================
print(f"\n{'=' * 78}")
print("  SEARCH")
print(f"{'=' * 78}")

t0 = time.time()
rows = []

for size in range(MIN_SIZE, min(MAX_SIZE, len(available)) + 1):
    for combo in combinations(available, size):
        auc, f_auc, coef, _, _ = stack_subset(list(combo))
        rows.append({
            'members': list(combo),
            'size': size,
            'oof': auc,
            'fold_auc': f_auc.tolist(),
            'coef': coef.tolist(),
            'all_positive': bool(np.all(coef > 0)),
        })
    print(f"  size {size}: done  [{time.time() - t0:.0f}s]")

print(f"  {len(rows)} subsets in {time.time() - t0:.0f}s")

# ============================================================
# 4. BEST OF EACH SIZE
# ============================================================
print(f"\n{'=' * 78}")
print("  BEST OF EACH SIZE")
print(f"{'=' * 78}")

winners = {}

for size in range(MIN_SIZE, min(MAX_SIZE, len(available)) + 1):
    at_size = [r for r in rows if r['size'] == size]
    if not at_size:
        continue
    best = max(at_size, key=lambda r: r['oof'])
    winners[size] = best

    _, _, _, oof_c, test_c = stack_subset(best['members'], want_test=True)

    path = os.path.join(SUB_DIR, f'{EXP}_best_n{size}.csv')
    pd.DataFrame({'id': test_ids, 'is_fraud': test_c}).to_csv(
        path, index=False)
    np.save(os.path.join(ART, f'oof_n{size}_best.npy'),
            oof_c.astype(np.float32))
    np.save(os.path.join(ART, f'test_n{size}_best.npy'),
            test_c.astype(np.float32))

    best['file'] = os.path.basename(path)
    print(f"  n={size}  OOF={best['oof']:.5f}  {best['file']}")
    print(f"       {[short(m) for m in best['members']]}")
    print(f"       coef: "
          + "  ".join(f"{short(m)}={c:+.3f}"
                      for m, c in zip(best['members'], best['coef']))
          + ("" if best['all_positive'] else "   <-- has a negative"))

# ============================================================
# 5. SUMMARY
# ============================================================
print(f"\n{'=' * 78}")
print("  SUMMARY")
print(f"{'=' * 78}")
print(f"  {'n':<4}{'OOF':>9}{'coef+':>8}  {'members':<46}{'file'}")
print(f"  {'-' * 76}")

for size, r in winners.items():
    print(f"  {size:<4}{r['oof']:>9.5f}"
          f"{'  yes' if r['all_positive'] else '   NO':>8}  "
          f"{', '.join(short(m) for m in r['members']):<46}"
          f"{r['file']}")

report = {
    'reparam': bool(REPARAM),
    'members': available,
    'n_subsets': len(rows),
    'winners': {
        str(size): {k: v for k, v in r.items() if k != 'fold_auc'}
        for size, r in winners.items()
    },
    'all_subsets': [{k: v for k, v in r.items() if k != 'fold_auc'}
                    for r in sorted(rows, key=lambda x: -x['oof'])],
}
with open(os.path.join(ART, 'exp022_report.json'), 'w') as f:
    json.dump(report, f, indent=2)

print(f"\n  exp022_report.json")
print("=" * 78)
