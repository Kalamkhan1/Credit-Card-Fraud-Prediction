# experiments/exp_016_stack.py
"""
exp016 -- logistic stack over the saved OOF predictions, plus zero-fraud zones.

Fold-wise stacking: for fold k, the stacker is fit on the members' OOF
predictions for the other four folds and predicts fold k. No nested CV --
the stack score is mildly optimistic, use it to rank subsets, not to
advertise a number.

Members are logit-transformed before stacking, because the models have very
different calibration (exp011 averages 0.19, exp014 averages 0.02).

Writes:
    data/processed/v2/oof_stack_<subset>.npy
    data/processed/v2/test_stack_<subset>.npy
    submissions/exp016_stack_<subset>[_zfz].csv
"""

import os
import sys
import json
import gc
from itertools import combinations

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

EXP = 'exp016'

# candidate members, in order of preference. Missing ones are skipped.
CANDIDATES = ['glmboost_raw_lr', 'lgbm_raw', 'spline_raw', 'lr_raw']

STACK_PARAMS = dict(C=1.0, class_weight='balanced', solver='lbfgs',
                    max_iter=1000, tol=1e-4, random_state=42)

LOGIT_CLIP = 1e-6

# a stack must clear both bars to be adopted
MIN_STACK_GAIN = 0.0002
MIN_FOLDS_BETTER = 4

USE_ZFZ = True

# ============================================================
# 1. LOAD
# ============================================================
print("=" * 70)
print(f"  {EXP} -- LOGISTIC STACK")
print("=" * 70)

y = np.load(os.path.join(ART, 'y_clean.npy')).astype(np.int8)
folds = np.load(os.path.join(ART, 'folds.npy'), allow_pickle=True)
test_ids = pd.read_csv(TEST_CSV, usecols=['id'])['id'].to_numpy()

available = []
for s in CANDIDATES:
    if (os.path.exists(os.path.join(ART, f'oof_{s}.npy'))
            and os.path.exists(os.path.join(ART, f'test_{s}.npy'))):
        available.append(s)
    else:
        print(f"  skip {s}: predictions not found")

if not available:
    raise FileNotFoundError("no member predictions found in " + ART)

OOF = {s: np.load(os.path.join(ART, f'oof_{s}.npy')) for s in available}
TEST = {s: np.load(os.path.join(ART, f'test_{s}.npy')) for s in available}
FA = {s: np.load(os.path.join(ART, f'foldauc_{s}.npy')) for s in available}

n_clean, n_test = len(y), len(TEST[available[0]])
print(f"  members: {available}")
print(f"  clean: {n_clean}   test: {n_test}")

for s in available:
    assert len(OOF[s]) == n_clean, f"{s}: OOF length mismatch"
    assert len(TEST[s]) == n_test, f"{s}: test length mismatch"

# ---- single-model baselines ----
print(f"\n{'=' * 70}")
print("  SINGLE MODELS")
print(f"{'=' * 70}")
single_auc = {}
for s in available:
    single_auc[s] = float(roc_auc_score(y, OOF[s]))
    print(f"  {s:<20} OOF={single_auc[s]:.5f}  "
          f"folds={np.round(FA[s], 5)}")

best_src = max(available, key=lambda s: single_auc[s])
best_auc = single_auc[best_src]
best_foldauc = FA[best_src]
print(f"\n  best single: {best_src}  {best_auc:.5f}")

# ---- pairwise correlation ----
if len(available) > 1:
    print(f"\n{'=' * 70}")
    print("  PAIRWISE SPEARMAN (OOF)")
    print(f"{'=' * 70}")
    print(f"  {'':<20}" + "".join(f"{s[:12]:>14}" for s in available))
    for a in available:
        row = f"  {a:<20}"
        for b in available:
            r = spearmanr(OOF[a], OOF[b]).statistic
            row += f"{r:>14.4f}"
        print(row)

# ============================================================
# 2. HELPERS
# ============================================================
def to_logit(p):
    p = np.clip(p.astype(np.float64), LOGIT_CLIP, 1.0 - LOGIT_CLIP)
    return np.log(p / (1.0 - p))


def rank_avg(preds):
    out = np.zeros(len(preds[0]), dtype=np.float64)
    for p in preds:
        out += (rankdata(p) - 1.0) / max(len(p) - 1, 1)
    return out / len(preds)


def push_down(p, mask):
    out = p.astype(np.float64).copy()
    n = int(mask.sum())
    if n == 0:
        return out
    r = rankdata(out[mask], method='average')
    out[mask] = -1.0 + (r - 1.0) / max(n, 1)
    return out


# ============================================================
# 3. MEMBER SUBSETS
# ============================================================
subsets = {}

subsets['best_single'] = [best_src]

if 'lgbm_raw' in available and 'glmboost_raw_lr' in available:
    subsets['diverse2'] = ['lgbm_raw', 'glmboost_raw_lr']

if all(s in available for s in ('spline_raw', 'lgbm_raw', 'glmboost_raw_lr')):
    subsets['diverse3'] = ['spline_raw', 'lgbm_raw', 'glmboost_raw_lr']

if len(available) > 1:
    subsets['all'] = list(available)

print(f"\n{'=' * 70}")
print("  SUBSETS")
print(f"{'=' * 70}")
for name, members in subsets.items():
    print(f"  {name:<14} {members}")

# ============================================================
# 4. STACK EACH SUBSET
# ============================================================
print(f"\n{'=' * 70}")
print("  STACKING")
print(f"{'=' * 70}")

stack_results = {}

for name, members in subsets.items():
    X_all = np.column_stack([to_logit(OOF[m]) for m in members])
    X_test = np.column_stack([to_logit(TEST[m]) for m in members])

    oof = np.zeros(n_clean, dtype=np.float64)
    test_pred = np.zeros(n_test, dtype=np.float64)
    coefs = []

    for k, (tr, va) in enumerate(folds):
        sc = StandardScaler()
        Xt = sc.fit_transform(X_all[tr])
        Xv = sc.transform(X_all[va])
        Xs = sc.transform(X_test)

        st = LogisticRegression(**STACK_PARAMS)
        st.fit(Xt, y[tr])

        oof[va] = st.predict_proba(Xv)[:, 1]
        test_pred += st.predict_proba(Xs)[:, 1] / len(folds)
        coefs.append(st.coef_.ravel())

    auc = float(roc_auc_score(y, oof))

    fold_auc = []
    for k, (_, va) in enumerate(folds):
        fold_auc.append(float(roc_auc_score(y[va], oof[va])))
    fold_auc = np.array(fold_auc)

    # rank-average baseline on the same members
    ra_oof = rank_avg([OOF[m] for m in members])
    ra_auc = float(roc_auc_score(y, ra_oof))

    if name == 'best_single':
        n_better = 0
        delta_best = 0.0
    else:
        n_better = int((fold_auc > best_foldauc).sum())
        delta_best = auc - best_auc

    mean_coef = np.mean(coefs, axis=0)

    print(f"\n  {name}: {members}")
    print(f"    stack OOF   = {auc:.5f}  ({delta_best:+.5f} vs {best_src})")
    print(f"    rank-avg    = {ra_auc:.5f}  ({ra_auc - best_auc:+.5f})")
    print(f"    folds       = {np.round(fold_auc, 5)}")
    print(f"    folds better than best single: {n_better}/5")
    print(f"    mean coef   = " +
          "  ".join(f"{m}={c:+.3f}" for m, c in zip(members, mean_coef)))

    stack_results[name] = {
        'members': members, 'auc': auc, 'delta_vs_best': float(delta_best),
        'rank_avg_auc': ra_auc, 'folds_better': n_better,
        'fold_auc': fold_auc.tolist(),
        'mean_coef': {m: float(c) for m, c in zip(members, mean_coef)},
        'oof': oof, 'test': test_pred,
    }

# ============================================================
# 5. ADOPTION
# ============================================================
print(f"\n{'=' * 70}")
print("  ADOPTION")
print(f"{'=' * 70}")

best_name = None
for name, r in stack_results.items():
    if name == 'best_single':
        continue
    if (r['delta_vs_best'] >= MIN_STACK_GAIN
            and r['folds_better'] >= MIN_FOLDS_BETTER):
        if best_name is None or r['auc'] > stack_results[best_name]['auc']:
            best_name = name

if best_name is None:
    print(f"  no subset cleared +{MIN_STACK_GAIN:.4f} with "
          f"{MIN_FOLDS_BETTER}/5 folds.")
    print(f"  keeping the best single model: {best_src} ({best_auc:.5f})")
    chosen = stack_results['best_single']
    chosen_name = 'best_single'
else:
    chosen = stack_results[best_name]
    chosen_name = best_name
    print(f"  adopted: {best_name}  {chosen['members']}")
    print(f"  OOF={chosen['auc']:.5f}  delta={chosen['delta_vs_best']:+.5f}  "
          f"folds={chosen['folds_better']}/5")

print(f"\n  rank-avg check: {chosen['rank_avg_auc']:.5f} vs "
      f"stack {chosen['auc']:.5f}")
if chosen['rank_avg_auc'] >= chosen['auc']:
    print("  NOTE: plain rank averaging is as good or better. "
          "Prefer the simpler thing.")

# ============================================================
# 6. ZERO-FRAUD ZONES
# ============================================================
zfz_applied = False
final_oof = chosen['oof']
final_test = chosen['test']

if USE_ZFZ:
    zc_path = os.path.join(ART, 'zfz_flag_clean.npy')
    zt_path = os.path.join(ART, 'zfz_flag_test.npy')

    if os.path.exists(zc_path) and os.path.exists(zt_path):
        zfz_clean = np.load(zc_path)
        zfz_test = np.load(zt_path)

        base = float(roc_auc_score(y, final_oof))
        zfz_oof = push_down(final_oof, zfz_clean)
        after = float(roc_auc_score(y, zfz_oof))

        n_better = 0
        for k, (_, va) in enumerate(folds):
            m = zfz_clean[va]
            if m.any():
                d = (roc_auc_score(y[va], push_down(final_oof[va], m))
                     - roc_auc_score(y[va], final_oof[va]))
                n_better += int(d > 0)

        print(f"\n{'=' * 70}")
        print("  ZERO-FRAUD ON THE STACK")
        print(f"{'=' * 70}")
        print(f"  before: {base:.5f}")
        print(f"  after:  {after:.5f}  ({after - base:+.5f})")
        print(f"  folds improved: {n_better}/5")
        print(f"  clean flag rate: {zfz_clean.mean():.3%}  "
              f"test flag rate: {zfz_test.mean():.3%}")

        if after > base and n_better >= MIN_FOLDS_BETTER:
            final_oof = zfz_oof
            final_test = push_down(final_test, zfz_test)
            zfz_applied = True
            print("  applied.")
        else:
            print("  not applied (no gain or too few folds).")
    else:
        print("\n  zfz masks not found -- skipping (run exp_015 first)")

# ============================================================
# 7. SAVE
# ============================================================
print(f"\n{'=' * 70}")
print("  SAVE")
print(f"{'=' * 70}")

np.save(os.path.join(ART, f'oof_stack_{chosen_name}.npy'),
        final_oof.astype(np.float32))
np.save(os.path.join(ART, f'test_stack_{chosen_name}.npy'),
        final_test.astype(np.float32))

suffix = '_zfz' if zfz_applied else ''
sub_path = os.path.join(
    SUB_DIR, f'{EXP}_stack_{chosen_name}{suffix}.csv')
pd.DataFrame({'id': test_ids, 'is_fraud': final_test}).to_csv(
    sub_path, index=False)

summary = {
    'members_available': available,
    'single_auc': single_auc,
    'best_single': {'source': best_src, 'auc': best_auc},
    'subsets': {k: {kk: vv for kk, vv in v.items()
                    if kk not in ('oof', 'test')}
                for k, v in stack_results.items()},
    'chosen': chosen_name,
    'zfz_applied': bool(zfz_applied),
    'final_oof_auc': float(roc_auc_score(y, final_oof)),
}
with open(os.path.join(ART, 'stack_report.json'), 'w') as f:
    json.dump(summary, f, indent=2)

print(f"  oof_stack_{chosen_name}.npy")
print(f"  test_stack_{chosen_name}.npy")
print(f"  stack_report.json")
print(f"  {sub_path}")
print(f"\n  final OOF AUC: {summary['final_oof_auc']:.5f}"
      f"   (fold-wise, mildly optimistic)")
print("=" * 70)
