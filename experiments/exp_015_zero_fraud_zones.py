# experiments/exp_015_zero_fraud_zones.py
"""
exp015 -- zero-fraud zones.

Post-process on predictions. No model is trained.

Finds feature-space cells with at least MIN_SUPPORT rows and EXACTLY ZERO
frauds on a fold's training rows, then pushes validation rows in those cells
below every other row.

Two modes:
    loose   every combo contributes the cells found on the training folds
    strict  a combo contributes ONLY if its cells also contain zero frauds on
            the held-out folds. The surviving combo list is then reused to
            build the test mask, so test sees the same operation that was
            validated -- not a looser one.

Writes:
    data/processed/v2/zfz_flag_clean.npy
    data/processed/v2/zfz_flag_test.npy
    data/processed/v2/zfz_report.json
    submissions/exp015_zfz_<mode>_<source>_s<support>.csv   (one per source)
"""

import os
import sys
import json
import time
import gc
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

# ============================================================
# CONFIG
# ============================================================
BASE_DIR = os.path.join(os.path.dirname(__file__), '..')
ART = os.path.join(BASE_DIR, 'data', 'processed', 'v2')
SUB_DIR = os.path.join(BASE_DIR, 'submissions')
TEST_CSV = os.path.join(BASE_DIR, 'data', 'raw', 'test.csv')
os.makedirs(SUB_DIR, exist_ok=True)

EXP = 'exp015'

SOURCES = ['lr_raw', 'spline_raw', 'lgbm_raw', 'glmboost_raw_lr']

MIN_SUPPORT_SWEEP = [200, 500, 1000, 2000]

# 'quantile' -> deciles | 'raw' -> integer value is its own bin | 'code' -> category code
BIN_SPECS = {
    'merchant_risk_score':          ('quantile', 10),
    'amount_usd':                   ('quantile', 10),
    'velocity_score':               ('quantile', 10),
    'hours_since_last_txn':         ('quantile', 10),
    'distance_from_home_km':        ('quantile', 10),
    'account_balance_usd':          ('quantile', 10),
    'risk_flag_count':              ('raw', None),
    'cvv_retry_count':              ('raw', None),
    'prior_disputes':               ('raw', None),
    'txn_count_last_24h':           ('raw', None),
    'is_foreign_transaction':       ('raw', None),
    'is_new_merchant':              ('raw', None),
    'used_vpn':                     ('raw', None),
    'ip_country_mismatch':          ('raw', None),
    'billing_shipping_mismatch':    ('raw', None),
    'is_ai_generated_scam_attempt': ('raw', None),
    'merchant_category':            ('code', None),
    'card_type':                    ('code', None),
    'auth_method':                  ('code', None),
    'channel':                      ('code', None),
    'device_type':                  ('code', None),
}

TRIPLE_COLS = [
    'risk_flag_count', 'cvv_retry_count', 'prior_disputes',
    'merchant_risk_score', 'amount_usd', 'velocity_score',
    'hours_since_last_txn',
]

FLAG_RATE_WARN = 0.10

# ============================================================
# 1. LOAD
# ============================================================
print("=" * 70)
print(f"  {EXP} -- ZERO-FRAUD ZONES")
print("=" * 70)

df_clean = pd.read_parquet(os.path.join(ART, 'fe_train.parquet'))
df_test = pd.read_parquet(os.path.join(ART, 'fe_test.parquet'))
y = np.load(os.path.join(ART, 'y_clean.npy')).astype(np.int8)
folds = np.load(os.path.join(ART, 'folds.npy'), allow_pickle=True)

test_ids = pd.read_csv(TEST_CSV, usecols=['id'])['id'].to_numpy()

n_clean, n_test = len(df_clean), len(df_test)
n_train_fold = int(np.mean([len(tr) for tr, _ in folds]))

print(f"  clean: {df_clean.shape}   test: {df_test.shape}")
print(f"  base fraud rate: {y.mean():.4%}")
print(f"  mean fold-training rows: {n_train_fold}")

missing = [c for c in BIN_SPECS if c not in df_clean.columns]
missing += [c for c in BIN_SPECS if c not in df_test.columns]
if missing:
    raise KeyError(f"columns missing: {sorted(set(missing))}")

# ============================================================
# 2. BINNING
# ============================================================
print(f"\n{'=' * 70}")
print("  BINNING")
print(f"{'=' * 70}")

BINS = {}
CODE_CLEAN = {}
CODE_TEST = {}

for col, (kind, n_bins) in BIN_SPECS.items():
    s_c, s_t = df_clean[col], df_test[col]

    if kind == 'code':
        cats = pd.Categorical(s_c).categories
        c_c = pd.Categorical(s_c, categories=cats).codes.astype(np.int32)
        c_t = pd.Categorical(s_t, categories=cats).codes.astype(np.int32)
        if int((c_t < 0).sum()) + int((c_c < 0).sum()):
            slot = len(cats)
            c_c = np.where(c_c < 0, slot, c_c).astype(np.int32)
            c_t = np.where(c_t < 0, slot, c_t).astype(np.int32)

    elif kind == 'quantile':
        v_c = s_c.to_numpy(dtype=np.float64)
        v_t = s_t.to_numpy(dtype=np.float64)
        edges = np.unique(np.quantile(v_c, np.linspace(0, 1, n_bins + 1)))
        inner = edges[1:-1]
        c_c = np.searchsorted(inner, v_c, side='right').astype(np.int32)
        c_t = np.searchsorted(inner, v_t, side='right').astype(np.int32)

    else:  # 'raw'
        c_c = s_c.to_numpy().astype(np.int32)
        c_t = s_t.to_numpy().astype(np.int32)
        if c_c.min() < 0 or c_t.min() < 0:
            raise ValueError(f"{col}: negative values, cannot use as bin index")

    BINS[col] = int(max(c_c.max(), c_t.max())) + 1
    CODE_CLEAN[col] = c_c
    CODE_TEST[col] = c_t
    print(f"  {col:<30} {kind:<9} bins={BINS[col]:>4}  "
          f"clean[{c_c.min()},{c_c.max()}]")

# ============================================================
# 3. CELL COMBINATIONS
# ============================================================
PAIRS = list(combinations(list(BIN_SPECS), 2))
TRIPLES = list(combinations(TRIPLE_COLS, 3))
COMBOS = PAIRS + TRIPLES

MAX_CELLS = 2_000_000
bad = [c for c in COMBOS if np.prod([BINS[x] for x in c]) > MAX_CELLS]
if bad:
    print(f"\n  WARNING: {len(bad)} combos exceed {MAX_CELLS} cells, dropped")
    COMBOS = [c for c in COMBOS if c not in set(bad)]

print(f"  cell definitions: {len(COMBOS)} "
      f"({len(PAIRS)} pairs, {len(TRIPLES)} triples)")


def cell_codes(combo, which):
    src = CODE_CLEAN if which == 'clean' else CODE_TEST
    code = src[combo[0]].astype(np.int64)
    for c in combo[1:]:
        code = code * BINS[c] + src[c]
    return code


def n_cells(combo):
    p = 1
    for c in combo:
        p *= BINS[c]
    return p


# ============================================================
# 4. SCAN CELLS
# ============================================================
print(f"\n{'=' * 70}")
print("  SCANNING CELLS")
print(f"{'=' * 70}")

t0 = time.time()

flags = {
    'loose':  {s: [np.zeros(len(va), dtype=bool) for _, va in folds]
               for s in MIN_SUPPORT_SWEEP},
    'strict': {s: [np.zeros(len(va), dtype=bool) for _, va in folds]
               for s in MIN_SUPPORT_SWEEP},
}
combos_used = {'loose': {s: 0 for s in MIN_SUPPORT_SWEEP},
               'strict': {s: 0 for s in MIN_SUPPORT_SWEEP}}

# the combos that passed the strict check -- reused for the test mask
strict_ok = {s: [] for s in MIN_SUPPORT_SWEEP}

for i, combo in enumerate(COMBOS):
    code_all = cell_codes(combo, 'clean')
    nc = n_cells(combo)

    per_fold = {s: [] for s in MIN_SUPPORT_SWEEP}

    for k, (tr, va) in enumerate(folds):
        c_tr = code_all[tr]
        cnt = np.bincount(c_tr, minlength=nc)
        frd = np.bincount(c_tr, weights=y[tr].astype(np.float64), minlength=nc)
        c_va = code_all[va]
        for s in MIN_SUPPORT_SWEEP:
            good = (cnt >= s) & (frd == 0)
            per_fold[s].append(good[c_va] if good.any()
                               else np.zeros(len(va), dtype=bool))

    for s in MIN_SUPPORT_SWEEP:
        held_out_frauds = sum(
            int(y[va][per_fold[s][k]].sum())
            for k, (_, va) in enumerate(folds))

        any_cell = any(m.any() for m in per_fold[s])
        passed = any_cell and held_out_frauds == 0

        if any_cell:
            combos_used['loose'][s] += 1
        if passed:
            combos_used['strict'][s] += 1
            strict_ok[s].append(combo)

        for k, (_, va) in enumerate(folds):
            if per_fold[s][k].any():
                flags['loose'][s][k] |= per_fold[s][k]
                if passed:
                    flags['strict'][s][k] |= per_fold[s][k]

    del code_all
    if (i + 1) % 40 == 0:
        print(f"    {i + 1}/{len(COMBOS)} combos  [{time.time() - t0:.0f}s]")

flag_clean = {}
print()
for mode in ('loose', 'strict'):
    flag_clean[mode] = {}
    for s in MIN_SUPPORT_SWEEP:
        f = np.zeros(n_clean, dtype=bool)
        for k, (_, va) in enumerate(folds):
            f[va] = flags[mode][s][k]
        flag_clean[mode][s] = f
        rate = float(f.mean())
        print(f"  {mode:<7} support>={s:<5} flagged={int(f.sum()):>7} "
              f"({rate:.3%})  frauds_inside={int(y[f].sum()):>4}  "
              f"combos_used={combos_used[mode][s]}")
        if rate > FLAG_RATE_WARN:
            print(f"          WARNING: flag rate {rate:.1%} above "
                  f"{FLAG_RATE_WARN:.0%} -- cells are probably too coarse")

print(f"  scan time: {time.time() - t0:.0f}s")
gc.collect()

# ============================================================
# 5. APPLY AND EVALUATE
# ============================================================
def push_down(p, mask):
    """Move flagged rows below every unflagged row, keeping their order."""
    out = p.astype(np.float64).copy()
    n = int(mask.sum())
    if n == 0:
        return out
    r = rankdata(out[mask], method='average')
    out[mask] = -1.0 + (r - 1.0) / max(n, 1)
    return out


print(f"\n{'=' * 70}")
print("  RESULTS")
print(f"{'=' * 70}")

available = [s for s in SOURCES
             if os.path.exists(os.path.join(ART, f'oof_{s}.npy'))]
print(f"  sources found: {available}")

results = {}
for src in available:
    oof = np.load(os.path.join(ART, f'oof_{src}.npy'))
    base_auc = float(roc_auc_score(y, oof))
    results[src] = {'base_auc': base_auc, 'variants': {}}
    print(f"\n  {src}: base OOF = {base_auc:.5f}")

    for mode in ('loose', 'strict'):
        for s in MIN_SUPPORT_SWEEP:
            mask = flag_clean[mode][s]
            auc = float(roc_auc_score(y, push_down(oof, mask)))

            fold_delta = []
            for k, (_, va) in enumerate(folds):
                m = flags[mode][s][k]
                if m.any():
                    d = (roc_auc_score(y[va], push_down(oof[va], m))
                         - roc_auc_score(y[va], oof[va]))
                else:
                    d = 0.0
                fold_delta.append(float(d))
            n_better = int(sum(d > 0 for d in fold_delta))

            print(f"    {mode:<7} s>={s:<5} AUC={auc:.5f} "
                  f"({auc - base_auc:+.5f})  folds={n_better}/5  "
                  f"flag={mask.mean():.2%}  frauds={int(y[mask].sum())}")

            results[src]['variants'][f'{mode}_{s}'] = {
                'mode': mode, 'support': int(s),
                'auc': auc, 'delta': float(auc - base_auc),
                'folds_improved': n_better,
                'flag_rate': float(mask.mean()),
                'frauds_flagged': int(y[mask].sum()),
            }

# ============================================================
# 6. ADOPTION
# ============================================================
print(f"\n{'=' * 70}")
print("  ADOPTION")
print(f"{'=' * 70}")

best = None
for src in available:
    for key, r in results[src]['variants'].items():
        if (r['folds_improved'] >= 4 and r['delta'] > 0
                and r['frauds_flagged'] == 0):
            if best is None or r['delta'] > best[2]['delta']:
                best = (src, key, r)

if best is not None:
    src_sel, key_sel, r = best
    mode_sel, sup_sel = r['mode'], r['support']
    print(f"  adopted: {mode_sel}  support>={sup_sel}  source={src_sel}")
    print(f"  delta={r['delta']:+.5f}  folds={r['folds_improved']}/5  "
          f"frauds_flagged={r['frauds_flagged']}")
else:
    print("  nothing cleared all three bars (4/5 folds, positive, 0 frauds).")
    cand = [(src, k, v) for src in available
            for k, v in results[src]['variants'].items()
            if v['frauds_flagged'] == 0]
    if cand:
        src_sel, key_sel, r = max(cand, key=lambda t: t[2]['delta'])
        mode_sel, sup_sel = r['mode'], r['support']
        print(f"  fallback: {mode_sel} s>={sup_sel} source={src_sel} "
              f"delta={r['delta']:+.5f}")
    else:
        src_sel = available[0]
        mode_sel, sup_sel = 'strict', MIN_SUPPORT_SWEEP[len(MIN_SUPPORT_SWEEP) // 2]
        print("  no zero-fraud setting found; saving the middle support anyway")

mask_clean = flag_clean[mode_sel][sup_sel]

# ---- test mask ----
# Only the combos that were validated. For 'strict' that is strict_ok.
# For 'loose' it is every combo, which is what the loose numbers measured.
combo_pool = strict_ok[sup_sel] if mode_sel == 'strict' else COMBOS

# support rescaled from fold-training size to full-clean size, so the test
# mask is exactly as strict as the mask that was validated
sup_full = int(round(sup_sel * n_clean / n_train_fold))

print(f"\n  building test mask")
print(f"    mode={mode_sel}  support={sup_sel} "
      f"(rescaled to {sup_full} for {n_clean} rows)")
print(f"    combos in pool: {len(combo_pool)}")
for c in combo_pool:
    print(f"      {c}")

flag_test = np.zeros(n_test, dtype=bool)
used = 0
for combo in combo_pool:
    code_c = cell_codes(combo, 'clean')
    nc = n_cells(combo)
    cnt = np.bincount(code_c, minlength=nc)
    frd = np.bincount(code_c, weights=y.astype(np.float64), minlength=nc)
    good = (cnt >= sup_full) & (frd == 0)
    if good.any():
        used += 1
        flag_test |= good[cell_codes(combo, 'test')]
    del code_c

print(f"    combos contributing: {used}")
print(f"    test flagged: {int(flag_test.sum())} / {n_test} "
      f"({flag_test.mean():.3%})")
print(f"    clean mask rate for comparison: {mask_clean.mean():.3%}")

if flag_test.mean() > 4 * max(mask_clean.mean(), 1e-9):
    print("    WARNING: test flag rate is far above the validated clean rate.")
    print("             The test mask is not the operation you validated.")

np.save(os.path.join(ART, 'zfz_flag_clean.npy'), mask_clean)
np.save(os.path.join(ART, 'zfz_flag_test.npy'), flag_test)

with open(os.path.join(ART, 'zfz_report.json'), 'w') as f:
    json.dump({'support_sweep': MIN_SUPPORT_SWEEP,
               'n_combos': len(COMBOS),
               'n_train_fold': n_train_fold,
               'combos_used': {m: {str(s): v for s, v in d.items()}
                               for m, d in combos_used.items()},
               'strict_combos': {str(s): [list(c) for c in v]
                                 for s, v in strict_ok.items()},
               'adopted': {'mode': mode_sel, 'support': int(sup_sel),
                           'support_rescaled': int(sup_full),
                           'source': src_sel},
               'clean_flag_rate': float(mask_clean.mean()),
               'test_flag_rate': float(flag_test.mean()),
               'results': results}, f, indent=2)

# ============================================================
# 7. SUBMISSIONS  (one zfz file per source, for the A/B comparison)
# ============================================================
print(f"\n{'=' * 70}")
print("  SUBMISSIONS")
print(f"{'=' * 70}")

for src in available:
    test_pred = push_down(
        np.load(os.path.join(ART, f'test_{src}.npy')), flag_test)
    sub_path = os.path.join(
        SUB_DIR, f'{EXP}_zfz_{mode_sel}_{src}_s{sup_sel}.csv')
    pd.DataFrame({'id': test_ids, 'is_fraud': test_pred}).to_csv(
        sub_path, index=False)
    print(f"  {os.path.basename(sub_path)}")

print(f"\n  compare each against its normal counterpart in submissions/")
print(f"  zfz_flag_clean.npy  zfz_flag_test.npy  zfz_report.json")
print("=" * 70)
