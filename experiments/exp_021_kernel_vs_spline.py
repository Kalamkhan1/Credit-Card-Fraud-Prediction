# experiments/exp_021_kernel_vs_spline.py
"""
exp021 -- kernel approximation vs spline basis, and both together.

    spline     base + SplineTransformer(7 cols) + TE                    -> LR
    kernel     base + TE -> scale -> PCA(50) -> Nystroem(300, median g) -> LR
    combined   base + spline + TE + kernel features                     -> LR

gamma comes from the median heuristic on the PCA-reduced training rows.
columns with training std below VAR_FLOOR are dropped before PCA, otherwise
StandardScaler amplifies near-constant target-encoding columns into noise.

Writes:
    data/processed/v2/oof_spline_check.npy
    data/processed/v2/oof_kernel.npy
    data/processed/v2/oof_kernel_spline_combined.npy
    data/processed/v2/exp021_report.json
"""

import os
import sys
import json
import time
import gc

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.kernel_approximation import Nystroem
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
TEST_CSV = os.path.join(BASE_DIR, 'data', 'raw', 'test.csv')

EXP = 'exp021'

DESIGN_GROUPS = ['base', 'temporal', 'interactions', 'log', 'digits', 'counts']
TE_MS = (5, 20, 100)
SEED = 42

# ---- spline ----
SPLINE_CANDIDATES = [
    'amount_usd', 'account_balance_usd', 'hours_since_last_txn',
    'velocity_score', 'distance_from_home_km',
    'merchant_risk_score', 'customer_age', 'card_age_months',
]
SPLINE_MIN_UNIQUE = 50
SPLINE_KWARGS = dict(n_knots=8, degree=3, knots='quantile',
                     extrapolation='linear', include_bias=False)

# ---- kernel ----
N_PCA = 50
N_COMPONENTS = 300
VAR_FLOOR = 1e-4
MEDIAN_SAMPLE = 2000

# ---- model ----
LR_PARAMS = dict(C=0.1, class_weight='balanced', solver='lbfgs',
                 max_iter=500, tol=1e-4, random_state=SEED)

# ---- stack evaluation ----
STACK_MEMBERS = ['glmboost_raw_lr', 'lgbm_raw', 'spline_raw', 'lr_raw',
                 'glmboost_raw_spline']
STACK_PARAMS = dict(C=1.0, class_weight='balanced', solver='lbfgs',
                    max_iter=1000, tol=1e-4, random_state=SEED)
LOGIT_CLIP = 1e-6

ARMS = ['spline', 'kernel', 'combined']

# ============================================================
# 1. LOAD
# ============================================================
print("=" * 70)
print(f"  {EXP} -- SPLINE  vs  KERNEL  vs  BOTH")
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

n_clean, n_test = len(df_clean), len(df_test)

SPLINE_COLS = [c for c in SPLINE_CANDIDATES
               if c in df_clean.columns
               and df_clean[c].nunique() >= SPLINE_MIN_UNIQUE]

print(f"  clean: {df_clean.shape}   test: {df_test.shape}")
print(f"  folds: {len(folds)}")
print(f"  spline cols ({len(SPLINE_COLS)}): {SPLINE_COLS}")
print(f"  kernel: PCA({N_PCA}) -> Nystroem({N_COMPONENTS})")

member_oof = {}
for m in STACK_MEMBERS:
    po = os.path.join(ART, f'oof_{m}.npy')
    if os.path.exists(po):
        member_oof[m] = np.load(po)
    else:
        print(f"  WARNING: {m} missing")

# ============================================================
# 2. FOLD-INDEPENDENT DESIGN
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

SP_CLEAN = df_clean[SPLINE_COLS].to_numpy(dtype=np.float64)
SP_TEST = df_test[SPLINE_COLS].to_numpy(dtype=np.float64)

print(f"  numeric+onehot: {Xb_clean.shape}")
print(f"  spline inputs:  {SP_CLEAN.shape}")

del oh_all, oh_clean, oh_test, cat_all
gc.collect()

# ============================================================
# 3. CROSS VALIDATION
# ============================================================
print(f"\n{'=' * 70}")
print(f"  {len(folds)}-FOLD CV")
print(f"{'=' * 70}")

oof = {a: np.zeros(n_clean, dtype=np.float32) for a in ARMS}
test_pred = {a: np.zeros(n_test, dtype=np.float64) for a in ARMS}
fa = {a: [] for a in ARMS}

t_cv = time.time()

for k, (tr, va) in enumerate(folds):
    t0 = time.time()
    y_tr = y[tr]

    # ---- target encoding, once per fold ----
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

    # ---- spline block, fit on training rows ----
    spl = SplineTransformer(**SPLINE_KWARGS)
    spl.fit(SP_CLEAN[tr])
    S_tr = spl.transform(SP_CLEAN[tr]).astype(np.float32)
    S_va = spl.transform(SP_CLEAN[va]).astype(np.float32)
    S_te = spl.transform(SP_TEST).astype(np.float32)
    del spl

    # ---- kernel block, fit on training rows ----
    Xf_tr = np.hstack([Xb_clean[tr], te_tr])
    Xf_va = np.hstack([Xb_clean[va], te_va])
    Xf_te = np.hstack([Xb_test, te_te])

    sc_k = StandardScaler().fit(Xf_tr)
    keep = sc_k.scale_ > VAR_FLOOR
    Z_tr = sc_k.transform(Xf_tr)[:, keep]
    Z_va = sc_k.transform(Xf_va)[:, keep]
    Z_te = sc_k.transform(Xf_te)[:, keep]
    del Xf_tr, Xf_va, Xf_te, sc_k
    gc.collect()

    pca = PCA(n_components=N_PCA, random_state=SEED)
    P_tr = pca.fit_transform(Z_tr).astype(np.float32)
    P_va = pca.transform(Z_va).astype(np.float32)
    P_te = pca.transform(Z_te).astype(np.float32)
    evr = float(pca.explained_variance_ratio_.sum())
    del pca, Z_tr, Z_va, Z_te
    gc.collect()

    # median heuristic for gamma
    rs = np.random.RandomState(SEED)
    n_s = min(MEDIAN_SAMPLE, len(P_tr))
    idx = rs.choice(len(P_tr), n_s, replace=False)
    S_s = P_tr[idx].astype(np.float64)
    sq = np.einsum('ij,ij->i', S_s, S_s)
    D2 = sq[:, None] + sq[None, :] - 2.0 * (S_s @ S_s.T)
    np.fill_diagonal(D2, np.nan)
    med_d2 = float(np.nanmedian(D2))
    gamma = 1.0 / max(med_d2, 1e-9)
    del S_s, sq, D2
    gc.collect()

    ny = Nystroem(kernel='rbf', gamma=gamma,
                  n_components=N_COMPONENTS, random_state=SEED)
    K_tr = ny.fit_transform(P_tr).astype(np.float32)
    K_va = ny.transform(P_va).astype(np.float32)
    K_te = ny.transform(P_te).astype(np.float32)
    del ny, P_tr, P_va, P_te
    gc.collect()

    # ---- arm builders ----
    designs = {
        'spline': (
            np.hstack([Xb_clean[tr], S_tr, te_tr]),
            np.hstack([Xb_clean[va], S_va, te_va]),
            np.hstack([Xb_test, S_te, te_te]),
        ),
        'kernel': (K_tr, K_va, K_te),
        'combined': (
            np.hstack([Xb_clean[tr], S_tr, te_tr, K_tr]),
            np.hstack([Xb_clean[va], S_va, te_va, K_va]),
            np.hstack([Xb_test, S_te, te_te, K_te]),
        ),
    }

    del S_tr, S_va, S_te
    gc.collect()

    for arm in ARMS:
        ta = time.time()
        X_tr, X_va, X_te = designs[arm]

        sc = StandardScaler()
        A = sc.fit_transform(X_tr)
        B = sc.transform(X_va)
        C = sc.transform(X_te)

        model = LogisticRegression(**LR_PARAMS)
        model.fit(A, y_tr)

        oof[arm][va] = model.predict_proba(B)[:, 1]
        test_pred[arm] += model.predict_proba(C)[:, 1] / len(folds)
        fa[arm].append(float(roc_auc_score(y[va], oof[arm][va])))

        print(f"  fold {k} {arm:<10} AUC={fa[arm][-1]:.5f}  "
              f"cols={X_tr.shape[1]:>4}  [{time.time() - ta:.0f}s]")

        del X_tr, X_va, X_te, A, B, C, model
        designs[arm] = None
        gc.collect()

    del designs, K_tr, K_va, K_te, te_tr, te_va, te_te
    gc.collect()

    print(f"  fold {k} done: evr={evr:.3f}  gamma={gamma:.6f}  "
          f"med_d2={med_d2:.1f}  dropped={int((~keep).sum())}  "
          f"[{time.time() - t0:.0f}s]")

print(f"\n  CV time: {time.time() - t_cv:.0f}s")

# ============================================================
# 4. RESULTS
# ============================================================
print(f"\n{'=' * 70}")
print("  RESULTS")
print(f"{'=' * 70}")

arm_auc = {a: float(roc_auc_score(y, oof[a])) for a in ARMS}
fa = {a: np.array(v) for a, v in fa.items()}

for a in ARMS:
    print(f"  {a:<10} OOF={arm_auc[a]:.5f}  folds={np.round(fa[a], 5)}")

print(f"\n  vs spline arm")
print(f"  {'arm':<10}{'spline':>10}{'this':>10}{'delta':>10}{'folds':>8}")
for a in ARMS[1:]:
    d = fa[a] - fa['spline']
    n_b = int((d > 0).sum())
    print(f"  {a:<10}{arm_auc['spline']:>10.5f}{arm_auc[a]:>10.5f}"
          f"{arm_auc[a] - arm_auc['spline']:>+10.5f}{n_b:>6}/5")

saved = os.path.join(ART, 'oof_spline_raw.npy')
if os.path.exists(saved):
    ref = float(roc_auc_score(y, np.load(saved)))
    print(f"\n  sanity check: saved spline_raw = {ref:.5f}, "
          f"this run = {arm_auc['spline']:.5f}  "
          f"(diff {arm_auc['spline'] - ref:+.5f})")

# ============================================================
# 5. CORRELATION
# ============================================================
if member_oof:
    print(f"\n{'=' * 70}")
    print("  RANK CORRELATION WITH EXISTING MEMBERS")
    print(f"{'=' * 70}")
    print(f"  {'member':<24}" + "".join(f"{a:>12}" for a in ARMS))
    for m, o in member_oof.items():
        row = f"  {m:<24}"
        for a in ARMS:
            row += f"{spearmanr(o, oof[a]).statistic:>12.4f}"
        print(row)

# ============================================================
# 6. STACK DELTA
# ============================================================
def to_logit(p):
    p = np.clip(p.astype(np.float64), LOGIT_CLIP, 1.0 - LOGIT_CLIP)
    return np.log(p / (1.0 - p))


def stack_cv(member_oofs):
    X = np.column_stack([to_logit(o) for o in member_oofs])
    out = np.zeros(n_clean, dtype=np.float64)
    f_auc = []
    for k, (tr, va) in enumerate(folds):
        sc = StandardScaler()
        A = sc.fit_transform(X[tr])
        B = sc.transform(X[va])
        st = LogisticRegression(**STACK_PARAMS)
        st.fit(A, y[tr])
        out[va] = st.predict_proba(B)[:, 1]
        f_auc.append(float(roc_auc_score(y[va], out[va])))
    return float(roc_auc_score(y, out)), np.array(f_auc)


stack_results = {}
if member_oof:
    print(f"\n{'=' * 70}")
    print("  STACK DELTA")
    print(f"{'=' * 70}")

    base_names = [m for m in STACK_MEMBERS if m in member_oof]
    base_oofs = [member_oof[m] for m in base_names]
    s_auc, s_fa = stack_cv(base_oofs)
    print(f"\n  base stack ({len(base_names)}): OOF={s_auc:.5f}")

    for a in ARMS:
        c_auc, c_fa = stack_cv(base_oofs + [oof[a]])
        n_b = int((c_fa > s_fa).sum())
        print(f"  + {a:<10} OOF={c_auc:.5f}  "
              f"({c_auc - s_auc:+.5f})  folds better={n_b}/5")
        stack_results[a] = {'stack_auc': c_auc, 'delta': c_auc - s_auc,
                            'folds_better': n_b}

# ============================================================
# 7. SAVE
# ============================================================
print(f"\n{'=' * 70}")
print("  SAVE")
print(f"{'=' * 70}")

TAGS = {'spline': 'spline_check', 'kernel': 'kernel',
        'combined': 'kernel_spline_combined'}
for a in ARMS:
    tag = TAGS[a]
    np.save(os.path.join(ART, f'oof_{tag}.npy'), oof[a])
    np.save(os.path.join(ART, f'test_{tag}.npy'),
            test_pred[a].astype(np.float32))
    np.save(os.path.join(ART, f'foldauc_{tag}.npy'), fa[a])
    print(f"  oof_{tag}.npy  test_{tag}.npy  foldauc_{tag}.npy")

report = {
    'arms': ARMS,
    'oof_auc': arm_auc,
    'fold_auc': {a: fa[a].tolist() for a in ARMS},
    'vs_spline': {a: float(arm_auc[a] - arm_auc['spline']) for a in ARMS[1:]},
    'kernel': {'n_pca': N_PCA, 'n_components': N_COMPONENTS,
               'var_floor': VAR_FLOOR},
    'stack': stack_results,
}
with open(os.path.join(ART, 'exp021_report.json'), 'w') as f:
    json.dump(report, f, indent=2)

print(f"  exp021_report.json")
print("=" * 70)
