# experiments/exp_003_pseudo_relabel.py

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.features import FraudFeatureEngineer

# ============================================================
# CONFIG
# ============================================================
TRAIN_PATH = "E:/random/Credit-Card-Fraud_prediction/data/raw/train.csv"
TEST_PATH = "E:/random/Credit-Card-Fraud_prediction/data/raw/test.csv"

BASE_DIR = os.path.join(os.path.dirname(__file__), '..')
PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')
SUBMISSION_DIR = os.path.join(BASE_DIR, 'submissions')

for d in [PROCESSED_DIR, SUBMISSION_DIR]:
    os.makedirs(d, exist_ok=True)

PSEUDO_THRESHOLDS = [0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
RELABEL_THRESHOLDS = [0.40, 0.50, 0.60, 0.70]
N_SEEDS = 20
SEEDS = list(range(42, 42 + N_SEEDS))


def make_lr():
    return LogisticRegression(
        C=0.1, l1_ratio=0, class_weight='balanced',
        solver='lbfgs', max_iter=2000, random_state=42
    )


def to_ranks(preds):
    return (rankdata(preds) - 1) / (len(preds) - 1)


# ============================================================
# PHASE 1: DATA PREPARATION
# ============================================================
print("=" * 70)
print("  PHASE 1: DATA PREPARATION")
print("=" * 70)

train_raw = pd.read_csv(TRAIN_PATH)
test_raw = pd.read_csv(TEST_PATH)
print(f"Loaded train: {train_raw.shape}, test: {test_raw.shape}")

# Build features (for model training only — datasets stay raw)
fe = FraudFeatureEngineer()
X_df = fe.fit_transform(train_raw, test_raw)
X_test_df = fe.transform(test_raw)

y_np = train_raw['is_fraud'].astype(int).values
test_ids = test_raw['id'].values
X_np = X_df.values.astype(np.float64)
X_kaggle_np = X_test_df.values.astype(np.float64)
n_test = len(test_ids)

print(f"X: {X_np.shape}, y: {y_np.shape}, X_kaggle: {X_kaggle_np.shape}")
print(f"Features: {X_np.shape[1]}")

# ============================================================
# PHASE 2: OUTLIER REMOVAL — track original indices
# ============================================================
print(f"\n{'=' * 70}")
print("  PHASE 2: OUTLIER REMOVAL")
print(f"{'=' * 70}")

# Track original row indices
all_indices = np.arange(len(train_raw))
mask_legit = y_np == 0
mask_fraud = y_np == 1

iso = IsolationForest(n_estimators=200, contamination=0.02,
                       random_state=42, n_jobs=-1)
iso.fit(X_np[mask_legit])
keep = iso.predict(X_np[mask_legit]) == 1

n_out = int((~keep).sum())
print(f"Legit outliers removed: {n_out} ({n_out / mask_legit.sum() * 100:.2f}%)")

# Clean data + track which original rows survived
X_clean = np.vstack([X_np[mask_legit][keep], X_np[mask_fraud]])
y_clean = np.concatenate([y_np[mask_legit][keep], y_np[mask_fraud]])

legit_indices = all_indices[mask_legit][keep]
fraud_indices = all_indices[mask_fraud]
clean_indices = np.concatenate([legit_indices, fraud_indices])

print(f"Clean train: {X_clean.shape[0]} (fraud: {int(y_clean.sum())})")

# ============================================================
# PHASE 3a: TEST 1 (pseudo) + TEST 2 (relabel)
# ============================================================
print(f"\n{'=' * 70}")
print("  PHASE 3a: TEST 1 (pseudo) + TEST 2 (relabel)")
print(f"  {N_SEEDS} seeds")
print(f"{'=' * 70}")

results_1 = []
results_2 = []

rank_sums_1 = {t: np.zeros(n_test) for t in PSEUDO_THRESHOLDS}
rank_sums_2 = {r: np.zeros(n_test) for r in RELABEL_THRESHOLDS}

for si, seed in enumerate(SEEDS):
    print(f"\n  Seed {seed} ({si+1}/{N_SEEDS})")

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_clean, y_clean, test_size=0.2, random_state=seed, stratify=y_clean
    )

    sc = StandardScaler()
    X_tr_sc = sc.fit_transform(X_tr)
    X_val_sc = sc.transform(X_val)
    X_kag_sc = sc.transform(X_kaggle_np)

    lr = make_lr()
    lr.fit(X_tr_sc, y_tr)

    base_val_probs = lr.predict_proba(X_val_sc)[:, 1]
    base_auc = roc_auc_score(y_val, base_val_probs)
    base_pred = (base_val_probs >= 0.5).astype(int)

    pseudo_probs = lr.predict_proba(X_kag_sc)[:, 1]
    train_probs = lr.predict_proba(X_tr_sc)[:, 1]

    print(f"    Baseline AUC: {base_auc:.4f}")

    # ---- TEST 1: pseudo only ----
    for p_t in PSEUDO_THRESHOLDS:
        p_mask = pseudo_probs >= p_t
        n_p = int(p_mask.sum())

        if n_p == 0:
            results_1.append(dict(seed=seed, thresh=p_t, n_added=0,
                                  baseline_auc=base_auc, new_auc=base_auc,
                                  lift=0.0, fixed=0, broke=0))
            continue

        X_aug = np.vstack([X_tr_sc, X_kag_sc[p_mask]])
        y_aug = np.concatenate([y_tr, np.ones(n_p, dtype=int)])

        lr_a = make_lr()
        lr_a.fit(X_aug, y_aug)
        val_probs = lr_a.predict_proba(X_val_sc)[:, 1]
        auc_a = roc_auc_score(y_val, val_probs)
        pred_a = (val_probs >= 0.5).astype(int)

        base_ok = (base_pred == y_val)
        new_ok = (pred_a == y_val)
        fixed = int((~base_ok & new_ok).sum())
        broke = int((base_ok & ~new_ok).sum())

        results_1.append(dict(seed=seed, thresh=p_t, n_added=n_p,
                              baseline_auc=base_auc, new_auc=auc_a,
                              lift=auc_a - base_auc, fixed=fixed, broke=broke))

        rank_sums_1[p_t] += to_ranks(lr_a.predict_proba(X_kag_sc)[:, 1])

    # ---- TEST 2: relabel only ----
    for r_t in RELABEL_THRESHOLDS:
        r_mask = (y_tr == 0) & (train_probs >= r_t)
        n_r = int(r_mask.sum())

        y_tr_rl = y_tr.copy()
        y_tr_rl[r_mask] = 1

        lr_b = make_lr()
        lr_b.fit(X_tr_sc, y_tr_rl)
        val_probs = lr_b.predict_proba(X_val_sc)[:, 1]
        auc_b = roc_auc_score(y_val, val_probs)
        pred_b = (val_probs >= 0.5).astype(int)

        base_ok = (base_pred == y_val)
        new_ok = (pred_b == y_val)
        fixed = int((~base_ok & new_ok).sum())
        broke = int((base_ok & ~new_ok).sum())

        results_2.append(dict(seed=seed, thresh=r_t, n_relabelled=n_r,
                              baseline_auc=base_auc, new_auc=auc_b,
                              lift=auc_b - base_auc, fixed=fixed, broke=broke))

        rank_sums_2[r_t] += to_ranks(lr_b.predict_proba(X_kag_sc)[:, 1])

# ============================================================
# PHASE 4: PICK BEST RELABEL FROM TEST 2
# ============================================================
print(f"\n{'=' * 70}")
print("  PHASE 4: PICK BEST RELABEL THRESHOLD")
print(f"{'=' * 70}")

df_2 = pd.DataFrame(results_2)
agg_2 = df_2.groupby('thresh').agg(
    mean_auc=('new_auc', 'mean'), std_auc=('new_auc', 'std'),
    mean_lift=('lift', 'mean'), mean_relabel=('n_relabelled', 'mean'),
    total_fixed=('fixed', 'sum'), total_broke=('broke', 'sum'),
).reset_index()
agg_2['fb_ratio'] = agg_2['total_fixed'] / agg_2['total_broke'].replace(0, 1)
agg_2 = agg_2.sort_values('mean_auc', ascending=False).reset_index(drop=True)

winners_2 = df_2.loc[df_2.groupby('seed')['new_auc'].idxmax()]
agg_2['win_count'] = agg_2['thresh'].map(winners_2['thresh'].value_counts()).fillna(0).astype(int)

print(f"\n  TEST 2: Relabel only")
print(f"  {'Thresh':<8} {'MeanAUC':>9} {'StdAUC':>8} {'Lift':>8} {'Relbl':>8} "
      f"{'Fixed':>8} {'Broke':>8} {'F/B':>7} {'Wins':>6}")
print(f"  {'-' * 74}")
for _, row in agg_2.iterrows():
    tag = ' <-- BEST' if _ == 0 else ''
    print(f"  {row['thresh']:<8.2f} {row['mean_auc']:>9.4f} {row['std_auc']:>8.4f} "
          f"{row['mean_lift']:>+8.4f} {row['mean_relabel']:>8.1f} "
          f"{row['total_fixed']:>8} {row['total_broke']:>8} {row['fb_ratio']:>7.2f} "
          f"{row['win_count']:>6}{tag}")

best_relabel = agg_2.iloc[0]['thresh']
print(f"\n  Best relabel threshold: {best_relabel}")

# ============================================================
# PHASE 3b: TEST 3 (pseudo + best relabel)
# ============================================================
print(f"\n{'=' * 70}")
print(f"  PHASE 3b: TEST 3 (pseudo + relabel={best_relabel})")
print(f"{'=' * 70}")

results_3 = []
rank_sums_3 = {t: np.zeros(n_test) for t in PSEUDO_THRESHOLDS}

for si, seed in enumerate(SEEDS):
    print(f"\n  Seed {seed} ({si+1}/{N_SEEDS})")

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_clean, y_clean, test_size=0.2, random_state=seed, stratify=y_clean
    )

    sc = StandardScaler()
    X_tr_sc = sc.fit_transform(X_tr)
    X_val_sc = sc.transform(X_val)
    X_kag_sc = sc.transform(X_kaggle_np)

    lr = make_lr()
    lr.fit(X_tr_sc, y_tr)

    base_val_probs = lr.predict_proba(X_val_sc)[:, 1]
    base_auc = roc_auc_score(y_val, base_val_probs)
    base_pred = (base_val_probs >= 0.5).astype(int)

    pseudo_probs = lr.predict_proba(X_kag_sc)[:, 1]
    train_probs = lr.predict_proba(X_tr_sc)[:, 1]

    r_mask = (y_tr == 0) & (train_probs >= best_relabel)
    n_r = int(r_mask.sum())
    y_tr_rl = y_tr.copy()
    y_tr_rl[r_mask] = 1

    print(f"    Baseline AUC: {base_auc:.4f}  Relabelled: {n_r}")

    for p_t in PSEUDO_THRESHOLDS:
        p_mask = pseudo_probs >= p_t
        n_p = int(p_mask.sum())

        if n_p > 0:
            X_aug = np.vstack([X_tr_sc, X_kag_sc[p_mask]])
            y_aug = np.concatenate([y_tr_rl, np.ones(n_p, dtype=int)])
        else:
            X_aug = X_tr_sc.copy()
            y_aug = y_tr_rl

        lr_c = make_lr()
        lr_c.fit(X_aug, y_aug)
        val_probs = lr_c.predict_proba(X_val_sc)[:, 1]
        auc_c = roc_auc_score(y_val, val_probs)
        pred_c = (val_probs >= 0.5).astype(int)

        base_ok = (base_pred == y_val)
        new_ok = (pred_c == y_val)
        fixed = int((~base_ok & new_ok).sum())
        broke = int((base_ok & ~new_ok).sum())

        results_3.append(dict(seed=seed, thresh=p_t, n_pseudo=n_p, n_relabel=n_r,
                              baseline_auc=base_auc, new_auc=auc_c,
                              lift=auc_c - base_auc, fixed=fixed, broke=broke))

        rank_sums_3[p_t] += to_ranks(lr_c.predict_proba(X_kag_sc)[:, 1])

# ============================================================
# PHASE 5: AGGREGATE ALL 3
# ============================================================
print(f"\n{'=' * 70}")
print("  PHASE 5: AGGREGATED RESULTS")
print(f"{'=' * 70}")

df_1 = pd.DataFrame(results_1)
agg_1 = df_1.groupby('thresh').agg(
    mean_auc=('new_auc', 'mean'), std_auc=('new_auc', 'std'),
    mean_lift=('lift', 'mean'), mean_added=('n_added', 'mean'),
    total_fixed=('fixed', 'sum'), total_broke=('broke', 'sum'),
).reset_index()
agg_1['fb_ratio'] = agg_1['total_fixed'] / agg_1['total_broke'].replace(0, 1)
winners_1 = df_1.loc[df_1.groupby('seed')['new_auc'].idxmax()]
agg_1['win_count'] = agg_1['thresh'].map(winners_1['thresh'].value_counts()).fillna(0).astype(int)
agg_1 = agg_1.sort_values('mean_auc', ascending=False).reset_index(drop=True)

print(f"\n  TEST 1: Pseudo only")
print(f"  {'Thresh':<8} {'MeanAUC':>9} {'StdAUC':>8} {'Lift':>8} {'Added':>8} "
      f"{'Fixed':>8} {'Broke':>8} {'F/B':>7} {'Wins':>6}")
print(f"  {'-' * 74}")
for _, row in agg_1.iterrows():
    tag = ' <-- BEST' if _ == 0 else ''
    print(f"  {row['thresh']:<8.2f} {row['mean_auc']:>9.4f} {row['std_auc']:>8.4f} "
          f"{row['mean_lift']:>+8.4f} {row['mean_added']:>8.1f} "
          f"{row['total_fixed']:>8} {row['total_broke']:>8} {row['fb_ratio']:>7.2f} "
          f"{row['win_count']:>6}{tag}")

best_pseudo_1 = agg_1.iloc[0]['thresh']

print(f"\n  TEST 2: Relabel only (already shown above)")
best_relabel_2 = agg_2.iloc[0]['thresh']

df_3 = pd.DataFrame(results_3)
agg_3 = df_3.groupby('thresh').agg(
    mean_auc=('new_auc', 'mean'), std_auc=('new_auc', 'std'),
    mean_lift=('lift', 'mean'), mean_pseudo=('n_pseudo', 'mean'),
    total_fixed=('fixed', 'sum'), total_broke=('broke', 'sum'),
).reset_index()
agg_3['fb_ratio'] = agg_3['total_fixed'] / agg_3['total_broke'].replace(0, 1)
winners_3 = df_3.loc[df_3.groupby('seed')['new_auc'].idxmax()]
agg_3['win_count'] = agg_3['thresh'].map(winners_3['thresh'].value_counts()).fillna(0).astype(int)
agg_3 = agg_3.sort_values('mean_auc', ascending=False).reset_index(drop=True)

print(f"\n  TEST 3: Pseudo + Relabel({best_relabel})")
print(f"  {'Thresh':<8} {'MeanAUC':>9} {'StdAUC':>8} {'Lift':>8} {'Pseudo':>8} "
      f"{'Fixed':>8} {'Broke':>8} {'F/B':>7} {'Wins':>6}")
print(f"  {'-' * 74}")
for _, row in agg_3.iterrows():
    tag = ' <-- BEST' if _ == 0 else ''
    print(f"  {row['thresh']:<8.2f} {row['mean_auc']:>9.4f} {row['std_auc']:>8.4f} "
          f"{row['mean_lift']:>+8.4f} {row['mean_pseudo']:>8.1f} "
          f"{row['total_fixed']:>8} {row['total_broke']:>8} {row['fb_ratio']:>7.2f} "
          f"{row['win_count']:>6}{tag}")

best_pseudo_3 = agg_3.iloc[0]['thresh']

# ============================================================
# PHASE 6: RANK-AVERAGE + SAVE 3 SUBMISSIONS
# ============================================================
print(f"\n{'=' * 70}")
print("  PHASE 6: RANK-AVERAGE + SAVE SUBMISSIONS")
print(f"{'=' * 70}")

rank_avg_1 = rank_sums_1[best_pseudo_1] / N_SEEDS
rank_avg_2 = rank_sums_2[best_relabel_2] / N_SEEDS
rank_avg_3 = rank_sums_3[best_pseudo_3] / N_SEEDS

pd.DataFrame({'id': test_ids, 'is_fraud': rank_avg_1}).to_csv(
    os.path.join(SUBMISSION_DIR, 'submission_pseudo.csv'), index=False)
pd.DataFrame({'id': test_ids, 'is_fraud': rank_avg_2}).to_csv(
    os.path.join(SUBMISSION_DIR, 'submission_relabel.csv'), index=False)
pd.DataFrame({'id': test_ids, 'is_fraud': rank_avg_3}).to_csv(
    os.path.join(SUBMISSION_DIR, 'submission_pseudo_relabel.csv'), index=False)

print(f"\n  submission_pseudo.csv          (rank avg, pseudo={best_pseudo_1})")
print(f"  submission_relabel.csv         (rank avg, relabel={best_relabel_2})")
print(f"  submission_pseudo_relabel.csv  (rank avg, pseudo={best_pseudo_3}, relabel={best_relabel})")

# ============================================================
# PHASE 7: BUILD 3 DATASETS — RAW COLUMNS ONLY
# ============================================================
print(f"\n{'=' * 70}")
print("  PHASE 7: BUILD DATASETS (raw columns only)")
print(f"{'=' * 70}")

# Train full LR on scaled clean data to get probs
sc_full = StandardScaler()
X_clean_sc = sc_full.fit_transform(X_clean)
X_kaggle_sc = sc_full.transform(X_kaggle_np)

lr_full = make_lr()
lr_full.fit(X_clean_sc, y_clean)
full_pseudo_probs = lr_full.predict_proba(X_kaggle_sc)[:, 1]
full_train_probs = lr_full.predict_proba(X_clean_sc)[:, 1]

# Raw column names (everything except target and id)
raw_feature_cols = [c for c in train_raw.columns if c not in ['id', 'is_fraud']]

# Get raw rows that survived outlier removal
# clean_indices maps clean array rows → original train_raw rows
train_raw_clean = train_raw.iloc[clean_indices].reset_index(drop=True)

# ---- Dataset 1: pseudo only ----
p_mask_1 = full_pseudo_probs >= best_pseudo_1
n_p1 = int(p_mask_1.sum())

pseudo_test_rows = test_raw.loc[p_mask_1].reset_index(drop=True)

ds1_X = pd.concat([train_raw_clean[raw_feature_cols],
                   pseudo_test_rows[raw_feature_cols]], ignore_index=True)
ds1_y = np.concatenate([y_clean, np.ones(n_p1, dtype=int)])

np.savez_compressed(
    os.path.join(PROCESSED_DIR, 'dataset_pseudo.npz'),
    X=ds1_X.values,
    y=ds1_y,
    feature_names=np.array(raw_feature_cols),
    train_indices=clean_indices,
    test_indices=np.where(p_mask_1)[0]
)
print(f"\n  dataset_pseudo.npz:")
print(f"    Rows: {len(ds1_y)} (clean: {len(y_clean)}, pseudo added: {n_p1})")
print(f"    Features: {len(raw_feature_cols)} raw columns")

# ---- Dataset 2: relabel only ----
r_mask_2 = (y_clean == 0) & (full_train_probs >= best_relabel_2)
n_r2 = int(r_mask_2.sum())

y_ds2 = y_clean.copy()
y_ds2[r_mask_2] = 1

ds2_X = train_raw_clean[raw_feature_cols].copy()

np.savez_compressed(
    os.path.join(PROCESSED_DIR, 'dataset_relabel.npz'),
    X=ds2_X.values,
    y=y_ds2,
    feature_names=np.array(raw_feature_cols),
    train_indices=clean_indices,
    relabel_indices=clean_indices[r_mask_2]  # original indices that got flipped
)
print(f"\n  dataset_relabel.npz:")
print(f"    Rows: {len(y_ds2)} (relabelled: {n_r2})")
print(f"    Features: {len(raw_feature_cols)} raw columns")

# ---- Dataset 3: pseudo + relabel ----
p_mask_3 = full_pseudo_probs >= best_pseudo_3
n_p3 = int(p_mask_3.sum())

r_mask_3 = (y_clean == 0) & (full_train_probs >= best_relabel)
n_r3 = int(r_mask_3.sum())

y_ds3 = y_clean.copy()
y_ds3[r_mask_3] = 1

pseudo_test_rows_3 = test_raw.loc[p_mask_3].reset_index(drop=True)

ds3_X = pd.concat([train_raw_clean[raw_feature_cols],
                   pseudo_test_rows_3[raw_feature_cols]], ignore_index=True)
ds3_y = np.concatenate([y_ds3, np.ones(n_p3, dtype=int)])

np.savez_compressed(
    os.path.join(PROCESSED_DIR, 'dataset_pseudo_relabel.npz'),
    X=ds3_X.values,
    y=ds3_y,
    feature_names=np.array(raw_feature_cols),
    train_indices=clean_indices,
    relabel_indices=clean_indices[r_mask_3],
    test_indices=np.where(p_mask_3)[0]
)
print(f"\n  dataset_pseudo_relabel.npz:")
print(f"    Rows: {len(ds3_y)} (clean: {len(y_clean)}, relabelled: {n_r3}, pseudo added: {n_p3})")
print(f"    Features: {len(raw_feature_cols)} raw columns")

# ============================================================
# FINAL SUMMARY
# ============================================================
print(f"\n{'=' * 70}")
print("  FINAL SUMMARY")
print(f"{'=' * 70}")
print(f"""
  TEST 1 (pseudo only):
    Best pseudo:     {best_pseudo_1}
    Mean val AUC:    {agg_1.iloc[0]['mean_auc']:.4f} ± {agg_1.iloc[0]['std_auc']:.4f}
    F/B ratio:       {agg_1.iloc[0]['fb_ratio']:.2f}
    Dataset:         dataset_pseudo.npz ({len(ds1_y)} rows, raw cols)
    Submission:      submission_pseudo.csv

  TEST 2 (relabel only):
    Best relabel:    {best_relabel_2}
    Mean val AUC:    {agg_2.iloc[0]['mean_auc']:.4f} ± {agg_2.iloc[0]['std_auc']:.4f}
    F/B ratio:       {agg_2.iloc[0]['fb_ratio']:.2f}
    Dataset:         dataset_relabel.npz ({len(y_ds2)} rows, {n_r2} flipped, raw cols)
    Submission:      submission_relabel.csv

  TEST 3 (pseudo + relabel):
    Best pseudo:     {best_pseudo_3}
    Best relabel:    {best_relabel}
    Mean val AUC:    {agg_3.iloc[0]['mean_auc']:.4f} ± {agg_3.iloc[0]['std_auc']:.4f}
    F/B ratio:       {agg_3.iloc[0]['fb_ratio']:.2f}
    Dataset:         dataset_pseudo_relabel.npz ({len(ds3_y)} rows, raw cols)
    Submission:      submission_pseudo_relabel.csv
""")
print(f"{'=' * 70}")