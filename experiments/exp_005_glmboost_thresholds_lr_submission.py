# experiments/exp_005_glmboost_thresholds_lr_submission.py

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
from scipy.special import expit
import lightgbm as lgb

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
SEEDS = list(range(42, 62))
N_SEEDS = 20


# ============================================================
# HELPERS
# ============================================================
def make_lr():
    return LogisticRegression(
        C=0.1, l1_ratio=0, class_weight='balanced',
        solver='lbfgs', max_iter=2000, random_state=42
    )


def to_ranks(preds):
    return (rankdata(preds) - 1) / (len(preds) - 1)


def train_glm_boost_probs(X_tr, y_tr, X_predict_list):
    """Train LR + LGBM(num_leaves=4, init_score=LR_logits). Return probs for each X_predict."""
    lr = make_lr()
    lr.fit(X_tr, y_tr)
    lr_logits_tr = lr.decision_function(X_tr)

    pos_w = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    lgbm = lgb.LGBMClassifier(
        n_estimators=500, num_leaves=4, max_depth=3,
        learning_rate=0.05, scale_pos_weight=pos_w,
        random_state=42, verbose=-1
    )
    lgbm.fit(X_tr, y_tr, init_score=lr_logits_tr)

    probs_list = []
    for X_pred in X_predict_list:
        lr_logits = lr.decision_function(X_pred)
        tree_raw = lgbm._Booster.predict(X_pred, raw_score=True)
        probs_list.append(expit(lr_logits + tree_raw))
    return probs_list


# ============================================================
# PHASE 1: DATA PREP
# ============================================================
print("=" * 70)
print("  PHASE 1: DATA PREP")
print("=" * 70)

train_raw = pd.read_csv(TRAIN_PATH)
test_raw = pd.read_csv(TEST_PATH)
print(f"Train: {train_raw.shape}, Test: {test_raw.shape}")

fe = FraudFeatureEngineer()
X_df = fe.fit_transform(train_raw, test_raw)
X_test_df = fe.transform(test_raw)

y_np = train_raw['is_fraud'].astype(int).values
test_ids = test_raw['id'].values
X_np = X_df.values.astype(np.float64)
X_kaggle_np = X_test_df.values.astype(np.float64)
n_test = len(test_ids)
print(f"X: {X_np.shape}, X_kaggle: {X_kaggle_np.shape}")

# ============================================================
# PHASE 2: OUTLIER REMOVAL
# ============================================================
print(f"\n{'=' * 70}")
print("  PHASE 2: OUTLIER REMOVAL")
print(f"{'=' * 70}")

mask_legit = y_np == 0
mask_fraud = y_np == 1
all_indices = np.arange(len(train_raw))

iso = IsolationForest(n_estimators=200, contamination=0.02,
                       random_state=42, n_jobs=-1)
iso.fit(X_np[mask_legit])
keep = iso.predict(X_np[mask_legit]) == 1

X_clean = np.vstack([X_np[mask_legit][keep], X_np[mask_fraud]])
y_clean = np.concatenate([y_np[mask_legit][keep], y_np[mask_fraud]])
clean_indices = np.concatenate([all_indices[mask_legit][keep], all_indices[mask_fraud]])

print(f"Clean: {X_clean.shape[0]} (fraud: {int(y_clean.sum())})")

# ============================================================
# PHASE 3a: SEED LOOP — TEST 1 + TEST 2
# ============================================================
print(f"\n{'=' * 70}")
print("  PHASE 3a: TEST 1 (pseudo) + TEST 2 (relabel)")
print(f"{'=' * 70}")

results_1 = []
results_2 = []
# Store pseudo_probs + train_probs per seed for test 3 later
seed_probs = {}

for si, seed in enumerate(SEEDS):
    print(f"\n  Seed {seed} ({si+1}/{N_SEEDS})")

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_clean, y_clean, test_size=0.2, random_state=seed, stratify=y_clean
    )
    sc = StandardScaler()
    X_tr_sc = sc.fit_transform(X_tr)
    X_val_sc = sc.transform(X_val)
    X_kag_sc = sc.transform(X_kaggle_np)

    # GLM+LGBM → probs for threshold selection
    pseudo_probs, train_probs = train_glm_boost_probs(
        X_tr_sc, y_tr, [X_kag_sc, X_tr_sc]
    )
    seed_probs[seed] = {'pseudo': pseudo_probs, 'train': train_probs}

    # Baseline LR
    lr_base = make_lr()
    lr_base.fit(X_tr_sc, y_tr)
    base_auc = roc_auc_score(y_val, lr_base.predict_proba(X_val_sc)[:, 1])
    print(f"    LR baseline AUC: {base_auc:.4f}")

    # ---- TEST 1: pseudo only (LR trains on augmented) ----
    for p_t in PSEUDO_THRESHOLDS:
        p_mask = pseudo_probs >= p_t
        n_p = int(p_mask.sum())

        if n_p == 0:
            results_1.append(dict(seed=seed, thresh=p_t, n_added=0,
                                  base_auc=base_auc, new_auc=base_auc, lift=0.0))
            continue

        X_aug = np.vstack([X_tr_sc, X_kag_sc[p_mask]])
        y_aug = np.concatenate([y_tr, np.ones(n_p, dtype=int)])

        lr_a = make_lr()
        lr_a.fit(X_aug, y_aug)
        auc_a = roc_auc_score(y_val, lr_a.predict_proba(X_val_sc)[:, 1])
        results_1.append(dict(seed=seed, thresh=p_t, n_added=n_p,
                              base_auc=base_auc, new_auc=auc_a,
                              lift=auc_a - base_auc))

    # ---- TEST 2: relabel only (LR trains on relabelled) ----
    for r_t in RELABEL_THRESHOLDS:
        r_mask = (y_tr == 0) & (train_probs >= r_t)
        n_r = int(r_mask.sum())
        y_tr_rl = y_tr.copy()
        y_tr_rl[r_mask] = 1

        lr_b = make_lr()
        lr_b.fit(X_tr_sc, y_tr_rl)
        auc_b = roc_auc_score(y_val, lr_b.predict_proba(X_val_sc)[:, 1])
        results_2.append(dict(seed=seed, thresh=r_t, n_relabelled=n_r,
                              base_auc=base_auc, new_auc=auc_b,
                              lift=auc_b - base_auc))

# ============================================================
# PHASE 4: PICK BEST RELABEL
# ============================================================
print(f"\n{'=' * 70}")
print("  PHASE 4: PICK BEST RELABEL")
print(f"{'=' * 70}")

df_2 = pd.DataFrame(results_2)
agg_2 = df_2.groupby('thresh').agg(
    mean_auc=('new_auc', 'mean'), std_auc=('new_auc', 'std'),
    mean_lift=('lift', 'mean'), mean_relabel=('n_relabelled', 'mean'),
).reset_index()
winners_2 = df_2.loc[df_2.groupby('seed')['new_auc'].idxmax()]
agg_2['wins'] = agg_2['thresh'].map(winners_2['thresh'].value_counts()).fillna(0).astype(int)
agg_2 = agg_2.sort_values('mean_auc', ascending=False).reset_index(drop=True)

print(f"\n  {'Thresh':<8} {'MeanAUC':>9} {'StdAUC':>8} {'Lift':>8} {'Relbl':>8} {'Wins':>6}")
print(f"  {'-' * 52}")
for _, row in agg_2.iterrows():
    tag = ' <-- BEST' if _ == 0 else ''
    print(f"  {row['thresh']:<8.2f} {row['mean_auc']:>9.4f} {row['std_auc']:>8.4f} "
          f"{row['mean_lift']:>+8.4f} {row['mean_relabel']:>8.1f} {row['wins']:>6}{tag}")

best_relabel = agg_2.iloc[0]['thresh']
print(f"\n  Best relabel: {best_relabel}")

# ============================================================
# PHASE 3b: TEST 3 (pseudo + best relabel)
# ============================================================
print(f"\n{'=' * 70}")
print(f"  PHASE 3b: TEST 3 (pseudo + relabel={best_relabel})")
print(f"{'=' * 70}")

results_3 = []

for si, seed in enumerate(SEEDS):
    print(f"\n  Seed {seed} ({si+1}/{N_SEEDS})")

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_clean, y_clean, test_size=0.2, random_state=seed, stratify=y_clean
    )
    sc = StandardScaler()
    X_tr_sc = sc.fit_transform(X_tr)
    X_val_sc = sc.transform(X_val)
    X_kag_sc = sc.transform(X_kaggle_np)

    pseudo_probs = seed_probs[seed]['pseudo']
    train_probs = seed_probs[seed]['train']

    # Relabel
    r_mask = (y_tr == 0) & (train_probs >= best_relabel)
    n_r = int(r_mask.sum())
    y_tr_rl = y_tr.copy()
    y_tr_rl[r_mask] = 1

    lr_base = make_lr()
    lr_base.fit(X_tr_sc, y_tr)
    base_auc = roc_auc_score(y_val, lr_base.predict_proba(X_val_sc)[:, 1])

    print(f"    LR baseline: {base_auc:.4f}  Relabelled: {n_r}")

    for p_t in PSEUDO_THRESHOLDS:
        p_mask = pseudo_probs >= p_t
        n_p = int(p_mask.sum())

        if n_p > 0:
            X_aug = np.vstack([X_tr_sc, X_kag_sc[p_mask]])
            y_aug = np.concatenate([y_tr_rl, np.ones(n_p, dtype=int)])
        else:
            X_aug, y_aug = X_tr_sc, y_tr_rl

        lr_c = make_lr()
        lr_c.fit(X_aug, y_aug)
        auc_c = roc_auc_score(y_val, lr_c.predict_proba(X_val_sc)[:, 1])
        results_3.append(dict(seed=seed, thresh=p_t, n_pseudo=n_p,
                              base_auc=base_auc, new_auc=auc_c,
                              lift=auc_c - base_auc))

# ============================================================
# PHASE 5: AGGREGATE
# ============================================================
print(f"\n{'=' * 70}")
print("  PHASE 5: AGGREGATED RESULTS")
print(f"{'=' * 70}")

df_1 = pd.DataFrame(results_1)
agg_1 = df_1.groupby('thresh').agg(
    mean_auc=('new_auc', 'mean'), std_auc=('new_auc', 'std'),
    mean_lift=('lift', 'mean'), mean_added=('n_added', 'mean'),
).reset_index()
winners_1 = df_1.loc[df_1.groupby('seed')['new_auc'].idxmax()]
agg_1['wins'] = agg_1['thresh'].map(winners_1['thresh'].value_counts()).fillna(0).astype(int)
agg_1 = agg_1.sort_values('mean_auc', ascending=False).reset_index(drop=True)

print(f"\n  TEST 1: Pseudo only")
print(f"  {'Thresh':<8} {'MeanAUC':>9} {'StdAUC':>8} {'Lift':>8} {'Added':>8} {'Wins':>6}")
print(f"  {'-' * 52}")
for _, row in agg_1.iterrows():
    tag = ' <-- BEST' if _ == 0 else ''
    print(f"  {row['thresh']:<8.2f} {row['mean_auc']:>9.4f} {row['std_auc']:>8.4f} "
          f"{row['mean_lift']:>+8.4f} {row['mean_added']:>8.1f} {row['wins']:>6}{tag}")

best_pseudo_1 = agg_1.iloc[0]['thresh']

print(f"\n  TEST 2: Relabel only (above)")
best_relabel_2 = best_relabel

df_3 = pd.DataFrame(results_3)
agg_3 = df_3.groupby('thresh').agg(
    mean_auc=('new_auc', 'mean'), std_auc=('new_auc', 'std'),
    mean_lift=('lift', 'mean'), mean_pseudo=('n_pseudo', 'mean'),
).reset_index()
winners_3 = df_3.loc[df_3.groupby('seed')['new_auc'].idxmax()]
agg_3['wins'] = agg_3['thresh'].map(winners_3['thresh'].value_counts()).fillna(0).astype(int)
agg_3 = agg_3.sort_values('mean_auc', ascending=False).reset_index(drop=True)

print(f"\n  TEST 3: Pseudo + Relabel({best_relabel})")
print(f"  {'Thresh':<8} {'MeanAUC':>9} {'StdAUC':>8} {'Lift':>8} {'Pseudo':>8} {'Wins':>6}")
print(f"  {'-' * 52}")
for _, row in agg_3.iterrows():
    tag = ' <-- BEST' if _ == 0 else ''
    print(f"  {row['thresh']:<8.2f} {row['mean_auc']:>9.4f} {row['std_auc']:>8.4f} "
          f"{row['mean_lift']:>+8.4f} {row['mean_pseudo']:>8.1f} {row['wins']:>6}{tag}")

best_pseudo_3 = agg_3.iloc[0]['thresh']

# ============================================================
# PHASE 6: LR RANK-AVERAGED SUBMISSIONS
# ============================================================
print(f"\n{'=' * 70}")
print("  PHASE 6: LR RANK-AVERAGED SUBMISSIONS")
print(f"{'=' * 70}")

rank_sums_1 = np.zeros(n_test)
rank_sums_2 = np.zeros(n_test)
rank_sums_3 = np.zeros(n_test)

for si, seed in enumerate(SEEDS):
    print(f"\n  Seed {seed} ({si+1}/{N_SEEDS})")

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_clean, y_clean, test_size=0.2, random_state=seed, stratify=y_clean
    )
    sc = StandardScaler()
    X_tr_sc = sc.fit_transform(X_tr)
    X_val_sc = sc.transform(X_val)
    X_kag_sc = sc.transform(X_kaggle_np)

    pseudo_probs = seed_probs[seed]['pseudo']
    train_probs = seed_probs[seed]['train']

    # Variant 1: pseudo only
    p_mask = pseudo_probs >= best_pseudo_1
    n_p = int(p_mask.sum())
    if n_p > 0:
        X_aug = np.vstack([X_tr_sc, X_kag_sc[p_mask]])
        y_aug = np.concatenate([y_tr, np.ones(n_p, dtype=int)])
    else:
        X_aug, y_aug = X_tr_sc, y_tr
    lr_1 = make_lr()
    lr_1.fit(X_aug, y_aug)
    kag_probs_1 = lr_1.predict_proba(X_kag_sc)[:, 1]
    rank_sums_1 += to_ranks(kag_probs_1)

    # Variant 2: relabel only
    r_mask = (y_tr == 0) & (train_probs >= best_relabel_2)
    y_tr_rl = y_tr.copy()
    y_tr_rl[r_mask] = 1
    lr_2 = make_lr()
    lr_2.fit(X_tr_sc, y_tr_rl)
    kag_probs_2 = lr_2.predict_proba(X_kag_sc)[:, 1]
    rank_sums_2 += to_ranks(kag_probs_2)

    # Variant 3: pseudo + relabel
    p_mask3 = pseudo_probs >= best_pseudo_3
    n_p3 = int(p_mask3.sum())
    r_mask3 = (y_tr == 0) & (train_probs >= best_relabel)
    y_tr_rl3 = y_tr.copy()
    y_tr_rl3[r_mask3] = 1
    if n_p3 > 0:
        X_aug3 = np.vstack([X_tr_sc, X_kag_sc[p_mask3]])
        y_aug3 = np.concatenate([y_tr_rl3, np.ones(n_p3, dtype=int)])
    else:
        X_aug3, y_aug3 = X_tr_sc, y_tr_rl3
    lr_3 = make_lr()
    lr_3.fit(X_aug3, y_aug3)
    kag_probs_3 = lr_3.predict_proba(X_kag_sc)[:, 1]
    rank_sums_3 += to_ranks(kag_probs_3)

    v1 = roc_auc_score(y_val, lr_1.predict_proba(X_val_sc)[:, 1])
    v2 = roc_auc_score(y_val, lr_2.predict_proba(X_val_sc)[:, 1])
    v3 = roc_auc_score(y_val, lr_3.predict_proba(X_val_sc)[:, 1])
    print(f"    LR val: pseudo={v1:.4f}  relabel={v2:.4f}  both={v3:.4f}")

# Save rank-averaged submissions
rank_avg_1 = rank_sums_1 / N_SEEDS
rank_avg_2 = rank_sums_2 / N_SEEDS
rank_avg_3 = rank_sums_3 / N_SEEDS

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
# PHASE 7: FULL DATA LR — DATASETS + SUBMISSIONS
# ============================================================
print(f"\n{'=' * 70}")
print("  PHASE 7: FULL DATA LR")
print(f"{'=' * 70}")

sc_full = StandardScaler()
X_clean_sc = sc_full.fit_transform(X_clean)
X_kaggle_sc = sc_full.transform(X_kaggle_np)

# Full-data GLM+LGBM for threshold selection
full_pseudo_probs, full_train_probs = train_glm_boost_probs(
    X_clean_sc, y_clean, [X_kaggle_sc, X_clean_sc]
)

raw_feature_cols = [c for c in train_raw.columns if c not in ['id', 'is_fraud']]
train_raw_clean = train_raw.iloc[clean_indices].reset_index(drop=True)

# ---- Dataset 1: pseudo only ----
p_mask_full = full_pseudo_probs >= best_pseudo_1
n_pf = int(p_mask_full.sum())

X_ds1 = np.vstack([X_clean_sc, X_kaggle_sc[p_mask_full]])
y_ds1 = np.concatenate([y_clean, np.ones(n_pf, dtype=int)])

lr_f1 = make_lr()
lr_f1.fit(X_ds1, y_ds1)
probs_f1 = lr_f1.predict_proba(X_kaggle_sc)[:, 1]
pd.DataFrame({'id': test_ids, 'is_fraud': probs_f1}).to_csv(
    os.path.join(SUBMISSION_DIR, 'submission_pseudo_fulldata.csv'), index=False)

pseudo_rows_1 = test_raw.loc[p_mask_full].reset_index(drop=True)
np.savez_compressed(os.path.join(PROCESSED_DIR, 'dataset_pseudo.npz'),
                    X=pd.concat([train_raw_clean[raw_feature_cols],
                                 pseudo_rows_1[raw_feature_cols]], ignore_index=True).values,
                    y=y_ds1,
                    feature_names=np.array(raw_feature_cols),
                    train_indices=clean_indices,
                    test_indices=np.where(p_mask_full)[0])
print(f"\n  dataset_pseudo.npz: {len(y_ds1)} rows (pseudo: {n_pf})")

# ---- Dataset 2: relabel only ----
r_mask_full = (y_clean == 0) & (full_train_probs >= best_relabel_2)
n_rf = int(r_mask_full.sum())
y_ds2 = y_clean.copy()
y_ds2[r_mask_full] = 1

lr_f2 = make_lr()
lr_f2.fit(X_clean_sc, y_ds2)
probs_f2 = lr_f2.predict_proba(X_kaggle_sc)[:, 1]
pd.DataFrame({'id': test_ids, 'is_fraud': probs_f2}).to_csv(
    os.path.join(SUBMISSION_DIR, 'submission_relabel_fulldata.csv'), index=False)

np.savez_compressed(os.path.join(PROCESSED_DIR, 'dataset_relabel.npz'),
                    X=train_raw_clean[raw_feature_cols].values,
                    y=y_ds2,
                    feature_names=np.array(raw_feature_cols),
                    train_indices=clean_indices,
                    relabel_indices=clean_indices[r_mask_full])
print(f"  dataset_relabel.npz: {len(y_ds2)} rows (relabelled: {n_rf})")

# ---- Dataset 3: pseudo + relabel ----
p_mask_full3 = full_pseudo_probs >= best_pseudo_3
n_pf3 = int(p_mask_full3.sum())
r_mask_full3 = (y_clean == 0) & (full_train_probs >= best_relabel)
n_rf3 = int(r_mask_full3.sum())

y_ds3 = y_clean.copy()
y_ds3[r_mask_full3] = 1
if n_pf3 > 0:
    X_ds3 = np.vstack([X_clean_sc, X_kaggle_sc[p_mask_full3]])
    y_ds3 = np.concatenate([y_ds3, np.ones(n_pf3, dtype=int)])
else:
    X_ds3 = X_clean_sc.copy()

lr_f3 = make_lr()
lr_f3.fit(X_ds3, y_ds3)
probs_f3 = lr_f3.predict_proba(X_kaggle_sc)[:, 1]
pd.DataFrame({'id': test_ids, 'is_fraud': probs_f3}).to_csv(
    os.path.join(SUBMISSION_DIR, 'submission_pseudo_relabel_fulldata.csv'), index=False)

pseudo_rows_3 = test_raw.loc[p_mask_full3].reset_index(drop=True)
np.savez_compressed(os.path.join(PROCESSED_DIR, 'dataset_pseudo_relabel.npz'),
                    X=pd.concat([train_raw_clean[raw_feature_cols],
                                 pseudo_rows_3[raw_feature_cols]], ignore_index=True).values,
                    y=y_ds3,
                    feature_names=np.array(raw_feature_cols),
                    train_indices=clean_indices,
                    relabel_indices=clean_indices[r_mask_full3],
                    test_indices=np.where(p_mask_full3)[0])
print(f"  dataset_pseudo_relabel.npz: {len(y_ds3)} rows (pseudo: {n_pf3}, relabelled: {n_rf3})")

# ============================================================
# SUMMARY
# ============================================================
print(f"\n{'=' * 70}")
print("  SUMMARY")
print(f"{'=' * 70}")
print(f"""
  Prob generation: GLM+LGBM (num_leaves=4, init_score=LR logits)
  Submission model: LR

  TEST 1 (pseudo only):
    Best pseudo:     {best_pseudo_1}
    Mean val AUC:    {agg_1.iloc[0]['mean_auc']:.4f} ± {agg_1.iloc[0]['std_auc']:.4f}

  TEST 2 (relabel only):
    Best relabel:    {best_relabel_2}
    Mean val AUC:    {agg_2.iloc[0]['mean_auc']:.4f} ± {agg_2.iloc[0]['std_auc']:.4f}

  TEST 3 (pseudo + relabel):
    Best pseudo:     {best_pseudo_3}
    Best relabel:    {best_relabel}
    Mean val AUC:    {agg_3.iloc[0]['mean_auc']:.4f} ± {agg_3.iloc[0]['std_auc']:.4f}

  SUBMISSIONS (all LR):
    submission_pseudo.csv                  rank avg
    submission_relabel.csv                 rank avg
    submission_pseudo_relabel.csv          rank avg
    submission_pseudo_fulldata.csv         full data
    submission_relabel_fulldata.csv        full data
    submission_pseudo_relabel_fulldata.csv full data

  DATASETS (raw columns):
    dataset_pseudo.npz           {len(y_ds1)} rows
    dataset_relabel.npz          {len(y_ds2)} rows
    dataset_pseudo_relabel.npz   {len(y_ds3)} rows
""")
print(f"{'=' * 70}")