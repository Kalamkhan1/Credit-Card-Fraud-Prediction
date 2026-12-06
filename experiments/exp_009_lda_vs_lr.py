# experiments/exp_009_lda_vs_lr.py

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import IsolationForest
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.features import FraudFeatureEngineer

# ============================================================
# CONFIG
# ============================================================
TRAIN_PATH = "E:/random/Credit-Card-Fraud_prediction/data/raw/train.csv"
TEST_PATH = "E:/random/Credit-Card-Fraud_prediction/data/raw/test.csv"

# ============================================================
# LOAD + FE
# ============================================================
print("=" * 60)
print("  LOAD + FEATURE ENGINEERING")
print("=" * 60)

train_raw = pd.read_csv(TRAIN_PATH)
test_raw = pd.read_csv(TEST_PATH)

fe = FraudFeatureEngineer()
X_df = fe.fit_transform(train_raw, test_raw)

X_np = X_df.values.astype(np.float64)
y_np = train_raw['is_fraud'].astype(int).values

print(f"Train: {X_np.shape}")

# ============================================================
# OUTLIER REMOVAL
# ============================================================
print(f"\n{'=' * 60}")
print("  OUTLIER REMOVAL")
print(f"{'=' * 60}")

mask_legit = y_np == 0
mask_fraud = y_np == 1

iso = IsolationForest(n_estimators=200, contamination=0.02,
                       random_state=42, n_jobs=-1)
iso.fit(X_np[mask_legit])
keep = iso.predict(X_np[mask_legit]) == 1

X_clean = np.vstack([X_np[mask_legit][keep], X_np[mask_fraud]])
y_clean = np.concatenate([y_np[mask_legit][keep], y_np[mask_fraud]])

print(f"Clean: {X_clean.shape[0]} (fraud: {int(y_clean.sum())})")

# ============================================================
# 5-FOLD CV: LDA vs LR
# ============================================================
print(f"\n{'=' * 60}")
print("  5-FOLD CV: LDA vs LR")
print(f"{'=' * 60}")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

auc_lr = []
auc_lda = []
oof_lr = np.zeros(len(y_clean))
oof_lda = np.zeros(len(y_clean))

for fold, (tr_idx, val_idx) in enumerate(skf.split(X_clean, y_clean), 1):
    X_tr, X_val = X_clean[tr_idx], X_clean[val_idx]
    y_tr, y_val = y_clean[tr_idx], y_clean[val_idx]

    sc = StandardScaler()
    X_tr_sc = sc.fit_transform(X_tr)
    X_val_sc = sc.transform(X_val)

    # LR
    lr = LogisticRegression(
        C=0.1, l1_ratio=0, class_weight='balanced',
        solver='lbfgs', max_iter=2000, random_state=42
    )
    lr.fit(X_tr_sc, y_tr)
    lr_val = lr.predict_proba(X_val_sc)[:, 1]
    lr_auc = roc_auc_score(y_val, lr_val)
    auc_lr.append(lr_auc)
    oof_lr[val_idx] = lr_val

    # LDA
    lda = LinearDiscriminantAnalysis(solver='svd')
    lda.fit(X_tr_sc, y_tr)
    lda_val = lda.predict_proba(X_val_sc)[:, 1]
    lda_auc = roc_auc_score(y_val, lda_val)
    auc_lda.append(lda_auc)
    oof_lda[val_idx] = lda_val

    print(f"  Fold {fold}: LR={lr_auc:.4f}  LDA={lda_auc:.4f}  diff={lda_auc-lr_auc:+.4f}")

# ============================================================
# RESULTS
# ============================================================
print(f"\n{'=' * 60}")
print("  RESULTS")
print(f"{'=' * 60}")

print(f"\n  {'Model':<15} {'Mean AUC':>10} {'Std':>8} {'OOF AUC':>10}")
print(f"  {'-' * 45}")
print(f"  {'LR':<15} {np.mean(auc_lr):>10.4f} {np.std(auc_lr):>8.4f} "
      f"{roc_auc_score(y_clean, oof_lr):>10.4f}")
print(f"  {'LDA':<15} {np.mean(auc_lda):>10.4f} {np.std(auc_lda):>8.4f} "
      f"{roc_auc_score(y_clean, oof_lda):>10.4f}")

# Correlation
rho, pval = spearmanr(oof_lr, oof_lda)
print(f"\n  Spearman rank correlation (LR vs LDA): {rho:.4f}")

diff = np.abs(oof_lr - oof_lda)
print(f"  Mean |LR - LDA|: {diff.mean():.4f}")
print(f"  Max  |LR - LDA|: {diff.max():.4f}")

# ============================================================
# RANK BLEND SWEEP (OOF only)
# ============================================================
print(f"\n{'=' * 60}")
print("  RANK BLEND SWEEP (on OOF predictions)")
print(f"{'=' * 60}")

oof_lr_ranks = rankdata(oof_lr) / len(oof_lr)
oof_lda_ranks = rankdata(oof_lda) / len(oof_lda)

best_w, best_auc = 0.5, 0

for w in np.arange(0, 1.01, 0.05):
    blend = w * oof_lr_ranks + (1 - w) * oof_lda_ranks
    blend_auc = roc_auc_score(y_clean, blend)
    label = f"LR {w:.0%} + LDA {1-w:.0%}"
    marker = ' <-- best' if blend_auc > best_auc else ''
    if blend_auc > best_auc:
        best_auc = blend_auc
        best_w = w
    print(f"  {label:<25} AUC={blend_auc:.4f}{marker}")

print(f"\n  Best blend: LR {best_w:.0%} + LDA {1-best_w:.0%} → OOF AUC={best_auc:.4f}")
print(f"  Pure LR OOF:   {roc_auc_score(y_clean, oof_lr):.4f}")
print(f"  Pure LDA OOF:  {roc_auc_score(y_clean, oof_lda):.4f}")

# ============================================================
# SUMMARY
# ============================================================
print(f"\n{'=' * 60}")
print("  INTERPRETATION")
print(f"{'=' * 60}")
print(f"""
  Spearman rho = {rho:.4f}

  If rho > 0.95: LDA and LR rank rows almost identically
                 → blending won't help much
                 → pick whichever is better alone

  If rho < 0.90: They disagree on edge cases
                 → blending could gain +0.0005-0.001
                 → use the blend when you get more submissions

  LDA vs LR mean AUC: {np.mean(auc_lda):.4f} vs {np.mean(auc_lr):.4f}
  Difference:         {np.mean(auc_lda)-np.mean(auc_lr):+.4f}
""")
print(f"{'=' * 60}")