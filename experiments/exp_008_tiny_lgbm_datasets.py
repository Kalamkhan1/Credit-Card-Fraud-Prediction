# experiments/exp_008_tiny_lgbm_datasets.py

import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
import lightgbm as lgb

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.features import FraudFeatureEngineer

# ============================================================
# CONFIG
# ============================================================
TRAIN_PATH = "E:/random/Credit-Card-Fraud_prediction/data/raw/train.csv"
TEST_PATH = "E:/random/Credit-Card-Fraud_prediction/data/raw/test.csv"

BASE_DIR = os.path.join(os.path.dirname(__file__), '..')
DATASET_DIR = os.path.join(BASE_DIR, 'data', 'processed', 'LR-Version')
SUBMISSION_DIR = os.path.join(BASE_DIR, 'submissions')
os.makedirs(SUBMISSION_DIR, exist_ok=True)

EXP = 'exp008'


# ============================================================
# HELPER — tiny leaves LGBM
# ============================================================
def train_predict(X_train, y_train, X_test, test_ids, filename):
    pos_w = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    model = lgb.LGBMClassifier(
        n_estimators=1000, num_leaves=4, max_depth=3,
        learning_rate=0.05, scale_pos_weight=pos_w,
        random_state=42, verbose=-1
    )
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]
    pd.DataFrame({'id': test_ids, 'is_fraud': probs}).to_csv(
        os.path.join(SUBMISSION_DIR, filename), index=False)
    print(f"  Saved: {filename}")
    print(f"    Train rows: {X_train.shape[0]}, fraud: {int(y_train.sum())}")


# ============================================================
# LOAD + FE
# ============================================================
print("=" * 60)
print("  LOAD + FEATURE ENGINEERING")
print("=" * 60)

train_raw = pd.read_csv(TRAIN_PATH)
test_raw = pd.read_csv(TEST_PATH)
test_ids = test_raw['id'].values

fe = FraudFeatureEngineer()
X_df = fe.fit_transform(train_raw, test_raw)
X_test_df = fe.transform(test_raw)

X_np = X_df.values.astype(np.float64)
X_kaggle_np = X_test_df.values.astype(np.float64)
y_np = train_raw['is_fraud'].astype(int).values

print(f"Train: {X_np.shape}, Test: {X_kaggle_np.shape}")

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
# 1. BASELINE
# ============================================================
print(f"\n{'=' * 60}")
print(f"  {EXP}_01: BASELINE (tiny LGBM, num_leaves=4)")
print(f"{'=' * 60}")
train_predict(X_clean, y_clean, X_kaggle_np, test_ids,
              f'{EXP}_01_baseline_tinylgbm.csv')

# ============================================================
# 2. PSEUDO
# ============================================================
print(f"\n{'=' * 60}")
print(f"  {EXP}_02: TINY LGBM on dataset_pseudo")
print(f"{'=' * 60}")

data = np.load(os.path.join(DATASET_DIR, 'dataset_pseudo.npz'), allow_pickle=True)
y_ds = data['y']
test_indices = data['test_indices']

X_ds = np.vstack([X_clean, X_kaggle_np[test_indices]])
print(f"  Pseudo rows added: {len(test_indices)}")
train_predict(X_ds, y_ds, X_kaggle_np, test_ids,
              f'{EXP}_02_pseudo_tinylgbm.csv')

# ============================================================
# 3. RELABEL
# ============================================================
print(f"\n{'=' * 60}")
print(f"  {EXP}_03: TINY LGBM on dataset_relabel")
print(f"{'=' * 60}")

data = np.load(os.path.join(DATASET_DIR, 'dataset_relabel.npz'), allow_pickle=True)
y_ds = data['y']

n_flipped = int((y_ds != y_clean).sum())
print(f"  Rows relabelled: {n_flipped}")
train_predict(X_clean, y_ds, X_kaggle_np, test_ids,
              f'{EXP}_03_relabel_tinylgbm.csv')

# ============================================================
# 4. PSEUDO + RELABEL
# ============================================================
print(f"\n{'=' * 60}")
print(f"  {EXP}_04: TINY LGBM on dataset_pseudo_relabel")
print(f"{'=' * 60}")

data = np.load(os.path.join(DATASET_DIR, 'dataset_pseudo_relabel.npz'), allow_pickle=True)
y_ds = data['y']
test_indices = data['test_indices']

X_ds = np.vstack([X_clean, X_kaggle_np[test_indices]])
n_flipped = int((y_ds[:len(y_clean)] != y_clean).sum())

print(f"  Pseudo rows added: {len(test_indices)}")
print(f"  Rows relabelled:   {n_flipped}")
train_predict(X_ds, y_ds, X_kaggle_np, test_ids,
              f'{EXP}_04_pseudo_relabel_tinylgbm.csv')

# ============================================================
# SUMMARY
# ============================================================
print(f"\n{'=' * 60}")
print("  SUMMARY")
print(f"{'=' * 60}")
print(f"""
  4 submissions (tiny LGBM: num_leaves=4, max_depth=3, lr=0.05, n_est=1000):

  {EXP}_01_baseline_tinylgbm.csv          clean data, original labels
  {EXP}_02_pseudo_tinylgbm.csv            clean data + pseudo fraud
  {EXP}_03_relabel_tinylgbm.csv           clean data + relabelled rows
  {EXP}_04_pseudo_relabel_tinylgbm.csv    clean data + pseudo + relabelled

  Compare with exp007 (deep LGBM: num_leaves=31, max_depth=8):
    exp007_01 baseline:         0.93790
    exp007_02 pseudo:           0.94098
    exp007_03 relabel:          0.94088
    exp007_04 pseudo+relabel:   not uploaded yet

  Compare with LR:
    baseline_lr:                0.94201
    pseudo_lr:                  0.94171
    relabel_lr:                 0.94202
    pseudo+relabel_lr:          0.94201
""")
print(f"{'=' * 60}")