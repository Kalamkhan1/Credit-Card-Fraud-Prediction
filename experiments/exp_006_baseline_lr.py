# experiments/exp_006_baseline_lr.py

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import IsolationForest
from scipy.stats import rankdata

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.features import FraudFeatureEngineer

# Load + FE
train_raw = pd.read_csv("E:/random/Credit-Card-Fraud_prediction/data/raw/train.csv")
test_raw = pd.read_csv("E:/random/Credit-Card-Fraud_prediction/data/raw/test.csv")

fe = FraudFeatureEngineer()
X_df = fe.fit_transform(train_raw, test_raw)
X_test_df = fe.transform(test_raw)

y_np = train_raw['is_fraud'].astype(int).values
test_ids = test_raw['id'].values
X_np = X_df.values.astype(np.float64)
X_kaggle_np = X_test_df.values.astype(np.float64)
n_test = len(test_ids)

# Outlier removal
mask_legit = y_np == 0
mask_fraud = y_np == 1

iso = IsolationForest(n_estimators=200, contamination=0.02, random_state=42, n_jobs=-1)
iso.fit(X_np[mask_legit])
keep = iso.predict(X_np[mask_legit]) == 1

X_clean = np.vstack([X_np[mask_legit][keep], X_np[mask_fraud]])
y_clean = np.concatenate([y_np[mask_legit][keep], y_np[mask_fraud]])

print(f"Clean: {X_clean.shape[0]} (fraud: {int(y_clean.sum())})")

# 20 seeds — LR on train split only, rank average
SEEDS = list(range(42, 62))
N = 20
rank_sums = np.zeros(n_test)

for si, seed in enumerate(SEEDS):
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_clean, y_clean, test_size=0.2, random_state=seed, stratify=y_clean
    )
    sc = StandardScaler()
    X_tr_sc = sc.fit_transform(X_tr)
    X_kag_sc = sc.transform(X_kaggle_np)

    lr = LogisticRegression(
        C=0.1, l1_ratio=0, class_weight='balanced',
        solver='lbfgs', max_iter=2000, random_state=42
    )
    lr.fit(X_tr_sc, y_tr)
    probs = lr.predict_proba(X_kag_sc)[:, 1]
    rank_sums += (rankdata(probs) - 1) / (n_test - 1)

    print(f"  Seed {seed} ({si+1}/{N})")

rank_avg = rank_sums / N

sub = pd.DataFrame({'id': test_ids, 'is_fraud': rank_avg})
sub.to_csv("submissions/submission_baseline_lr.csv", index=False)
print(f"\nSaved: submission_baseline_lr.csv")