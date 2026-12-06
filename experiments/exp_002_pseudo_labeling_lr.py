# experiments/exp_002_pseudo_labeling_lr.py


"""
Experiment 002: Pseudo-labeling threshold analysis with Logistic Regression.
20 seeds × 7 thresholds. Error category tracking. Aggregated threshold selection.

Usage:
    python experiments/exp_002_pseudo_labeling_lr.py
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# ============================================================
# 1. LOAD DATA
# ============================================================
print("Loading data...")
df = pd.read_csv("E:/random/Credit-Card-Fraud_prediction/data/raw/train.csv")
test_data = pd.read_csv("E:/random/Credit-Card-Fraud_prediction/data/raw/test.csv")
print(f"Train: {df.shape}, Test: {test_data.shape}")

# ============================================================
# 2. BUILD FEATURES (positive-lift FE + digit keys, NO hour_sin/cos)
# ============================================================
print("\nBuilding features...")


def build_features(d):
    d = d.copy()

    # Temporal (no sin/cos)
    hour = d['time_of_day_hour']
    d['is_night'] = hour.isin(range(6)).astype(int)
    d['is_weekend'] = d['day_of_week'].isin([5, 6]).astype(int)

    # Ratios & interactions
    d['distance_per_hour'] = d['distance_from_home_km'] / (d['hours_since_last_txn'] + 0.01)
    d['cvv_x_merchant_risk'] = d['cvv_retry_count'] * d['merchant_risk_score']
    d['vpn_x_mismatch'] = d['used_vpn'].astype(int) * d['ip_country_mismatch'].astype(int)
    d['new_merchant_x_high_risk'] = d['is_new_merchant'].astype(int) * (d['merchant_risk_score'] > 40).astype(int)

    # Aggregation
    d['risk_flag_count'] = (
        d['used_vpn'].astype(int) +
        d['ip_country_mismatch'].astype(int) +
        d['billing_shipping_mismatch'].astype(int) +
        d['is_foreign_transaction'].astype(int) +
        d['is_new_merchant'].astype(int) +
        d['is_ai_generated_scam_attempt'].astype(int)
    )
    return d


def extract_digits(series, prefix):
    """Extract every digit position as its own column."""
    result = pd.DataFrame(index=series.index)
    int_part = series.astype(int)
    dec_part = round((series % 1) * 100).astype(int)
    max_digits = len(str(int_part.max()))
    for i in range(max_digits):
        result[f'{prefix}_digit_{i}'] = (int_part // (10 ** i)) % 10
    result[f'{prefix}_tenths'] = dec_part // 10
    result[f'{prefix}_hundredths'] = dec_part % 10
    result[f'{prefix}_leading'] = int_part.astype(str).str[0].astype(int)
    return result


train = build_features(df)
test = build_features(test_data)

# Digit keys
amt_digits_tr = extract_digits(train['amount_usd'], 'amt')
amt_digits_te = extract_digits(test['amount_usd'], 'amt')
bal_digits_tr = extract_digits(train['account_balance_usd'], 'bal')
bal_digits_te = extract_digits(test['account_balance_usd'], 'bal')

train = pd.concat([train, amt_digits_tr, bal_digits_tr], axis=1)
test = pd.concat([test, amt_digits_te, bal_digits_te], axis=1)

print(f"Train after FE: {train.shape}")
print(f"Test after FE:  {test.shape}")

# ============================================================
# 3. ONE-HOT ENCODE (combined train + test)
# ============================================================
cat_cols = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']
combined = pd.concat([train.drop('is_fraud', axis=1), test], axis=0, ignore_index=True)

for col in cat_cols:
    freq_order = combined[col].value_counts().index.tolist()
    combined[col] = pd.Categorical(combined[col], categories=freq_order)

combined = pd.get_dummies(combined, columns=cat_cols)
bool_cols = combined.select_dtypes(include='bool').columns
combined[bool_cols] = combined[bool_cols].astype(int)

# ============================================================
# 4. DROP + PREPARE
# ============================================================
n_train = len(train)
drop_cols = ['id', 'time_of_day_hour']
X_all = combined.drop(columns=drop_cols)

X = X_all.iloc[:n_train].reset_index(drop=True)
X_kaggle = X_all.iloc[n_train:].reset_index(drop=True)
test_ids = test_data['id'].values
y = train['is_fraud'].astype(int).reset_index(drop=True)

print(f"\nX: {X.shape}, y: {y.shape}, X_kaggle: {X_kaggle.shape}")
print(f"Features: {X.shape[1]}")

# Convert to numpy for speed
X_np = X.values.astype(np.float64)
X_kaggle_np = X_kaggle.values.astype(np.float64)
y_np = y.values.astype(int)

# ============================================================
# 5. RUN EXPERIMENT
# ============================================================
THRESHOLDS = [0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
N_SEEDS = 20
SEEDS = list(range(42, 42 + N_SEEDS))

print(f"\n{'='*70}")
print(f"  PSEUDO-LABELING THRESHOLD ANALYSIS (LR)")
print(f"  {N_SEEDS} seeds × {len(THRESHOLDS)} thresholds")
print(f"{'='*70}")

all_results = []

for seed_idx, seed in enumerate(SEEDS):
    print(f"\n--- Seed {seed} ({seed_idx+1}/{N_SEEDS}) ---")

    # a. Stratified split
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_np, y_np, test_size=0.2, random_state=seed, stratify=y_np
    )

    # b. StandardScaler on X_tr only
    sc = StandardScaler()
    X_tr_sc = sc.fit_transform(X_tr)
    X_val_sc = sc.transform(X_val)
    X_kag_sc = sc.transform(X_kaggle_np)

    # c. Baseline LR
    lr_base = LogisticRegression(
        C=0.1, l1_ratio=0, class_weight='balanced',
        solver='lbfgs', max_iter=2000, random_state=42
    )
    lr_base.fit(X_tr_sc, y_tr)

    # d. Predict val
    baseline_val_probs = lr_base.predict_proba(X_val_sc)[:, 1]
    baseline_auc = roc_auc_score(y_val, baseline_val_probs)
    baseline_pred = (baseline_val_probs >= 0.5).astype(int)

    # e. Predict kaggle (for pseudo labels)
    pseudo_probs = lr_base.predict_proba(X_kag_sc)[:, 1]

    n_above_05 = (pseudo_probs >= 0.5).sum()
    print(f"  Baseline AUC: {baseline_auc:.4f}")
    print(f"  Kaggle rows >= 0.5: {n_above_05}")

    # g. Test each threshold
    for thresh in THRESHOLDS:
        mask = pseudo_probs >= thresh
        n_added = int(mask.sum())

        if n_added == 0:
            all_results.append({
                'seed': seed, 'threshold': thresh,
                'n_added': 0, 'baseline_auc': baseline_auc,
                'pseudo_auc': baseline_auc, 'lift': 0.0,
                'fixed': 0, 'broke': 0, 'both_wrong': 0, 'both_right': 0
            })
            continue

        # ii. Augment
        X_aug = np.vstack([X_tr_sc, X_kag_sc[mask]])
        y_aug = np.concatenate([y_tr, np.ones(n_added, dtype=int)])

        # iii. Train LR on augmented
        lr_pseudo = LogisticRegression(
            C=0.1, l1_ratio=0, class_weight='balanced',
            solver='lbfgs', max_iter=2000, random_state=42
        )
        lr_pseudo.fit(X_aug, y_aug)

        # iv. Predict val
        pseudo_val_probs = lr_pseudo.predict_proba(X_val_sc)[:, 1]
        pseudo_auc = roc_auc_score(y_val, pseudo_val_probs)
        pseudo_pred = (pseudo_val_probs >= 0.5).astype(int)

        # vi. Error analysis
        base_correct = (baseline_pred == y_val)
        pseu_correct = (pseudo_pred == y_val)

        fixed = int((~base_correct & pseu_correct).sum())        # baseline wrong, pseudo right
        broke = int((base_correct & ~pseu_correct).sum())        # baseline right, pseudo wrong
        both_wrong = int((~base_correct & ~pseu_correct).sum())  # both wrong
        both_right = int((base_correct & pseu_correct).sum())    # both right

        # vii. Record
        all_results.append({
            'seed': seed, 'threshold': thresh,
            'n_added': n_added, 'baseline_auc': baseline_auc,
            'pseudo_auc': pseudo_auc, 'lift': pseudo_auc - baseline_auc,
            'fixed': fixed, 'broke': broke,
            'both_wrong': both_wrong, 'both_right': both_right
        })

    print(f"  Done. Baseline: {baseline_auc:.4f}")

# ============================================================
# 6. AGGREGATE
# ============================================================
print(f"\n{'='*80}")
print("  AGGREGATED RESULTS PER THRESHOLD")
print(f"{'='*80}")

results_df = pd.DataFrame(all_results)

agg = results_df.groupby('threshold').agg(
    mean_pseudo_auc=('pseudo_auc', 'mean'),
    std_pseudo_auc=('pseudo_auc', 'std'),
    mean_baseline_auc=('baseline_auc', 'mean'),
    mean_lift=('lift', 'mean'),
    mean_added=('n_added', 'mean'),
    total_fixed=('fixed', 'sum'),
    total_broke=('broke', 'sum'),
    mean_fixed=('fixed', 'mean'),
    mean_broke=('broke', 'mean'),
    n_seeds=('seed', 'count'),
).reset_index()

# Win count: which threshold wins per seed
winners = results_df.loc[results_df.groupby('seed')['pseudo_auc'].idxmax()]
win_counts = winners['threshold'].value_counts()
agg['win_count'] = agg['threshold'].map(win_counts).fillna(0).astype(int)

# Fix/break ratio
agg['fix_break_ratio'] = agg['total_fixed'] / agg['total_broke'].replace(0, 1)

# Sort by mean AUC
agg = agg.sort_values('mean_pseudo_auc', ascending=False).reset_index(drop=True)

# Print table
print(f"\n{'='*110}")
print(f"{'Rank':<5} {'Thresh':<8} {'MeanAUC':>9} {'StdAUC':>8} {'MeanLift':>9} "
      f"{'MeanAdd':>9} {'Fixed':>8} {'Broke':>8} {'F/B':>6} {'Wins':>6}")
print(f"{'='*110}")
for i, row in agg.iterrows():
    marker = ' <-- BEST' if i == 0 else ''
    print(f"{i+1:<5} {row['threshold']:<8.2f} {row['mean_pseudo_auc']:>9.4f} "
          f"{row['std_pseudo_auc']:>8.4f} {row['mean_lift']:>+9.4f} "
          f"{row['mean_added']:>9.1f} {row['total_fixed']:>8} "
          f"{row['total_broke']:>8} {row['fix_break_ratio']:>6.2f} "
          f"{row['win_count']:>6}{marker}")
print(f"{'='*110}")

# Baseline for reference
mean_baseline = results_df.groupby('threshold')['baseline_auc'].mean().iloc[0]
print(f"\n  Mean baseline AUC (all seeds): {mean_baseline:.4f}")

# ============================================================
# 7. PER-SEED DETAIL FOR BEST THRESHOLD
# ============================================================
best_thresh = agg.iloc[0]['threshold']
print(f"\n{'='*70}")
print(f"  PER-SEED DETAIL FOR BEST THRESHOLD = {best_thresh}")
print(f"{'='*70}")
detail = results_df[results_df['threshold'] == best_thresh].copy()
detail = detail.sort_values('seed')
print(f"\n{'Seed':<6} {'BaseAUC':>9} {'PseudoAUC':>10} {'Lift':>8} "
      f"{'Added':>7} {'Fixed':>7} {'Broke':>7} {'F/B':>6}")
print(f"{'-'*62}")
for _, row in detail.iterrows():
    fb = row['fixed'] / max(row['broke'], 1)
    print(f"{row['seed']:<6} {row['baseline_auc']:>9.4f} "
          f"{row['pseudo_auc']:>10.4f} {row['lift']:>+8.4f} "
          f"{row['n_added']:>7} {row['fixed']:>7} {row['broke']:>7} {fb:>6.2f}")

print(f"\n  Mean lift: {detail['lift'].mean():+.4f}")
print(f"  Std lift:  {detail['lift'].std():.4f}")
print(f"  Avg F/B:   {detail['fixed'].sum() / max(detail['broke'].sum(), 1):.2f}")

# ============================================================
# 8. FINAL RECOMMENDATION
# ============================================================
print(f"\n{'='*70}")
print(f"  RECOMMENDATION")
print(f"{'='*70}")
best = agg.iloc[0]
print(f"  Best threshold:    {best['threshold']}")
print(f"  Mean AUC:          {best['mean_pseudo_auc']:.4f} ± {best['std_pseudo_auc']:.4f}")
print(f"  Mean lift:         {best['mean_lift']:+.4f}")
print(f"  Fix/Break ratio:   {best['fix_break_ratio']:.2f}")
print(f"  Win count:         {best['win_count']}/{N_SEEDS} seeds")
print(f"  Avg rows added:    {best['mean_added']:.0f}")
print(f"{'='*70}")