## [Credit Card Fraud Detection — Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11)

Predict the probability that a credit card transaction is fraudulent. 700k rows, 25 features, 1.67% fraud rate. Synthetic data generated from a hidden real-world fraud dataset.

## Metric

ROC-AUC (area under the Receiver Operating Characteristic curve). For every test row, you submit a probability between 0 and 1. Kaggle sorts all rows by your predicted probability and measures how well fraud ranks above non-fraud across every possible threshold. A perfect model scores 1.0. Random guessing scores 0.5. You submit raw probabilities — no thresholding, no binary labels.

```
id,is_fraud
699960,0.3
699961,0.9
699962,0.2
```

## Data

![Target Distribution](src/plots/eda/exp001_target_distribution.png)

- Train: 699,960 rows × 25 features + 1 target
- Test: 299,984 rows × 25 features
- Fraud rate: 1.67% (11,689 fraud cases)
- Feature types: 14 numeric, 5 categorical, 6 boolean

Key properties discovered during EDA:

The labels are close to a logistic formula. Logistic regression on raw features already scores 0.942 AUC. This means simple models beat complex ones — deep trees overfit, tiny trees and linear models win.

The data has generator fingerprints. `account_balance_usd` has only 43k distinct values in 700k rows. One value repeats 974 times. Repeated values carry their own fraud rates (0.87% to 2.46% among the top 10). The first decimal digit of `hours_since_last_txn` and `velocity_score` is not independent of the label — fraud rate varies 1.74x and 1.76x across digit values (chi-square p < 1e-57).

![Numeric Distributions](src/plots/eda/exp001_numeric_distributions.png)

![Fraud Rate by Numeric](src/plots/eda/exp001_fraud_rate_numeric.png)

![Categorical Distributions](src/plots/eda/exp001_categorical_distributions.png)

## Best Setup — 0.95002 Public / 0.94679 Private

### Architecture

7-member ensemble → fold-wise Logistic Regression stacker on member logits → averaged test predictions across 5 folds.

### The Seven Members

| Member | Architecture | Design | OOF |
|---|---|---|---|
| `glmboost_spline` | LR (C=0.1) → logit → 4-leaf LGBM on residual via init_score | base + one-hot + spline + TE | 0.94836 |
| `glmboost_lr` | LR (C=0.1) → logit → 4-leaf LGBM on residual via init_score | base + one-hot + TE | 0.94785 |
| `lgbm` | 4-leaf LGBM (num_leaves=4, max_depth=3), native categoricals | numeric + native cats + TE (239 cols) | 0.94716 |
| `spline` | StandardScaler → LogisticRegression(C=0.1, balanced) | base + one-hot + spline + TE | 0.94640 |
| `catboost` | CatBoostClassifier(depth=3, Bernoulli bootstrap, Logloss) | numeric + cat as string + TE | 0.94635 |
| `lr` | LogisticRegression(C=0.1, balanced) | base + one-hot + TE | 0.94511 |
| `tabpfn` | TabPFN-3.5, 24 raw columns, 50k context, 8 estimators | raw only | 0.94459 |

### Feature Engineering (FraudFeatureEngineerV2)

88 raw columns before encoding, expanding to 269 (plain LR) or 332 (spline GLM) design width.

| Group | Cols | What it is |
|---|---|---|
| base | 23 | 18 raw numerics + 5 categoricals |
| temporal | 2 | is_night (hour 0-5), is_weekend |
| interactions | 5 | risk_flag_count, cvv_x_merchant_risk, vpn_x_mismatch, new_merchant_x_high_risk, distance_per_hour |
| log | 5 | log1p of 5 skewed continuous columns |
| digits | 40 | Full decimal decomposition — ones, tens, hundreds, tenths, hundredths, cents, ndigits, leading digit for amount_usd and account_balance_usd |
| exact_keys | 5 | Exact value in integer cents (used as encoding keys) |
| counts | 5 | log1p frequency of each exact key over train+test combined |
| joint_keys | 3 | Pairwise categorical combinations, integer coded |

Target encoding: MEstimateTargetEncoder with smoothing strengths (5, 20, 100), 5 inner folds, applied to 53 key columns × 3 smoothing = 159 columns. Cross-fitted inside each fold's training rows only — never across the whole set. Leaky encoding inflates AUC to 0.981.

Spline block: 7 continuous columns (amount, balance, hours_since_last_txn, velocity, distance_from_home_km, merchant_risk_score, customer_age) expanded with SplineTransformer → 63 columns. Knots at quantiles. Lets a linear model bend to capture curvature.

One-hot: 35 columns from the 5 categoricals.

![Digit Key Fraud Rates](src/plots/eda/exp001_digit_keys_fraud_rate.png)

![Risk Flag Count](src/plots/eda/exp001_risk_flag_count_fraud_rate.png)

### Member Correlations (Spearman)

```
                glm_spl  glm_lr   lgbm   spline  catboost    lr
glmboost_spline  1.0000  0.9914  0.9779  0.9942  0.9541  0.9728
glmboost_lr      0.9914  1.0000  0.9797  0.9892  0.9630  0.9854
lgbm             0.9779  0.9797  1.0000  0.9740  0.9642  0.9598
spline           0.9942  0.9892  0.9740  1.0000  0.9547  0.9788
catboost         0.9541  0.9630  0.9642  0.9547  1.0000  0.9578
lr               0.9728  0.9854  0.9598  0.9788  0.9578  1.0000
```

CatBoost is the most decorrelated (0.954–0.964). spline and glmboost_spline are near-duplicates (0.9942) — the stacker handles this by subtracting one from the other.

### Stacker

```python
LogisticRegression(
    C=1.0, class_weight='balanced',
    solver='lbfgs', max_iter=1000, tol=1e-4, random_state=42,
)
```

Input: logit of each member's prediction — `log(p/(1-p))` with clipping at 1e-6. One stacker per fold. Fold k's stacker trains on the OOF predictions of the other four folds and predicts fold k. Test predictions from all five stackers are averaged.

### Stack Coefficients (5-member, OOF 0.94918, reparameterized)

| Member | Weight |
|---|---|
| spline | +1.216 |
| tabpfn | +0.483 |
| lgbm | +0.449 |
| resid_spline | +0.369 |
| catboost | +0.204 |

The original stack had glmboost_spline +2.765, spline −1.678 — the stacker expressing "1.09 × spline + 2.77 × residual" through an opposite-signed pair. Reparameterizing gives the same predictions with all-positive weights.

## Score Progression

![Score Progression](src/plots/score_progression.png)

| LB | Private | What |
|---|---|---|
| 0.92852 | 0.92779 | Decision Tree |
| 0.92769 | 0.92517 | XGBoost |
| 0.93507 | 0.93336 | Random Forest |
| 0.93840 | 0.93451 | LGBM baseline |
| 0.94025 | 0.93820 | LGBM + pseudo-labeling 0.75 |
| 0.94201 | 0.93753 | LR + fingerprints + digit keys |
| 0.94534 | 0.94147 | LR + target encoding |
| 0.94624 | 0.94312 | Spline GLM |
| 0.94753 | 0.94373 | GLM boost (LR base) |
| 0.94889 | 0.94471 | Tiny LGBM (4 leaves) |
| 0.94946 | 0.94545 | First stack (4 members) |
| 0.94985 | 0.94647 | Stack subsets (7 members) |
| **0.95002** | **0.94679** | **Final: tuned 7-member LR stack** |

Total improvement: +0.0215 LB. Jumped 258 positions on the final private leaderboard.

![Public vs Private](src/plots/public_vs_private.png)

The public board was unreliable. My best public file was my worst private one. Teams that tuned to public dropped hundreds of positions. The 2nd place finisher's best public score (0.95425) was their worst private submission (0.94859).

![Phase Scores](src/plots/phase_scores.png)

## Approaches Tested

### 1. Model Comparison (0.927 to 0.942)

Standard models on basic features. Decision Tree (0.929), Random Forest (0.935), LGBM (0.938), XGBoost (0.928). LR with fingerprint and digit key features hit 0.942 — beating every tree model. The data is nearly linear and the simplest model won.

### 2. Feature Engineering (0.942 to 0.945)

The biggest single leap came from target encoding — encoding each categorical value with its fraud rate, cross-fitted to avoid leakage. +0.0024. Before that, generator fingerprints (balance repeat counts, first decimal digits) added +0.0052. Count encoding and quantile binning added nothing — trees do both internally. Log transforms helped only for spline and NN models.

### 3. Spline Basis (0.945 to 0.946)

Expanding 7 continuous columns into piecewise cubic functions let the linear model bend. +0.0013 from one idea. This unlocked GLM boosting.

### 4. Tiny Trees (0.946 to 0.949)

4-leaf LGBM beat every larger configuration. The signal is simple — a tree with 4 leaves and depth 3 captures it without overfitting. Native categorical handling beat one-hot for tree models.

### 5. GLM Boosting (best single model)

Fit LR first, take its logit as `init_score`, fit 4-leaf LGBM on the residual. Trees only learn what the linear model missed. With spline base: OOF 0.94836. This is the best single model architecture.

### 6. Stacking (0.949 to 0.950)

Fold-wise logistic regression over member logits. 4 members (0.94946) → 7 members (0.94985). LB rose monotonically with member count. Linear stacker beats tree stacker (0.95002 vs 0.94964) — simpler meta-learner generalizes better.

### 7. What Didn't Work

**Pseudo-labeling:** For LR, adding confident test predictions as training data changed nothing (−0.0003). For LGBM, it gave +0.003 (trees learn new splits), but was superseded by better features and stacking.

**Relabeling:** Flipping training rows labeled 0 where the model predicts high fraud probability. Helped LGBM (+0.003) but not LR (0.000). Trees adapt to new labels; linear models don't.

**Outlier removal (IsolationForest):** Initially thought to help (+0.0006 on DT). But exp_017 proved no-OR was better on 5/5 folds and scoring on the cleaned subset inflated OOF by ~0.0036. All early comparisons were optimistic.

**Zero-fraud zones:** Finding feature combinations with zero training frauds and pushing matching test rows to the bottom. +0.0001 OOF but no LB transfer. Compound multi-condition zones overfit the training sample.

**Kernel approximation (Nystroem RBF):** Scored 0.926 standalone (−0.021). Even combined with full spline features it lost.

**SMOTE:** Broke with categorical/boolean features (creates `used_vpn = 0.6`). SMOTENC fixed interpolation but was too slow.

**LDA:** 0.927 vs LR's 0.946. Gaussian assumption fails on mixed-type data.

**Count encoding, quantile binning:** Zero lift for trees. Trees bin internally.

**Rank averaging vs probability averaging:** Spearman 0.99999997. Identical.

## Key Takeaways

1. **Test a dumb-simple model first.** I wasted time tuning deep LGBM before realizing logistic regression was already beating it. The data was nearly linear the whole time. If LR scores within 0.005 of your best model, the signal is simple — stop building complexity.

2. **Target encoding was worth more than everything else combined.** It gave +0.0024 when nothing else moved the needle. The catch: compute it inside each fold or you'll see fake 0.981 AUC and think you've solved the problem.

3. **Dig into the data for weird patterns.** Some balance values repeat hundreds of times with their own fraud rates. Digits after the decimal point correlate with the label. None of this is something a model finds on its own — you have to look.

4. **4 leaves beat 31.** I didn't believe it either until I tested it. A tiny tree captures what's actually there. A big tree memorizes noise and does worse on the leaderboard.

5. **Combine a linear model with a small tree.** Let LR handle the straight-line part and let tiny trees fix the leftovers. This beat both models individually and became my best single architecture.

6. **Keep your stacker simple.** I tried a tree-based stacker and it lost to plain logistic regression on the exact same inputs. Same lesson as #4 but one level up.

7. **The worst model in my ensemble was the most useful one.** CatBoost had the lowest individual score but the least overlap with other members. It earned its spot through diversity, not accuracy.

8. **Don't score yourself on cleaned data.** I was removing outliers and then evaluating on the cleaned subset. That inflated every number by about 0.0036. When I stopped, half my previous "improvements" disappeared.

9. **Pseudo-labeling is a dead end here.** I spent a lot of time on it. It helped trees a little and did nothing for LR. The real gains came from features and architecture, not from reshuffling labels.

10. **Don't look at the public leaderboard.** Seriously. My best public score was my worst private one. The 2nd place finisher said the same thing. Pick your submissions by CV score and trust the process.

## What Was Missed

- **Self-supervised pretraining on test rows.** The 2nd place's biggest single gain. Training a transformer to reconstruct masked features on train+test before fine-tuning on fraud prediction. Never tried.
- **GPT-2 tabular classifier.** One competitor's GPT-2 model was worth more than 70 tree/GLM variants in the community stack. Never tried.
- **Per-feature models (unpivoting).** Reshaping 700k×25 into 17.5M×1 and training per-feature models combined via odds. A different framing.
- **Community prediction pooling.** The 2nd place stacked 274 models including 135 public OOF predictions. Even weak models add value if errors are uncorrelated.
- **Forward selection with bootstrap tests (LAPS).** Building the ensemble one model at a time with statistical significance checks at each step.

If this were done again: start with target encoding and spline GLM, build the GLM-boost architecture first, use the same CV split as public notebooks to pool their predictions, stack everything with a linear meta-learner, and never look at the public leaderboard for model selection. Skip pseudo-labeling, relabeling, SMOTE, and outlier removal entirely.

## Project Structure

```
src/
  features.py          — FraudFeatureEngineerV2 (digits, fingerprints, target encoding, splines)
  models.py            — 8 model classes (GNB, KNN, XGBoost, LightGBM, RBF_NN, GenGaussianNB, KDE_NB)
  evaluation.py        — Evaluator (ROC curves, binary AUC, J scores, threshold sweeps)
  preprocessing.py     — DataSplitter, RandomUndersampler, SMOter, PCAReducer, PLSReducer
  submission.py        — Submitter
  tuning.py            — OptunaTuner, TuningPipeline

experiments/
  exp_001 — exp_009   — EDA, FE ablation, pseudo/relabel analysis, LDA comparison
  exp_010 — exp_018   — FE v2, spline GLM, tiny LGBM, GLM boost, stacking, OR test
  exp_020 — exp_026   — Stack boost, kernel test, stack subsets, tuning, final build

plots/
  eda/exp001_*.png     — 10 EDA plots
  score_progression.png
  public_vs_private.png
  phase_scores.png

data/processed/v2/    — fe_train.parquet, fe_test.parquet, y_clean.npy, folds.npy, tuned_params.json
models/               — trained model artifacts
submissions/          — Kaggle submission CSVs
```