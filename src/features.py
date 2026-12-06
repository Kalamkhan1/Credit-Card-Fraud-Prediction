# srcpython
# src/features.py
from __future__ import annotations

import pandas as pd
import numpy as np


class FraudFeatureEngineer:
    """
    Feature engineering for credit card fraud detection (S6E11).

    Features created:
        Temporal:       is_night, is_weekend
        Interactions:   cvv_x_merchant_risk, vpn_x_mismatch, new_merchant_x_high_risk
        Aggregation:    risk_flag_count
        Ratios:         distance_per_hour
        Digit keys:     amt_digit_0..N, amt_tenths, amt_hundredths, amt_leading
                        bal_digit_0..N, bal_tenths, bal_hundredths, bal_leading
        Fingerprints:   balance_repeat_count, hours_first_decimal, velocity_first_decimal
        One-hot:        merchant_category, card_type, auth_method, channel, device_type

    Dropped:
        id, is_fraud (target), time_of_day_hour (used for FE, then removed)

    NOT included (tested negative or zero lift):
        hour_sin, hour_cos, auth_method interactions, merchant_risk x category
        spend_vs_balance, foreign_x_distance, count encoding, quantile binning

    Usage:
        fe = FraudFeatureEngineer()
        X_train = fe.fit_transform(train_df, test_df)
        X_test  = fe.transform(test_df)

        # y = train_df['is_fraud'].astype(int)
    """

    CAT_COLS = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']
    DROP_COLS = ['id', 'is_fraud', 'time_of_day_hour']

    def __init__(self, drop_cols=None):
        self.drop_cols = drop_cols if drop_cols is not None else list(self.DROP_COLS)
        self.cat_cols = list(self.CAT_COLS)

        # learned state
        self._balance_value_counts = None
        self._cat_categories = None
        self._amt_max_digits = None
        self._bal_max_digits = None
        self._fitted = False

    # ================================================================
    # PUBLIC API
    # ================================================================

    def fit(self, train_df, test_df=None):
        """
        Learn all mappings from training data.
        Pass test_df to align one-hot categories and digit key columns.
        """
        # balance repeat count — train only (test is unseen)
        self._balance_value_counts = train_df['account_balance_usd'].value_counts().to_dict()

        # one-hot categories — combined train+test so columns match
        if test_df is not None:
            combined = pd.concat(
                [train_df[self.cat_cols], test_df[self.cat_cols]], ignore_index=True
            )
        else:
            combined = train_df[self.cat_cols]

        self._cat_categories = {}
        for col in self.cat_cols:
            self._cat_categories[col] = combined[col].value_counts().index.tolist()

        # digit key max_digits — use combined max so train/test produce same columns
        amt_max = train_df['amount_usd'].max()
        bal_max = train_df['account_balance_usd'].max()
        if test_df is not None:
            amt_max = max(amt_max, test_df['amount_usd'].max())
            bal_max = max(bal_max, test_df['account_balance_usd'].max())

        self._amt_max_digits = len(str(int(amt_max)))
        self._bal_max_digits = len(str(int(bal_max)))

        self._fitted = True
        return self

    def transform(self, df):
        """Apply all feature engineering. Returns DataFrame with raw + engineered + one-hot."""
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")

        d = df.copy()

        d = self._add_temporal(d)
        d = self._add_interactions(d)
        d = self._add_digit_keys(d)
        d = self._add_fingerprints(d)
        d = self._one_hot_encode(d)
        d = self._drop_columns(d)

        return d

    def fit_transform(self, train_df, test_df=None):
        """Fit on train_df (and optionally test_df for alignment), then transform train_df."""
        self.fit(train_df, test_df)
        return self.transform(train_df)

    # ================================================================
    # FEATURE GROUPS
    # ================================================================

    @staticmethod
    def _add_temporal(d):
        hour = d['time_of_day_hour']
        d['is_night'] = hour.isin(range(6)).astype(int)
        d['is_weekend'] = d['day_of_week'].isin([5, 6]).astype(int)
        return d

    @staticmethod
    def _add_interactions(d):
        d['distance_per_hour'] = (
            d['distance_from_home_km'] / (d['hours_since_last_txn'] + 0.01)
        )
        d['cvv_x_merchant_risk'] = d['cvv_retry_count'] * d['merchant_risk_score']
        d['vpn_x_mismatch'] = (
            d['used_vpn'].astype(int) * d['ip_country_mismatch'].astype(int)
        )
        d['new_merchant_x_high_risk'] = (
            d['is_new_merchant'].astype(int) * (d['merchant_risk_score'] > 40).astype(int)
        )
        d['risk_flag_count'] = (
            d['used_vpn'].astype(int)
            + d['ip_country_mismatch'].astype(int)
            + d['billing_shipping_mismatch'].astype(int)
            + d['is_foreign_transaction'].astype(int)
            + d['is_new_merchant'].astype(int)
            + d['is_ai_generated_scam_attempt'].astype(int)
        )
        return d

    def _add_digit_keys(self, d):
        amt = self._extract_digits(d['amount_usd'], 'amt', self._amt_max_digits)
        bal = self._extract_digits(d['account_balance_usd'], 'bal', self._bal_max_digits)
        d = pd.concat([d, amt, bal], axis=1)
        return d

    @staticmethod
    def _extract_digits(series, prefix, max_digits):
        """
        Extract every digit position as its own column.

        For amount_usd = 1234.56:
            amt_digit_0 = 4 (ones), amt_digit_1 = 3 (tens),
            amt_digit_2 = 2 (hundreds), amt_digit_3 = 1 (thousands),
            amt_tenths = 5, amt_hundredths = 6, amt_leading = 1
        """
        result = pd.DataFrame(index=series.index)

        int_part = series.astype(int)
        dec_part = round((series % 1) * 100).astype(int)

        for i in range(max_digits):
            result[f'{prefix}_digit_{i}'] = (int_part // (10 ** i)) % 10

        result[f'{prefix}_tenths'] = dec_part // 10
        result[f'{prefix}_hundredths'] = dec_part % 10
        result[f'{prefix}_leading'] = int_part.astype(str).str[0].astype(int)

        return result

    def _add_fingerprints(self, d):
        """
        Generator fingerprints.

        1. balance_repeat_count: how many times each account_balance_usd value
           appears in training data. Repeated values carry their own fraud rate.

        2. hours_first_decimal: first decimal digit of hours_since_last_txn.
           Fraud rate varies 1.74x across digit values (chi-sq p < 1e-57).

        3. velocity_first_decimal: first decimal digit of velocity_score.
           Fraud rate varies 1.76x across digit values (chi-sq p < 1e-57).
        """
        # repeat count (train mapping, test values default to 1)
        d['balance_repeat_count'] = (
            d['account_balance_usd']
            .map(self._balance_value_counts)
            .fillna(1)
            .astype(int)
        )

        # first decimal digits
        d['hours_first_decimal'] = (d['hours_since_last_txn'] * 10).astype(int) % 10
        d['velocity_first_decimal'] = (d['velocity_score'] * 10).astype(int) % 10

        return d

    def _one_hot_encode(self, d):
        """Frequency-ordered one-hot encoding using pre-fit categories."""
        for col in self.cat_cols:
            d[col] = pd.Categorical(d[col], categories=self._cat_categories[col])

        d = pd.get_dummies(d, columns=self.cat_cols)

        bool_cols = d.select_dtypes(include='bool').columns
        d[bool_cols] = d[bool_cols].astype(int)

        return d

    def _drop_columns(self, d):
        cols_to_drop = [c for c in self.drop_cols if c in d.columns]
        return d.drop(columns=cols_to_drop)

    # ================================================================
    # UTILITY
    # ================================================================

    def feature_names(self):
        """Return list of output column names. Call after transform()."""
        return self._last_output_columns

    def summary(self):
        """Print what this engineer produces."""
        print(f"FraudFeatureEngineer")
        print(f"  Categorical cols: {self.cat_cols}")
        print(f"  Drop cols:        {self.drop_cols}")
        print(f"  amt_max_digits:   {self._amt_max_digits}")
        print(f"  bal_max_digits:   {self._bal_max_digits}")
        print(f"  Fitted:           {self._fitted}")




class FraudFeatureEngineerV2:
    """
    Feature engineering for Kaggle Playground S6E11 (credit card fraud).

    Returns a DataFrame. Never returns .values, never touches the target.

    Groups (toggle in __init__, select with select()):
        temporal      is_night, is_weekend
        interactions  risk_flag_count, cvv_x_merchant_risk, vpn_x_mismatch,
                      new_merchant_x_high_risk, distance_per_hour
        log           log1p of the 5 skewed continuous columns
        digits        full decimal decomposition of the continuous columns
        exact_keys    exact-value keys in integer cents -- NOT encoded here
        counts        log1p frequency of each exact key over train+test
        joint_keys    pairwise categorical combinations, integer coded
        one_hot       frequency-ordered one-hot of the 5 categoricals
        base          whatever survives the drop list

    Target encoding is deliberately NOT done here. It needs labels and must be
    cross-fitted inside each CV fold. See src/encoding.py.

    Usage:
        fe = FraudFeatureEngineerV2()
        df_train = fe.fit_transform(train_df, test_df)
        df_test  = fe.transform(test_df)

        fe.select('base', 'temporal', 'interactions')   # column list
        fe.groups                                        # group -> columns
        fe.numeric_cols, fe.cat_cols, fe.key_cols        # block selectors

        # LGBM with native categoricals:
        fe = FraudFeatureEngineerV2(one_hot=False)
        df_train = fe.fit_transform(train_df, test_df)
        lgbm_frame = df_train[fe.select('base', 'temporal', 'interactions',
                                        'log', 'digits', 'counts') + fe.cat_cols]
    """

    CAT_COLS = ['merchant_category', 'card_type', 'auth_method',
                'channel', 'device_type']

    BOOL_COLS = ['is_foreign_transaction', 'is_new_merchant', 'used_vpn',
                 'ip_country_mismatch', 'billing_shipping_mismatch',
                 'is_ai_generated_scam_attempt']

    DROP_COLS = ['id', 'is_fraud', 'time_of_day_hour']

    # continuous columns that get digit keys / exact keys / log transforms
    DEFAULT_CONTINUOUS = ['amount_usd', 'account_balance_usd',
                          'hours_since_last_txn', 'velocity_score',
                          'distance_from_home_km']

    # short prefixes so column names stay readable
    DIGIT_PREFIXES = {
        'amount_usd': 'amt',
        'account_balance_usd': 'bal',
        'hours_since_last_txn': 'hrs',
        'velocity_score': 'vel',
        'distance_from_home_km': 'dist',
        'merchant_risk_score': 'mrs',
        'customer_age': 'cage',
        'card_age_months': 'cage_m',
    }

    DEFAULT_JOINT_PAIRS = [
        ('card_type', 'channel'),
        ('auth_method', 'device_type'),
        ('merchant_category', 'channel'),
    ]

    # ------------------------------------------------------------------
    # INIT
    # ------------------------------------------------------------------

    def __init__(
        self,
        temporal=True,
        interactions=True,
        log_transforms=True,
        digit_keys=True,
        exact_keys=True,
        key_counts=True,
        joint_keys=True,
        one_hot=True,
        drop_hour=True,
        continuous_cols=None,
        joint_key_pairs=None,
        max_joint_cardinality=100_000,
        drop_cols=None,
    ):
        self.temporal = temporal
        self.interactions = interactions
        self.log_transforms = log_transforms
        self.digit_keys = digit_keys
        self.exact_keys = exact_keys
        self.key_counts = key_counts
        self.joint_keys = joint_keys
        self.one_hot = one_hot
        self.drop_hour = drop_hour
        self.max_joint_cardinality = max_joint_cardinality

        self.continuous_cols = list(continuous_cols or self.DEFAULT_CONTINUOUS)
        self.joint_key_pairs = list(joint_key_pairs or self.DEFAULT_JOINT_PAIRS)

        self.drop_cols = list(drop_cols) if drop_cols is not None \
            else [c for c in self.DROP_COLS
                  if not (c == 'time_of_day_hour' and not drop_hour)]

        self.cat_cols = list(self.CAT_COLS)
        self.bool_cols = list(self.BOOL_COLS)

        # learned state
        self._cat_categories = {}
        self._cat_codes = {}
        self._digit_max = {}
        self._key_counts = {}
        self._fitted = False

        # populated by transform()
        self.groups = {}
        self.numeric_cols = []
        self.key_cols = []
        self.one_hot_cols = []
        self.spline_cols = []
        self._last_output_columns = []

    # ------------------------------------------------------------------
    # FIT
    # ------------------------------------------------------------------

    def fit(self, train_df, test_df=None):
        """
        Learn categories, digit widths and key frequencies.

        Pass test_df so one-hot columns, digit widths and key counts are
        aligned across train and test. Key counts use train+test combined:
        they involve no labels, so this is not leakage, and it makes the
        test-time counts consistent with train-time.
        """
        combined = pd.concat(
            [train_df, test_df] if test_df is not None else [train_df],
            ignore_index=True, sort=False,
        )

        # categorical categories + integer codes
        self._cat_categories = {}
        self._cat_codes = {}
        for col in self.cat_cols:
            vc = combined[col].value_counts()
            cats = vc.index.tolist()
            self._cat_categories[col] = cats
            self._cat_codes[col] = {v: i for i, v in enumerate(cats)}

        # digit widths per continuous column
        self._digit_max = {}
        for col in self.continuous_cols:
            if col not in combined.columns:
                continue
            mx = float(np.nanmax(combined[col].to_numpy(dtype=np.float64)))
            self._digit_max[col] = max(len(str(int(max(mx, 0.0)))), 1)

        # exact-key frequencies
        self._key_counts = {}
        if self.key_counts:
            for col in self.continuous_cols:
                if col not in combined.columns:
                    continue
                key = pd.Series(self._key_series(combined[col]))
                self._key_counts[col] = key.value_counts().to_dict()


        self._fitted = True
        return self

    # ------------------------------------------------------------------
    # TRANSFORM
    # ------------------------------------------------------------------

    def transform(self, df):
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")

        d = df.copy()

        for c in self.bool_cols:
            if c in d.columns:
                d[c] = d[c].astype(np.int8)

        blocks = []
        groups = {}

        def add(name, frame):
            if frame is None or frame.shape[1] == 0:
                return
            groups[name] = list(frame.columns)
            blocks.append(frame)

        if self.temporal:
            add('temporal', self._temporal(d))
        if self.interactions:
            add('interactions', self._interactions(d))
        if self.log_transforms:
            add('log', self._logs(d))
        if self.digit_keys:
            add('digits', self._digits(d))
        if self.exact_keys:
            add('exact_keys', self._exact(d))
        if self.key_counts:
            add('counts', self._counts(d))
        if self.joint_keys:
            add('joint_keys', self._joints(d))

        if blocks:
            d = pd.concat([d] + blocks, axis=1)

        d, one_hot_cols = self._encode_cats(d)
        d = self._drop(d)

        used = {c for cols in groups.values() for c in cols}
        used |= set(one_hot_cols)
        groups['one_hot'] = one_hot_cols
        groups['base'] = [c for c in d.columns if c not in used]

        self.groups = groups
        self.one_hot_cols = one_hot_cols
        self._last_output_columns = list(d.columns)
        self._derive_column_sets(d)
        return d

    def fit_transform(self, train_df, test_df=None):
        self.fit(train_df, test_df)
        return self.transform(train_df)

    # ------------------------------------------------------------------
    # BLOCKS
    # ------------------------------------------------------------------

    @staticmethod
    def _temporal(d):
        hour = d['time_of_day_hour']
        return pd.DataFrame({
            'is_night': hour.isin(range(6)).astype(np.int8),
            'is_weekend': d['day_of_week'].isin([5, 6]).astype(np.int8),
        }, index=d.index)

    @staticmethod
    def _interactions(d):
        return pd.DataFrame({
            'distance_per_hour': (
                d['distance_from_home_km'] / (d['hours_since_last_txn'] + 0.01)
            ).astype(np.float32),
            'cvv_x_merchant_risk': (
                d['cvv_retry_count'] * d['merchant_risk_score']
            ).astype(np.float32),
            'vpn_x_mismatch': (
                d['used_vpn'].astype(np.int8) * d['ip_country_mismatch'].astype(np.int8)
            ),
            'new_merchant_x_high_risk': (
                d['is_new_merchant'].astype(np.int8)
                * (d['merchant_risk_score'] > 40).astype(np.int8)
            ),
            'risk_flag_count': (
                d['used_vpn'].astype(np.int8)
                + d['ip_country_mismatch'].astype(np.int8)
                + d['billing_shipping_mismatch'].astype(np.int8)
                + d['is_foreign_transaction'].astype(np.int8)
                + d['is_new_merchant'].astype(np.int8)
                + d['is_ai_generated_scam_attempt'].astype(np.int8)
            ),
        }, index=d.index)

    def _logs(self, d):
        out = {}
        for col in self.continuous_cols:
            if col in d.columns:
                out[f'log_{col}'] = np.log1p(
                    d[col].to_numpy(dtype=np.float64).clip(min=0)
                ).astype(np.float32)
        return pd.DataFrame(out, index=d.index) if out else None

    def _digits(self, d):
        frames = []
        for col in self.continuous_cols:
            if col not in d.columns or col not in self._digit_max:
                continue
            prefix = self.DIGIT_PREFIXES.get(col, col[:4])
            frames.append(self._digit_frame(d[col], prefix, self._digit_max[col]))
        return pd.concat(frames, axis=1) if frames else None

    @staticmethod
    def _digit_frame(series, prefix, max_digits):
        """
        Full decimal decomposition. For amount_usd = 1234.56:
            amt_digit_0 = 4 (ones), amt_digit_1 = 3, amt_digit_2 = 2,
            amt_digit_3 = 1, amt_tenths = 5, amt_hundredths = 6,
            amt_cents = 56, amt_leading = 1, amt_ndigits = 4
        """
        x = series.to_numpy(dtype=np.float64)
        total = np.rint(x * 100.0).astype(np.int64)      # exact value in cents
        int_part = total // 100
        cents = total % 100

        out = {}
        for i in range(max_digits):
            out[f'{prefix}_digit_{i}'] = ((int_part // (10 ** i)) % 10).astype(np.int8)

        ndigits = np.floor(np.log10(np.maximum(int_part, 1))).astype(np.int64) + 1

        out[f'{prefix}_tenths'] = (cents // 10).astype(np.int8)
        out[f'{prefix}_hundredths'] = (cents % 10).astype(np.int8)
        out[f'{prefix}_cents'] = cents.astype(np.int16)
        out[f'{prefix}_ndigits'] = ndigits.astype(np.int8)
        out[f'{prefix}_leading'] = (int_part // (10 ** (ndigits - 1))).astype(np.int8)
        return pd.DataFrame(out, index=series.index)

    @staticmethod
    def _key_series(series):
        """Exact value as an integer number of cents."""
        return np.rint(series.to_numpy(dtype=np.float64) * 100.0).astype(np.int64)

    def _exact(self, d):
        out = {}
        for col in self.continuous_cols:
            if col in d.columns:
                out[f'{col}_key'] = self._key_series(d[col])
        return pd.DataFrame(out, index=d.index) if out else None

    def _counts(self, d):
        out = {}
        for col in self.continuous_cols:
            if col not in d.columns or col not in self._key_counts:
                continue
            counts = pd.Series(self._key_series(d[col]), index=d.index) \
                .map(self._key_counts[col]).fillna(1.0)
            out[f'{col}_key_n'] = np.log1p(counts.to_numpy(dtype=np.float64)) \
                .astype(np.float32)
        return pd.DataFrame(out, index=d.index) if out else None

    def _joints(self, d):
        out = {}
        for a, b in self.joint_key_pairs:
            if a not in d.columns or b not in d.columns:
                continue
            ca = d[a].map(self._cat_codes[a]).fillna(-1).astype(np.int32)
            cb = d[b].map(self._cat_codes[b]).fillna(-1).astype(np.int32)
            out[f'{a}__{b}'] = (ca * 1000 + cb).astype(np.int32)
        return pd.DataFrame(out, index=d.index) if out else None

    # ------------------------------------------------------------------
    # ENCODING / DROP / SETS
    # ------------------------------------------------------------------

    def _encode_cats(self, d):
        for col in self.cat_cols:
            d[col] = pd.Categorical(d[col], categories=self._cat_categories[col])

        if not self.one_hot:
            return d, []

        d = pd.get_dummies(d, columns=self.cat_cols)
        bool_cols = d.select_dtypes(include='bool').columns
        if len(bool_cols):
            d[bool_cols] = d[bool_cols].astype(np.int8)

        prefixes = tuple(f'{c}_' for c in self.cat_cols)
        oh = [c for c in d.columns if c.startswith(prefixes)]
        return d, oh

    def _drop(self, d):
        return d.drop(columns=[c for c in self.drop_cols if c in d.columns])

    def _derive_column_sets(self, d):
        """Block selectors for downstream design builders."""
        digits = self.groups.get('digits', [])
        exact = self.groups.get('exact_keys', [])
        joints = self.groups.get('joint_keys', [])
        counts = self.groups.get('counts', [])

        numeric = []
        for c in d.columns:
            if c in exact or c in joints:
                continue
            if pd.api.types.is_numeric_dtype(d[c]):
                numeric.append(c)
        self.numeric_cols = numeric

        # everything a target encoder should treat as a category
        self.key_cols = (list(self.cat_cols) + digits + exact + joints)

        # smooth-continuous block for SplineTransformer
        self.spline_cols = [c for c in self.continuous_cols
                            if c in d.columns and c not in exact]

    # ------------------------------------------------------------------
    # UTILITY
    # ------------------------------------------------------------------

    def select(self, *group_names):
        """Column list for the named groups, in the order given."""
        cols = []
        for g in group_names:
            if g not in self.groups:
                raise KeyError(f"unknown group {g!r}; have {sorted(self.groups)}")
            cols.extend(self.groups[g])
        return cols

    def feature_names(self):
        return list(self._last_output_columns)

    def summary(self):
        n = len(self._last_output_columns)
        print("FraudFeatureEngineerV2")
        print(f"  flags: temporal={self.temporal} interactions={self.interactions} "
              f"log={self.log_transforms} digits={self.digit_keys} "
              f"exact={self.exact_keys} counts={self.key_counts} "
              f"joints={self.joint_keys} one_hot={self.one_hot}")
        print(f"  continuous_cols: {self.continuous_cols}")
        print(f"  total output columns: {n}")
        if self.groups:
            for g, cols in self.groups.items():
                print(f"    {g:<14} {len(cols):>4}")
        print(f"  numeric_cols: {len(self.numeric_cols)}  "
              f"key_cols: {len(self.key_cols)}  "
              f"spline_cols: {len(self.spline_cols)}")


        