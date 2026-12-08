"""Undersample training rows without positives for a multi-label classifier.

Call after splitting and after converting U/blank labels to NaN. Every row
positive for any configured label is retained. The requested ratio applies
to rows without positives versus rows positive for at least one label. It does
not guarantee that each individual label becomes balanced.
"""

import warnings

import numpy as np
import pandas as pd


def _label_values(table, label_columns):
    columns = list(label_columns)
    if not columns:
        raise ValueError("Provide at least one label column")
    values = table.loc[:, columns].astype(float)
    invalid = values.notna() & ~values.isin([0.0, 1.0])
    if invalid.any().any():
        raise ValueError("Labels must be 0, 1 or NaN; convert U and blanks first")
    return values


def label_summary(table, label_columns=("step_free", "grab_bar")):
    """Return the positive, negative and unknown counts for each label."""
    values = _label_values(table, label_columns)
    return pd.DataFrame({
        "label": values.columns,
        "positive": values.eq(1).sum().to_numpy(),
        "negative": values.eq(0).sum().to_numpy(),
        "unknown": values.isna().sum().to_numpy(),
    })


def undersample_negatives(
    train_table,
    label_columns=("step_free", "grab_bar"),
    negative_ratio=1.0,
    seed=42,
    target_label=None,
):
    """Keep all positive rows and randomly limit rows without positives.

    negative_ratio=1 keeps at most one row without positives for every row
    positive for any label. Candidates include 0/0, 0/NaN, NaN/0 and NaN/NaN.
    Unknown labels remain unknown and masked. Input rows and files are untouched.
    The returned table preserves metadata and receives a new RangeIndex.

    Set target_label to cap that label's negative/positive ratio instead.
    Positives for ALL configured labels remain protected, so a requested
    cap can be infeasible. In that case, warn and keep only the protected
    negatives for the target label. Unknown target labels are retained.
    Always call on the original training split, before augmentation.
    """
    if not np.isfinite(negative_ratio) or negative_ratio <= 0:
        raise ValueError("negative_ratio must be a positive finite number")
    values = _label_values(train_table, label_columns)
    has_positive = values.eq(1).any(axis=1).to_numpy()
    negative_only = ~has_positive
    positive_count = int(has_positive.sum())
    if positive_count == 0:
        raise ValueError("Training data has no positives for the configured labels")

    if target_label is not None:
        if target_label not in values.columns:
            raise ValueError("target_label must be in label_columns")
        target_positive = values[target_label].eq(1).to_numpy()
        target_negative = values[target_label].eq(0).to_numpy()
        n_positive = int(target_positive.sum())
        if n_positive == 0:
            raise ValueError(f"No positive training examples for {target_label}")
        desired = int(n_positive * negative_ratio)
        protected_negative = target_negative & has_positive
        protected_count = int(protected_negative.sum())
        candidates = np.flatnonzero(target_negative & ~has_positive)
        count = min(len(candidates), max(0, desired - protected_count))
        rng = np.random.default_rng(seed)
        sampled = rng.choice(candidates, size=count, replace=False)
        keep = ~target_negative | has_positive
        keep[sampled] = True
        if protected_count > desired:
            warnings.warn(
                f"Cannot reach {target_label} negative_ratio={negative_ratio}: "
                f"{protected_count} negatives are positives for another label "
                f"and must be retained. Minimum achievable ratio is "
                f"{protected_count / n_positive:.3f}.",
                UserWarning,
                stacklevel=2,
            )
        return train_table.iloc[np.flatnonzero(keep)].copy().reset_index(drop=True)

    candidates = np.flatnonzero(negative_only)
    negative_count = min(len(candidates), int(positive_count * negative_ratio))
    rng = np.random.default_rng(seed)
    sampled = rng.choice(candidates, size=negative_count, replace=False)
    protected = np.flatnonzero(has_positive)
    selected = np.sort(np.concatenate([protected, sampled]))
    return train_table.iloc[selected].copy().reset_index(drop=True)
