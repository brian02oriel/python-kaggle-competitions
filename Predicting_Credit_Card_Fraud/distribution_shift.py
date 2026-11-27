import numpy as np
import pandas as pd


def get_shifted_features(
    train: pd.DataFrame,
    test: pd.DataFrame,
    mean_threshold: float = 0.1,
    std_ratio_threshold: float = 1.2,
    cat_threshold: float = 0.1,
    exclude: list | None = None,
    verbose: bool = True,
):
    """
    Find the features whose distribution changes too much between train and test.

    Numeric columns:
      - mean_shift = |mean_train - mean_test| / pooled_std   (standardized mean difference,
        so it is comparable across columns with different scales)
      - std_ratio  = max(std_train, std_test) / min(std_train, std_test)
      Flagged if mean_shift > mean_threshold OR std_ratio > std_ratio_threshold.

    Categorical / boolean columns:
      - tvd = total variation distance between category frequencies
        (0.5 * sum |p_train - p_test|, 0 = identical, 1 = no overlap)
      Flagged if tvd > cat_threshold.

    Returns
    -------
    shifted : list[str]          names of the flagged columns
    report  : pd.DataFrame       per-column stats, sorted with the worst shifts first
    """
    exclude = set(exclude or [])
    cols = [c for c in train.columns if c in test.columns and c not in exclude]

    rows = []
    for col in cols:
        tr, te = train[col].dropna(), test[col].dropna()

        if pd.api.types.is_numeric_dtype(tr) and not pd.api.types.is_bool_dtype(tr):
            m_tr, m_te = tr.mean(), te.mean()
            s_tr, s_te = tr.std(), te.std()
            pooled = np.sqrt((s_tr**2 + s_te**2) / 2)
            mean_shift = abs(m_tr - m_te) / pooled if pooled > 0 else 0.0
            lo, hi = sorted([s_tr, s_te])
            std_ratio = hi / lo if lo > 0 else (1.0 if hi == 0 else np.inf)
            shifted = mean_shift > mean_threshold or std_ratio > std_ratio_threshold
            rows.append({
                "feature": col, "kind": "numeric",
                "train_mean": m_tr, "test_mean": m_te,
                "train_std": s_tr, "test_std": s_te,
                "mean_shift": mean_shift, "std_ratio": std_ratio,
                "tvd": np.nan, "shifted": shifted,
            })
        else:
            p_tr = tr.astype(str).value_counts(normalize=True)
            p_te = te.astype(str).value_counts(normalize=True)
            p_tr, p_te = p_tr.align(p_te, fill_value=0)
            tvd = 0.5 * (p_tr - p_te).abs().sum()
            rows.append({
                "feature": col, "kind": "categorical",
                "mean_shift": np.nan, "std_ratio": np.nan,
                "tvd": tvd, "shifted": tvd > cat_threshold,
            })

    report = pd.DataFrame(rows).set_index("feature")
    # one comparable "severity" score per row, relative to its own threshold
    report["severity"] = np.fmax.reduce([
        report["mean_shift"] / mean_threshold,
        (report["std_ratio"] - 1) / (std_ratio_threshold - 1),
        report["tvd"] / cat_threshold,
    ])
    report = report.sort_values("severity", ascending=False)
    shifted = report.index[report["shifted"]].tolist()

    if verbose:
        print(f"{len(shifted)} of {len(report)} features shifted: {shifted}")

    return shifted, report
