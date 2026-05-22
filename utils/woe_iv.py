"""
DataQuest 2026 — Weight of Evidence (WoE) & Information Value (IV)
===================================================================
Credit-industry standard feature encoding and selection technique.

WoE Formula:
    WoE_i = ln( P(Bads_i) / P(Goods_i) )
          = ln( (Bads_i / Total_Bads) / (Goods_i / Total_Goods) )

Information Value:
    IV = Σ_i [ (P(Bads_i) - P(Goods_i)) × WoE_i ]

IV Interpretation Guide (industry standard):
    < 0.02  : Useless
    0.02–0.1: Weak
    0.1–0.3 : Medium
    0.3–0.5 : Strong
    > 0.5   : Suspiciously strong (possible data leakage)
"""

import pandas as pd
import numpy as np


# ── Core WoE / IV Calculation ─────────────────────────────────────────────────

def compute_woe_iv(
    df: pd.DataFrame,
    feature: str,
    target: str = "default_flag",
    bins: int = 10,
    min_bin_size: float = 0.01,
) -> pd.DataFrame:
    """
    Compute WoE and IV for a single feature.

    For numeric features, auto-bins into quantile-based buckets.
    For categorical features, groups by unique values.

    Parameters
    ----------
    df           : DataFrame containing feature and target
    feature      : column name to analyse
    target       : binary target (1 = bad/default, 0 = good)
    bins         : number of bins for numeric features
    min_bin_size : minimum fraction of records per bin (merges tiny bins)

    Returns
    -------
    DataFrame with columns: Bin, Count, Bads, Goods, Bad_Rate,
                            Dist_Bads, Dist_Goods, WoE, IV_contribution
    """
    df_work = df[[feature, target]].dropna(subset=[feature])

    total_bads  = df_work[target].sum()
    total_goods = len(df_work) - total_bads

    if total_bads == 0 or total_goods == 0:
        raise ValueError(f"Target has no variation in column '{feature}' slice.")

    # ── Bin the feature ───────────────────────────────────────────────────────
    is_numeric = pd.api.types.is_numeric_dtype(df_work[feature])

    if is_numeric:
        # Use quantile-based bins; handle duplicate edges gracefully
        try:
            df_work["_bin"] = pd.qcut(df_work[feature], q=bins, duplicates="drop")
        except Exception:
            df_work["_bin"] = pd.cut(df_work[feature], bins=bins)
    else:
        df_work["_bin"] = df_work[feature].astype(str)

    # ── Aggregate per bin ─────────────────────────────────────────────────────
    agg = (
        df_work.groupby("_bin", observed=True)[target]
        .agg(Count="count", Bads="sum")
        .reset_index()
    )
    agg.columns = ["Bin", "Count", "Bads"]
    agg["Goods"] = agg["Count"] - agg["Bads"]
    agg["Bad_Rate"] = agg["Bads"] / agg["Count"]

    # ── Merge tiny bins into "Other" to avoid log(0) ─────────────────────────
    threshold = min_bin_size * len(df_work)
    tiny = agg["Count"] < threshold
    if tiny.any() and not tiny.all():
        other_bads  = agg.loc[tiny, "Bads"].sum()
        other_goods = agg.loc[tiny, "Goods"].sum()
        other_count = agg.loc[tiny, "Count"].sum()
        agg = agg[~tiny].copy()
        if other_count > 0:
            other_row = pd.DataFrame([{
                "Bin": "Other / Rare",
                "Count": other_count,
                "Bads": other_bads,
                "Goods": other_goods,
                "Bad_Rate": other_bads / other_count,
            }])
            agg = pd.concat([agg, other_row], ignore_index=True)

    # ── Add small constant to avoid log(0) ───────────────────────────────────
    eps = 0.5
    agg["Dist_Bads"]  = (agg["Bads"]  + eps) / (total_bads  + eps * len(agg))
    agg["Dist_Goods"] = (agg["Goods"] + eps) / (total_goods + eps * len(agg))
    agg["WoE"]        = np.log(agg["Dist_Bads"] / agg["Dist_Goods"])
    agg["IV_contribution"] = (agg["Dist_Bads"] - agg["Dist_Goods"]) * agg["WoE"]

    return agg


def compute_iv(
    df: pd.DataFrame,
    feature: str,
    target: str = "default_flag",
    bins: int = 10,
) -> float:
    """Return the scalar Information Value for a feature."""
    try:
        woe_table = compute_woe_iv(df, feature, target, bins=bins)
        return float(woe_table["IV_contribution"].sum())
    except Exception:
        return np.nan


def iv_all_features(
    df: pd.DataFrame,
    features: list,
    target: str = "default_flag",
    bins: int = 10,
) -> pd.DataFrame:
    """
    Compute IV for all features and return a ranked summary table.

    Returns
    -------
    DataFrame sorted by IV descending, with a Predictive_Power label.
    """
    results = []
    for f in features:
        iv = compute_iv(df, f, target, bins=bins)
        results.append({"Feature": f, "IV": iv})

    result_df = pd.DataFrame(results).sort_values("IV", ascending=False).reset_index(drop=True)

    def label(iv):
        if pd.isna(iv):   return "N/A"
        if iv < 0.02:     return "Useless"
        if iv < 0.10:     return "Weak"
        if iv < 0.30:     return "Medium"
        if iv < 0.50:     return "Strong"
        return "Suspicious (check for leakage)"

    result_df["Predictive Power"] = result_df["IV"].apply(label)
    result_df["IV"] = result_df["IV"].round(4)
    return result_df


# ── WoE Encoding for Modelling ────────────────────────────────────────────────

class WoEEncoder:
    """
    Fit WoE encoding tables on training data, then apply to any split.
    Stores the WoE mapping so it can be applied consistently.
    """

    def __init__(self, bins: int = 10):
        self.bins = bins
        self._maps: dict = {}       # feature -> {bin_label: WoE}
        self._cut_bins: dict = {}   # feature -> cut bin edges (numeric only)
        self._is_numeric: dict = {} # feature -> bool

    def fit(self, df: pd.DataFrame, features: list, target: str = "default_flag"):
        """Fit WoE tables on training data."""
        for feat in features:
            is_num = pd.api.types.is_numeric_dtype(df[feat])
            self._is_numeric[feat] = is_num

            woe_table = compute_woe_iv(df, feat, target, bins=self.bins)
            self._maps[feat] = dict(zip(woe_table["Bin"].astype(str),
                                        woe_table["WoE"]))

            if is_num:
                # Store quantile cut points so we can bin new data consistently
                try:
                    _, cut_edges = pd.qcut(df[feat].dropna(), q=self.bins,
                                          retbins=True, duplicates="drop")
                    self._cut_bins[feat] = cut_edges
                except Exception:
                    _, cut_edges = pd.cut(df[feat].dropna(), bins=self.bins,
                                         retbins=True)
                    self._cut_bins[feat] = cut_edges

        return self

    def transform(self, df: pd.DataFrame, features: list) -> pd.DataFrame:
        """Apply fitted WoE encoding. Returns new columns named {feat}_woe."""
        df_out = df.copy()
        for feat in features:
            if feat not in self._maps:
                raise ValueError(f"Feature '{feat}' not in fitted encoder.")

            if self._is_numeric.get(feat, False):
                edges = self._cut_bins.get(feat)
                if edges is not None:
                    binned = pd.cut(df_out[feat], bins=edges, include_lowest=True)
                else:
                    binned = pd.cut(df_out[feat], bins=self.bins)
                bin_labels = binned.astype(str)
            else:
                bin_labels = df_out[feat].astype(str)

            df_out[f"{feat}_woe"] = bin_labels.map(self._maps[feat]).fillna(0.0)

        return df_out

    def fit_transform(self, df, features, target="default_flag"):
        return self.fit(df, features, target).transform(df, features)
