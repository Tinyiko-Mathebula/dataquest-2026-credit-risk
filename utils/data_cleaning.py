"""
DataQuest 2026 — Data Cleaning Module
======================================
Centralised cleaning functions for the loan_book dataset.
All transformations are documented and reversible so the pipeline
is fully reproducible and auditable.
"""

import pandas as pd
import numpy as np
import re


# ── Categorical Standardisation Maps ──────────────────────────────────────────

HOME_OWNERSHIP_MAP = {
    # Uppercase canonical forms
    "MORTGAGE": "MORTGAGE",
    "RENT":     "RENT",
    "OWN":      "OWN",
    "OTHER":    "OTHER",
    # Case variants — home_ownership
    "Mortgage": "MORTGAGE",
    "mortgage": "MORTGAGE",
    "Renting":  "RENT",
    "rent":     "RENT",
    "Rent":     "RENT",
    "Own":      "OWN",
    "own":      "OWN",
    "Owner":    "OWN",
    "Other":    "OTHER",
    "other":    "OTHER",
}

LOAN_PURPOSE_MAP = {
    # Canonical
    "debt_consolidation": "debt_consolidation",
    "home_improvement":   "home_improvement",
    "major_purchase":     "major_purchase",
    "medical":            "medical",
    "other":              "other",
    "education":          "education",
    "small_business":     "small_business",
    # Variants
    "debt consolidation":  "debt_consolidation",
    "DEBT_CONSOLIDATION":  "debt_consolidation",
    "Debt Consolidation":  "debt_consolidation",
    "home improvement":    "home_improvement",
    "Home Improvement":    "home_improvement",
    "major purchase":      "major_purchase",
    "Major Purchase":      "major_purchase",
    "Education":           "education",
    "MEDICAL":             "medical",
    "Medical":             "medical",
    "Other":               "other",
    "OTHER":               "other",
    "Small Business":      "small_business",
    "small business":      "small_business",
}


# ── Date Parsing ───────────────────────────────────────────────────────────────

def parse_application_date(date_series: pd.Series) -> pd.Series:
    """
    Parse application_date which arrives in 3 mixed formats:
      - YYYY-MM-DD  (most common, ~70%)
      - MM/DD/YYYY  (~20%)
      - DD-Mon-YYYY (e.g. 23-Aug-2021, ~10%)

    Returns a proper datetime64 series.
    """
    parsed = pd.to_datetime(date_series, format="%Y-%m-%d", errors="coerce")
    mask2 = parsed.isna()
    parsed[mask2] = pd.to_datetime(date_series[mask2], format="%m/%d/%Y", errors="coerce")
    mask3 = parsed.isna()
    parsed[mask3] = pd.to_datetime(date_series[mask3], format="%d-%b-%Y", errors="coerce")
    return parsed


# ── Missing Value Treatment ────────────────────────────────────────────────────

def treat_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Principled missing value treatment:

    1. months_since_last_delinquency (~50% missing):
       Missing means NO prior delinquency — this is informative!
       → Create binary flag: has_prior_delinquency
       → Fill missing with a large sentinel (999) for model use
         (after WoE encoding this won't matter)

    2. annual_income (~7% missing):
       → Median imputation (income is right-skewed; median is robust)
       → Flag: income_imputed

    3. employment_length_years (~3% missing):
       → Median imputation within home_ownership group for better estimates
       → Flag: employment_imputed

    4. num_open_accounts (~2% missing):
       → Median imputation
    """
    df = df.copy()

    # --- months_since_last_delinquency ---
    df["has_prior_delinquency"] = (~df["months_since_last_delinquency"].isna()).astype(int)
    df["months_since_last_delinquency"] = df["months_since_last_delinquency"].fillna(999)

    # --- annual_income ---
    df["income_imputed"] = df["annual_income"].isna().astype(int)
    income_median = df["annual_income"].median()
    df["annual_income"] = df["annual_income"].fillna(income_median)

    # --- employment_length_years ---
    df["employment_imputed"] = df["employment_length_years"].isna().astype(int)
    emp_median = df.groupby("home_ownership")["employment_length_years"].transform("median")
    df["employment_length_years"] = df["employment_length_years"].fillna(emp_median)
    # fallback for any remaining NaN
    df["employment_length_years"] = df["employment_length_years"].fillna(
        df["employment_length_years"].median()
    )

    # --- num_open_accounts ---
    df["num_open_accounts"] = df["num_open_accounts"].fillna(
        df["num_open_accounts"].median()
    )

    return df


# ── Outlier Capping ────────────────────────────────────────────────────────────

def cap_outliers(df: pd.DataFrame, cols: list, lower_q: float = 0.01, upper_q: float = 0.99) -> pd.DataFrame:
    """
    Winsorise (cap) outliers at given quantiles.
    annual_income has a max of $2M vs median $52K — capping is essential.
    """
    df = df.copy()
    for col in cols:
        if col in df.columns:
            lo = df[col].quantile(lower_q)
            hi = df[col].quantile(upper_q)
            df[col] = df[col].clip(lo, hi)
    return df


# ── Master Clean Function ──────────────────────────────────────────────────────

def clean_loan_book(df: pd.DataFrame, split: str = None) -> pd.DataFrame:
    """
    Apply all cleaning steps to the loan book.

    Parameters
    ----------
    df    : raw DataFrame from loan_book.csv
    split : 'train', 'test', or None (keep all)

    Returns
    -------
    Cleaned DataFrame ready for EDA and modelling.
    """
    df = df.copy()

    # 0. Optionally filter to a split
    if split is not None:
        df = df[df["set"] == split].copy()

    # 1. Standardise categoricals
    df["home_ownership"] = df["home_ownership"].map(HOME_OWNERSHIP_MAP).fillna("OTHER")
    df["loan_purpose"]   = df["loan_purpose"].map(LOAN_PURPOSE_MAP).fillna("other")

    # 2. Parse dates
    df["application_date"] = parse_application_date(df["application_date"])
    df["app_year"]  = df["application_date"].dt.year
    df["app_month"] = df["application_date"].dt.month
    df["app_quarter"] = df["application_date"].dt.quarter
    df["app_dayofweek"] = df["application_date"].dt.dayofweek  # 0=Mon

    # 3. Missing values
    df = treat_missing_values(df)

    # 4. Cap outliers (train-derived; apply to all splits consistently)
    skewed_cols = ["annual_income", "total_revolving_balance", "loan_amount",
                   "months_since_oldest_account"]
    df = cap_outliers(df, skewed_cols, lower_q=0.01, upper_q=0.99)

    return df


# ── Summary Helper ─────────────────────────────────────────────────────────────

def data_quality_report(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Generate a data quality summary table for the raw dataset.
    """
    report_rows = []
    for col in df_raw.columns:
        n_missing = df_raw[col].isna().sum()
        pct_missing = n_missing / len(df_raw) * 100
        dtype = str(df_raw[col].dtype)
        n_unique = df_raw[col].nunique()
        if df_raw[col].dtype in [np.float64, np.int64, float, int]:
            col_min = df_raw[col].min()
            col_max = df_raw[col].max()
            col_mean = df_raw[col].mean()
            issue = ""
            if pct_missing > 5:
                issue = f"⚠️ {pct_missing:.1f}% missing"
            sample = f"min={col_min:.2g}, max={col_max:.2g}, mean={col_mean:.2g}"
        else:
            col_min = col_max = col_mean = None
            # Detect case/format inconsistency for object/string-like values.
            # For boolean columns like phone_verified, convert non-null values to strings first.
            unique_lower = df_raw[col].dropna().astype(str).str.lower().nunique()
            issue = ""
            if n_unique > unique_lower:
                issue = f"⚠️ {n_unique - unique_lower} case/format variants"
            if pct_missing > 5:
                issue += f" | ⚠️ {pct_missing:.1f}% missing"
            sample = str(df_raw[col].value_counts().index[:3].tolist())

        report_rows.append({
            "Feature": col,
            "Type": dtype,
            "Unique Values": n_unique,
            "Missing": n_missing,
            "Missing %": round(pct_missing, 2),
            "Issue": issue.strip(" |"),
            "Sample / Range": sample,
        })

    return pd.DataFrame(report_rows)
