"""
data_simulation.py
Synthetic user-level dataset generator for A/B testing simulation.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def generate_base_users(
    n_users: int = 20000,
    experiment_start: str = "2024-01-01",
    experiment_days: int = 30,
    seed: int = 42
) -> pd.DataFrame:
    """Generate base user population with demographic/acquisition features."""
    rng = np.random.default_rng(seed)

    user_ids = np.arange(1, n_users + 1)

    countries = rng.choice(
        ["US", "IN", "UK", "BR", "DE"], size=n_users, p=[0.40, 0.25, 0.15, 0.10, 0.10]
    )
    devices = rng.choice(["mobile", "desktop"], size=n_users, p=[0.65, 0.35])
    channels = rng.choice(
        ["organic", "paid", "referral"], size=n_users, p=[0.50, 0.35, 0.15]
    )

    start_date = datetime.strptime(experiment_start, "%Y-%m-%d")
    day_offsets = rng.integers(0, experiment_days, size=n_users)
    signup_dates = [start_date + timedelta(days=int(d)) for d in day_offsets]

    df = pd.DataFrame({
        "user_id": user_ids,
        "country": countries,
        "device": devices,
        "acquisition_channel": channels,
        "signup_date": signup_dates
    })
    return df


def add_historical_behavior(df: pd.DataFrame, seed: int = 43) -> pd.DataFrame:
    """Add pre-experiment behavioral covariates: historical_spend and historical_sessions."""
    rng = np.random.default_rng(seed)
    n = len(df)

    historical_spend = rng.lognormal(mean=3.2, sigma=1.0, size=n)
    historical_sessions = rng.negative_binomial(n=4, p=0.3, size=n)

    df = df.copy()
    df["historical_spend"] = np.round(historical_spend, 2)
    df["historical_sessions"] = historical_sessions
    return df


def assign_treatment(df: pd.DataFrame, seed: int = 44) -> pd.DataFrame:
    """Randomly assign control/treatment and compute heterogeneous treatment effects."""
    rng = np.random.default_rng(seed)
    n = len(df)

    df = df.copy()
    df["experiment_group"] = rng.choice(["control", "treatment"], size=n, p=[0.5, 0.5])

    engagement_score = (df["historical_sessions"] - df["historical_sessions"].min()) / (
        df["historical_sessions"].max() - df["historical_sessions"].min()
    )

    base_effect = 0.25
    heterogeneity = -0.15 * engagement_score
    individual_effect = base_effect + heterogeneity

    noise = rng.normal(0, 0.03, size=n)
    individual_effect = individual_effect + noise

    df["treatment_effect"] = np.where(
        df["experiment_group"] == "treatment", individual_effect, 0.0
    )
    return df


def generate_outcomes_v2(df: pd.DataFrame, seed: int = 45) -> pd.DataFrame:
    """
    Generate conversion, retention, and revenue outcomes.
    Revenue amount (for converters) scales with historical engagement,
    giving CUPED a genuine covariate signal to exploit.
    """
    rng = np.random.default_rng(seed)
    n = len(df)
    df = df.copy()

    log_odds = -1.5
    device_effect = np.where(df["device"] == "mobile", -0.20, 0.0)
    channel_effect = df["acquisition_channel"].map({
        "organic": 0.0, "paid": 0.15, "referral": 0.10
    }).values

    engagement_score = (df["historical_sessions"] - df["historical_sessions"].min()) / (
        df["historical_sessions"].max() - df["historical_sessions"].min()
    )
    engagement_score = engagement_score.fillna(engagement_score.median())
    engagement_effect = 0.8 * engagement_score

    total_log_odds = (
        log_odds + device_effect + channel_effect + engagement_effect
        + df["treatment_effect"].values
    )
    conversion_prob = 1 / (1 + np.exp(-total_log_odds))
    conversion = rng.binomial(1, conversion_prob)
    df["conversion"] = conversion

    retention_log_odds = -1.0 + 1.2 * conversion + 0.5 * engagement_effect
    retention_prob = 1 / (1 + np.exp(-retention_log_odds))
    df["retention"] = rng.binomial(1, retention_prob)

    revenue = np.zeros(n)
    converter_mask = conversion == 1
    n_converters = converter_mask.sum()

    base_log_mean = 1.8 + 2.5 * engagement_score[converter_mask].values
    revenue_noise = rng.lognormal(mean=base_log_mean, sigma=0.45, size=n_converters)
    revenue[converter_mask] = revenue_noise

    df["revenue"] = np.round(revenue, 2)
    return df


def inject_missingness(
    df: pd.DataFrame, experiment_end_date: str = "2024-01-31", seed: int = 46
) -> pd.DataFrame:
    """Inject MNAR missingness into historical_spend and historical_sessions."""
    rng = np.random.default_rng(seed)
    df = df.copy()

    end_date = pd.to_datetime(experiment_end_date)
    days_since_signup = (end_date - pd.to_datetime(df["signup_date"])).dt.days

    max_tenure = days_since_signup.max()
    missing_prob = 0.40 * (1 - (days_since_signup / max_tenure)) + 0.02
    missing_prob = missing_prob.clip(0.02, 0.40)

    is_missing = rng.random(len(df)) < missing_prob.values

    df.loc[is_missing, "historical_spend"] = np.nan
    df.loc[is_missing, "historical_sessions"] = np.nan
    return df


def generate_full_dataset(
    n_users: int = 20000,
    experiment_start: str = "2024-01-01",
    experiment_days: int = 30,
    seed: int = 42
) -> pd.DataFrame:
    """Orchestrator: runs the full synthetic data generation pipeline end-to-end."""
    df = generate_base_users(n_users, experiment_start, experiment_days, seed=seed)
    df = add_historical_behavior(df, seed=seed + 1)
    df = assign_treatment(df, seed=seed + 2)
    df = generate_outcomes_v2(df, seed=seed + 3)

    experiment_end = pd.to_datetime(experiment_start) + pd.Timedelta(days=experiment_days)
    df = inject_missingness(df, experiment_end_date=str(experiment_end.date()), seed=seed + 4)
    return df
