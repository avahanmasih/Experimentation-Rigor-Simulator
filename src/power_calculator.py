"""
power_calculator.py
Sample size and power calculations for two-proportion A/B tests.
"""

import math
from scipy import stats


def required_sample_size(
    baseline_rate: float,
    mde: float,
    alpha: float = 0.05,
    power: float = 0.80
) -> int:
    """
    Required sample size per group for a two-proportion test.

    Parameters
    ----------
    baseline_rate : control group's expected conversion rate (e.g. 0.10)
    mde : minimum detectable effect, absolute (e.g. 0.02 for a 2pp lift)
    alpha : significance level
    power : desired statistical power (1 - beta)
    """
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)

    p1 = baseline_rate + mde
    p_bar = (baseline_rate + p1) / 2

    numerator = 2 * (z_alpha + z_beta) ** 2 * p_bar * (1 - p_bar)
    denominator = mde ** 2

    n = numerator / denominator
    return math.ceil(n)


def days_to_run(
    required_n_per_group: int,
    daily_users_per_group: int
) -> int:
    """
    Convert a required sample size into a number of days to run the
    experiment, given expected daily traffic per group.
    """
    return math.ceil(required_n_per_group / daily_users_per_group)
