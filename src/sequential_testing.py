"""
sequential_testing.py
Monte Carlo simulation of naive peeking vs O'Brien-Fleming alpha-spending
sequential testing, demonstrating false-positive inflation and its correction.
"""

import numpy as np
from scipy import stats


def simulate_null_experiment(
    n_days: int,
    daily_n_per_group: int,
    true_conversion_rate: float,
    rng: np.random.Generator
) -> tuple:
    """
    Simulate one null experiment (no true treatment effect) over n_days,
    accumulating users daily. Returns cumulative control/treatment successes
    and sample sizes per day.

    Returns
    -------
    cum_control_successes, cum_treatment_successes, cum_n : np.ndarray each of length n_days
    """
    control_successes = rng.binomial(daily_n_per_group, true_conversion_rate, size=n_days)
    treatment_successes = rng.binomial(daily_n_per_group, true_conversion_rate, size=n_days)

    cum_control_successes = np.cumsum(control_successes)
    cum_treatment_successes = np.cumsum(treatment_successes)
    cum_n = np.arange(1, n_days + 1) * daily_n_per_group

    return cum_control_successes, cum_treatment_successes, cum_n


def daily_p_value(control_successes: int, treatment_successes: int, n_per_group: int) -> float:
    """
    Two-proportion z-test p-value for a single day's cumulative data.
    """
    p_c = control_successes / n_per_group
    p_t = treatment_successes / n_per_group
    p_pool = (control_successes + treatment_successes) / (2 * n_per_group)

    if p_pool == 0 or p_pool == 1:
        return 1.0

    se = np.sqrt(p_pool * (1 - p_pool) * (2 / n_per_group))
    if se == 0:
        return 1.0

    z = (p_t - p_c) / se
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    return p_value


def obrien_fleming_boundary(day: int, n_days: int, alpha: float = 0.05) -> float:
    """
    O'Brien-Fleming alpha-spending boundary (p-value threshold) for a given day,
    out of n_days total planned looks. Early looks get very strict thresholds;
    the final look approaches the nominal alpha.

    Uses the classic O'Brien-Fleming approximation via Lan-DeMets spending function:
        alpha_spent(t) = 2 - 2*Phi(z_{alpha/2} / sqrt(t))
    where t = day / n_days (information fraction).
    """
    t = day / n_days
    z_alpha_half = stats.norm.ppf(1 - alpha / 2)
    boundary_z = z_alpha_half / np.sqrt(t)
    boundary_p = 2 * (1 - stats.norm.cdf(boundary_z))
    return boundary_p


def run_naive_peeking_simulation(
    n_simulations: int,
    n_days: int,
    daily_n_per_group: int,
    true_conversion_rate: float,
    alpha: float = 0.05,
    seed: int = 100
) -> dict:
    """
    Run n_simulations null experiments, checking significance naively every day
    (stop and declare "win" at first p < alpha). Returns false-positive rate and
    per-day cumulative false-positive tracking.
    """
    rng = np.random.default_rng(seed)
    false_positives = 0
    day_of_false_positive = []
    cumulative_fp_by_day = np.zeros(n_days)
    triggered_by_day = np.zeros(n_days)

    for sim in range(n_simulations):
        cum_c, cum_t, cum_n = simulate_null_experiment(
            n_days, daily_n_per_group, true_conversion_rate, rng
        )

        stopped = False
        for day in range(n_days):
            n_per_group = (day + 1) * daily_n_per_group
            p_val = daily_p_value(cum_c[day], cum_t[day], n_per_group)

            if not stopped and p_val < alpha:
                false_positives += 1
                day_of_false_positive.append(day + 1)
                stopped = True
                triggered_by_day[day] += 1

        # track cumulative false positive rate progression (for plotting)
        if stopped:
            trigger_day = day_of_false_positive[-1] - 1
            cumulative_fp_by_day[trigger_day:] += 1

    fp_rate = false_positives / n_simulations
    cumulative_fp_rate_by_day = cumulative_fp_by_day / n_simulations

    return {
        "fp_rate": fp_rate,
        "false_positives": false_positives,
        "n_simulations": n_simulations,
        "cumulative_fp_rate_by_day": cumulative_fp_rate_by_day,
        "day_of_false_positive": day_of_false_positive,
    }


def run_obrien_fleming_simulation(
    n_simulations: int,
    n_days: int,
    daily_n_per_group: int,
    true_conversion_rate: float,
    alpha: float = 0.05,
    seed: int = 100
) -> dict:
    """
    Run n_simulations null experiments, checking significance daily but using
    O'Brien-Fleming boundaries instead of naive fixed alpha=0.05 each day.
    """
    rng = np.random.default_rng(seed)
    false_positives = 0
    cumulative_fp_by_day = np.zeros(n_days)

    boundaries = np.array([obrien_fleming_boundary(d + 1, n_days, alpha) for d in range(n_days)])

    for sim in range(n_simulations):
        cum_c, cum_t, cum_n = simulate_null_experiment(
            n_days, daily_n_per_group, true_conversion_rate, rng
        )

        stopped = False
        for day in range(n_days):
            n_per_group = (day + 1) * daily_n_per_group
            p_val = daily_p_value(cum_c[day], cum_t[day], n_per_group)

            if not stopped and p_val < boundaries[day]:
                false_positives += 1
                stopped = True
                cumulative_fp_by_day[day:] += 1

    fp_rate = false_positives / n_simulations
    cumulative_fp_rate_by_day = cumulative_fp_by_day / n_simulations

    return {
        "fp_rate": fp_rate,
        "false_positives": false_positives,
        "n_simulations": n_simulations,
        "cumulative_fp_rate_by_day": cumulative_fp_rate_by_day,
        "boundaries": boundaries,
    }
