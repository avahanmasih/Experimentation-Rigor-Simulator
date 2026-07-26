"""
stats_engine.py
Baseline A/B testing statistical functions: difference in means, CIs,
hypothesis tests, bootstrap CIs, and effect size.
"""

import numpy as np
from scipy import stats


def difference_in_means(control: np.ndarray, treatment: np.ndarray) -> dict:
    """
    Compute observed difference in means between treatment and control,
    along with standard error and a 95% confidence interval (Welch t-test based).
    """
    control = np.asarray(control)
    treatment = np.asarray(treatment)

    mean_c, mean_t = control.mean(), treatment.mean()
    var_c, var_t = control.var(ddof=1), treatment.var(ddof=1)
    n_c, n_t = len(control), len(treatment)

    diff = mean_t - mean_c
    se = np.sqrt(var_c / n_c + var_t / n_t)

    df = (var_c / n_c + var_t / n_t) ** 2 / (
        (var_c / n_c) ** 2 / (n_c - 1) + (var_t / n_t) ** 2 / (n_t - 1)
    )

    t_crit = stats.t.ppf(0.975, df)
    ci_lower = diff - t_crit * se
    ci_upper = diff + t_crit * se

    return {
        "mean_control": mean_c,
        "mean_treatment": mean_t,
        "diff": diff,
        "se": se,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
    }


def welch_t_test(control: np.ndarray, treatment: np.ndarray) -> dict:
    """Welch's t-test (does not assume equal variances between groups)."""
    control = np.asarray(control)
    treatment = np.asarray(treatment)

    t_stat, p_value = stats.ttest_ind(treatment, control, equal_var=False)

    return {
        "t_stat": t_stat,
        "p_value": p_value,
        "significant": p_value < 0.05,
    }


def bootstrap_ci(control: np.ndarray, treatment: np.ndarray, n_bootstrap: int = 10000, seed: int = 1) -> dict:
    """Bootstrap confidence interval for difference in means."""
    rng = np.random.default_rng(seed)
    control = np.asarray(control)
    treatment = np.asarray(treatment)

    n_c, n_t = len(control), len(treatment)
    boot_diffs = np.empty(n_bootstrap)

    for i in range(n_bootstrap):
        resample_c = rng.choice(control, size=n_c, replace=True)
        resample_t = rng.choice(treatment, size=n_t, replace=True)
        boot_diffs[i] = resample_t.mean() - resample_c.mean()

    return {
        "diff": treatment.mean() - control.mean(),
        "ci_lower": np.percentile(boot_diffs, 2.5),
        "ci_upper": np.percentile(boot_diffs, 97.5),
        "boot_diffs": boot_diffs,
    }


def cohens_d(control: np.ndarray, treatment: np.ndarray) -> float:
    """Cohen's d: standardized effect size using pooled standard deviation."""
    control = np.asarray(control)
    treatment = np.asarray(treatment)

    n_c, n_t = len(control), len(treatment)
    var_c, var_t = control.var(ddof=1), treatment.var(ddof=1)

    pooled_sd = np.sqrt(((n_c - 1) * var_c + (n_t - 1) * var_t) / (n_c + n_t - 2))

    return (treatment.mean() - control.mean()) / pooled_sd
