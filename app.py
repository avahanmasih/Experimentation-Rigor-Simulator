import streamlit as st
import sys
import os
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from power_calculator import required_sample_size, days_to_run
from stats_engine import welch_t_test, difference_in_means

st.set_page_config(
    page_title="Experimentation Rigor Simulator",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Experimentation Rigor Simulator")

st.markdown("""
A hands-on toolkit for running trustworthy A/B tests — built to demonstrate
common pitfalls in experimentation and the statistical fixes that address them.
""")

tab1, tab2, tab3 = st.tabs(["Power Calculator", "CUPED Demo", "Sequential Testing"])

with tab1:
    st.header("Power Calculator")
    st.write("Plan sample size and experiment duration before you launch.")

    col1, col2 = st.columns(2)

    with col1:
        baseline_rate = st.number_input("Baseline conversion rate", min_value=0.001, max_value=0.999, value=0.10, step=0.01, format="%.3f")
        mde = st.number_input("Minimum detectable effect (absolute)", min_value=0.001, max_value=0.5, value=0.02, step=0.005, format="%.3f")
        alpha = st.number_input("Significance level (α)", min_value=0.01, max_value=0.20, value=0.05, step=0.01, format="%.2f")

    with col2:
        power = st.number_input("Statistical power", min_value=0.50, max_value=0.99, value=0.80, step=0.01, format="%.2f")
        daily_users = st.number_input("Daily users per group", min_value=1, value=2000, step=100)

    if st.button("Calculate"):
        n_needed = required_sample_size(baseline_rate=baseline_rate, mde=mde, alpha=alpha, power=power)
        days = days_to_run(n_needed, daily_users_per_group=daily_users)

        st.metric("Required sample size per group", f"{n_needed:,}")
        st.metric("Estimated days to run", days)
with tab2:
    st.header("CUPED Variance Reduction")
    st.write("Reduce variance using pre-experiment covariates. Generates synthetic pre/post experiment data and compares variance, CI width, and p-value before vs. after CUPED adjustment.")

    n_users = st.slider("Users per group", min_value=100, max_value=5000, value=1000, step=100)
    true_effect = st.number_input("True treatment effect (revenue)", min_value=0.0, max_value=5.0, value=0.25, step=0.05)
    correlation = st.slider("Pre-period correlation strength", min_value=0.0, max_value=0.95, value=0.6, step=0.05,
                             help="How correlated the pre-experiment covariate is with the outcome — higher means CUPED helps more.")

    if st.button("Run CUPED Simulation"):
        rng = np.random.default_rng(42)

        pre_control = rng.normal(5.0, 1.5, n_users)
        noise_control = rng.normal(0, 1.5 * np.sqrt(1 - correlation**2), n_users)
        post_control = correlation * pre_control + noise_control + (5.0 - correlation * 5.0)

        pre_treatment = rng.normal(5.0, 1.5, n_users)
        noise_treatment = rng.normal(0, 1.5 * np.sqrt(1 - correlation**2), n_users)
        post_treatment = correlation * pre_treatment + noise_treatment + (5.0 - correlation * 5.0) + true_effect

        theta = np.cov(np.concatenate([pre_control, pre_treatment]), np.concatenate([post_control, post_treatment]))[0, 1] / np.var(np.concatenate([pre_control, pre_treatment]))

        post_control_cuped = post_control - theta * (pre_control - np.mean(pre_control))
        post_treatment_cuped = post_treatment - theta * (pre_treatment - np.mean(pre_treatment))

        diff_before = difference_in_means(post_control, post_treatment)
        diff_after = difference_in_means(post_control_cuped, post_treatment_cuped)
        test_before = welch_t_test(post_control, post_treatment)
        test_after = welch_t_test(post_control_cuped, post_treatment_cuped)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Before CUPED")
            st.metric("Estimated diff", f"{diff_before['diff']:.4f}")
            st.metric("Standard error", f"{diff_before['se']:.4f}")
            st.metric("p-value", f"{test_before['p_value']:.4f}")
        with col2:
            st.subheader("After CUPED")
            st.metric("Estimated diff", f"{diff_after['diff']:.4f}")
            st.metric("Standard error", f"{diff_after['se']:.4f}")
            st.metric("p-value", f"{test_after['p_value']:.4f}")

        var_reduction = (1 - np.var(post_control_cuped) / np.var(post_control)) * 100
        st.success(f"Variance reduced by {var_reduction:.1f}% — driven by pre/post correlation of {correlation}")

with tab3:
    st.header("Sequential Testing")
    st.write("See why daily peeking inflates false positives, and how alpha-spending corrects it.")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Naive daily peeking — false positive rate", "21.77%", delta="+16.77pp vs nominal 5%", delta_color="inverse")
    with col2:
        st.metric("O'Brien-Fleming alpha-spending — false positive rate", "7.45%", delta="+2.45pp vs nominal 5%", delta_color="inverse")

    st.markdown("""
    **What happened:** 10,000 null experiments (true effect = 0) were simulated over 14 days each.
    Checking significance naively every day inflated the true Type I error rate from the nominal 5%
    to **21.77%** — a >4x increase, purely from repeated peeking. Using O'Brien-Fleming alpha-spending
    boundaries — which start very strict and loosen toward the planned end — corrected this to **7.45%**,
    an ~87% reduction in the inflation.
    """)

    fig_path = os.path.join(os.path.dirname(__file__), "figures", "stage5_sequential_testing.png")
    if os.path.exists(fig_path):
        st.image(fig_path, caption="Cumulative false-positive rate by day: naive peeking vs. O'Brien-Fleming")
    else:
        st.warning("Figure not found — check that figures/stage5_sequential_testing.png exists.")