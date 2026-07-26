*# 📊 Experimentation Rigor Simulator*



*A hands-on toolkit that simulates and fixes the most common statistical mistakes*

*made in real-world A/B testing — built from first principles, not a library wrapper.*



*!\[Dashboard screenshot](figures/dashboard\_screenshot.png)*



*## What this is*



*Most A/B testing tutorials show you how to run a t-test. This project instead*

*asks: \*\*what actually goes wrong in practice\*\*, and proves — with simulation,*

*not just theory — how to fix it.*



*Three real failure modes, each demonstrated and corrected:*



*| Problem | Fix | Result |*

*|---|---|---|*

*| High-variance metrics make experiments slow to reach significance | \*\*CUPED\*\* (pre-experiment covariate adjustment) | 34% variance reduction in the live demo, unbiased estimate preserved |*

*| Checking significance daily inflates false positives | \*\*O'Brien-Fleming alpha-spending\*\* (sequential testing) | Type I error corrected from 21.8% → 7.5% (nominal target: 5%) |*

*| Teams under- or over-power experiments by guessing sample size | \*\*Power/sample-size calculator\*\* | Turns MDE, baseline rate, and traffic into a concrete days-to-run estimate |*



*## Try it live*



*```bash*

python -m streamlit run app.py

*```*



*Opens an interactive dashboard with three tools: a power calculator, a CUPED*

*variance-reduction demo (generates synthetic data, adjustable correlation*

*strength), and a sequential-testing explainer with precomputed Monte Carlo*

*results.*



*!\[CUPED demo results](figures/cuped\_demo\_screenshot.png)*



*## The peeking problem, in one number*



*10,000 simulated null experiments (true effect = 0), checked for significance*

*every day for 14 days:*



*- \*\*Naive daily peeking:\*\* 21.77% false-positive rate (should be 5%)*

*- \*\*O'Brien-Fleming correction:\*\* 7.45% false-positive rate*



*Same underlying data, same seed — the only variable that changed was the*

*stopping rule. Full chart in `figures/stage5\_sequential\_testing.png`.*



*## Why MDE matters more than anything else in experiment planning*



*Halving the minimum detectable effect roughly \*\*quadruples\*\* the required*

*sample size (sample size scales with `1/MDE²`). This is the main reason*

*"just detect a smaller lift" is expensive, not free — see*

*`figures/stage6\_mde\_sweep.png`.*



*## Project structure*

*├── app.py # Streamlit dashboard (entry point)*

*├── src/*

*│ ├── power\_calculator.py # sample size / power calculations*

*│ ├── stats\_engine.py # Welch's t-test, CUPED adjustment*

*│ └── sequential\_testing.py # Monte Carlo peeking simulation*

*├── notebooks/ # development notebooks, stage by stage*

*├── figures/ # saved charts and screenshots*

*└── requirements.txt*

*## Setup*



*```bash*

*git clone https://github.com/avahanmasih/Experimentation-Rigor-Simulator.git*

*cd Experimentation-Rigor-Simulator*

*pip install -r requirements.txt*

python -m streamlit run app.py

*```*



*## What I'd extend next*



*- Multiple simultaneous covariates in CUPED (currently single pre-period covariate)*

*- Configurable number of sequential looks (currently fixed at 14 daily checks)*

*- Bayesian alternative to the frequentist sequential testing approach, for comparison*



*## Background*



*Built to understand experimentation platforms (Optimizely/Statsig-style tooling)*

*from the ground up — the statistics behind the dashboard, not just the dashboard*

*itself. Each stage was built and verified independently: theory → simulation →*

*proof the numbers behave as predicted → integration into the live tool.*

## License

MIT — see [LICENSE](LICENSE) for details.
