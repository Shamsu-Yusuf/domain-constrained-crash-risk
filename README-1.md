# Domain-Constrained, Explainable Crash Risk Modeling

A pilot pipeline for explainable highway crash risk modeling.

It combines a car-following simulation (MATLAB / Python), a monotonicity-constrained gradient boosting model, and SHAP explanations that are checked against physical expectations.

## Key results

Simulated dataset: 400 platoon scenarios, 19.2% crash rate (a scenario is a crash if any follower collides).

| Feature set | Unconstrained AUC | Constrained AUC |
|---|---|---|
| All features | 0.939 ± 0.032 | 0.940 ± 0.024 |
| Without TET | 0.845 ± 0.049 | 0.846 ± 0.034 |
| Conditions only | 0.736 ± 0.053 | 0.762 ± 0.037 |

*(Repeated 5-fold CV, 3 repeats.)*

- **Physical consistency:** 0% constraint violations for the constrained model versus 28-84% for the unconstrained model (audit tolerance 0.01).
- **Explanations agree with theory:** SHAP direction matches the expected effect for all 9 features (Spearman 0.69-0.96).
- **No accuracy cost:** the constrained and unconstrained models perform the same with all features. The gain with conditions-only features is within one standard deviation, so treat it as a trend.

## Method

1. **Simulation.** Intelligent Driver Model with reaction delay (0.5-1.5 s), driver heterogeneity (headway, acceleration, braking) and perception noise. Rain reduces desired speed and tyre friction (braking limit) and increases headway and reaction time. The leader follows a stochastic speed profile with random hard-braking events (3-6 m/s², friction-limited).
2. **Features.** Conditions (rain, initial gap, leader volatility, free-flow speed), physics-informed features (time headway, braking distance), and surrogate safety measures (time exposed to TTC < 3 s, hard-braking count, speed variability). Minimum TTC is deliberately excluded to avoid target leakage.
3. **Model.** XGBoost with monotone constraints (risk cannot fall with rain, volatility, speed, braking distance, speed variability, hard braking or TET; cannot rise with gap or time headway).
4. **Explainability.** SHAP summary and importance plots, plus a Spearman check of SHAP direction against the constraints.

## Repository structure

| File | Purpose |
|---|---|
| `idm_ssm_simulation.m` | MATLAB simulation: IDM, TTC, hard-braking, exports `idm_ssm_features.csv` |
| `idm_ssm_simulation.py` | Equivalent Python port (runs in Colab) |
| `crash_risk_model.py` | Constrained and unconstrained models, monotonicity audit, SHAP |
| `report.pdf` | One-page technical report (add your exported copy) |

## How to run

```bash
pip install numpy pandas scipy scikit-learn xgboost shap matplotlib
python idm_ssm_simulation.py     # creates idm_ssm_features.csv (a few minutes)
python crash_risk_model.py       # metrics, audit, SHAP plots
```

Or run the MATLAB version (`idm_ssm_simulation.m`, R2016b+, no toolboxes) to create the CSV.

## Limitations

- All data are simulated, so the crash rate is not a real-world frequency and accuracy does not transfer to field data without validation.
- The unit of analysis is a scenario, not a road segment-hour. The spatiotemporal layer is the next step.
- Surrogate measures come from the same run as the crash outcome. Without TET the model still reaches about 0.85 AUC.

## Roadmap

- [ ] Multi-segment corridor with segment-by-hour risk and neighbouring-segment features
- [ ] Validation on open crash data (STATS19 or FARS) joined with weather and traffic volume
- [ ] Physics-informed training penalty based on stopping distance
- [ ] Calibration against naturalistic driving data

## Author

Shamsu Yusuf · [shamsuddeensf@gmail.com](mailto:shamsuddeensf@gmail.com) · [LinkedIn](https://www.linkedin.com/in/yusuf-shamsu)
