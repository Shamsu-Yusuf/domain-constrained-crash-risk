"""
Part 2: Domain-constrained, explainable crash-risk model.

Input : idm_ssm_features.csv (produced by idm_ssm_simulation.m)
Output: metrics, monotonicity audit, SHAP plots (PNG files)

Run in Google Colab or locally:
    pip install xgboost shap scikit-learn pandas matplotlib scipy
    python crash_risk_model.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
import shap
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score
from sklearn.model_selection import train_test_split

SEED = 42
np.random.seed(SEED)

# ------------------------------------------------------------------ data
df = pd.read_csv("idm_ssm_features.csv")

# Physics-informed features (domain knowledge)
v_init = 0.9 * df["vFree"] * (1 - 0.15 * df["rain"])         # initial speed [m/s]
mu = 0.8 * (1 - 0.5 * df["rain"])                            # tyre-road friction
df["headway"] = df["gap0"] / v_init                          # time gap [s]
df["stopDist"] = v_init**2 / (2 * mu * 9.81)                 # braking distance [m]

# Features available BEFORE/independent of the crash outcome.
# minTTC is excluded on purpose: after a collision it is an outcome, not a
# predictor (target leakage).
# name: expected monotone effect on crash risk (+1 up, -1 down, 0 free)
CONSTRAINTS = {
    "rain":       +1,   # wetter -> riskier
    "gap0":       -1,   # larger gap -> safer
    "headway":    -1,   # larger time gap -> safer
    "leadVol":    +1,   # more volatile leader -> riskier
    "vFree":      +1,   # higher speed -> riskier
    "stopDist":   +1,   # longer braking distance -> riskier
    "speedStd":   +1,   # more speed variance -> riskier
    "nHardBrake": +1,   # more hard braking -> riskier
    "TET":        +1,   # more time at low TTC -> riskier
}
FEATURES = list(CONSTRAINTS)
X, y = df[FEATURES], df["crash"].astype(int)

Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=SEED)

# ----------------------------------------------------------------- models
def make_model(constrained):
    params = dict(
        n_estimators=300, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
        random_state=SEED,
    )
    if constrained:
        params["monotone_constraints"] = "(" + ",".join(
            str(CONSTRAINTS[f]) for f in FEATURES) + ")"
    return xgb.XGBClassifier(**params)

models = {"Unconstrained": make_model(False), "Monotone-constrained": make_model(True)}
for m in models.values():
    m.fit(Xtr, ytr)

# ---------------------------------------------------------------- metrics
print("\n=== Predictive performance (test set) ===")
rows = []
for name, m in models.items():
    p = m.predict_proba(Xte)[:, 1]
    rows.append([name, roc_auc_score(yte, p), average_precision_score(yte, p),
                 brier_score_loss(yte, p)])
print(pd.DataFrame(rows, columns=["Model", "AUC", "PR-AUC", "Brier"]).round(3)
      .to_string(index=False))

# ---------------------------------------------- monotonicity audit (ICE)
def violation_rate(model, feature, direction, n_rows=100, n_grid=30):
    """Fraction of ICE curves (one feature varied, others fixed) that move
    against the expected direction between consecutive grid points."""
    rng = np.random.default_rng(SEED)
    base = Xte.sample(min(n_rows, len(Xte)), random_state=SEED).reset_index(drop=True)
    grid = np.linspace(X[feature].min(), X[feature].max(), n_grid)
    viol = 0
    for _, row in base.iterrows():
        tmp = pd.DataFrame([row] * n_grid).reset_index(drop=True)
        tmp[feature] = grid
        p = model.predict_proba(tmp)[:, 1]
        d = np.diff(p) * direction
        if (d < -1e-9).any():
            viol += 1
    return viol / len(base)

print("\n=== Monotonicity audit: share of ICE curves violating the constraint ===")
audit = []
for f, d in CONSTRAINTS.items():
    audit.append([f, d] + [violation_rate(m, f, d) for m in models.values()])
audit = pd.DataFrame(audit, columns=["feature", "expected_dir"] + list(models))
print(audit.round(2).to_string(index=False))

# ------------------------------------------------------------------- SHAP
final = models["Monotone-constrained"]
explainer = shap.TreeExplainer(final)
sv = explainer(Xte)

plt.figure()
shap.summary_plot(sv.values, Xte, show=False)
plt.title("SHAP summary: monotone-constrained model")
plt.tight_layout(); plt.savefig("shap_summary.png", dpi=200); plt.close()

plt.figure()
shap.summary_plot(sv.values, Xte, plot_type="bar", show=False)
plt.tight_layout(); plt.savefig("shap_importance.png", dpi=200); plt.close()

# Explanation-consistency check: does the SHAP direction agree with theory?
print("\n=== Explanation consistency (Spearman: feature value vs SHAP value) ===")
cons = []
for j, f in enumerate(FEATURES):
    rho = spearmanr(Xte[f], sv.values[:, j]).correlation
    agrees = np.sign(rho) == CONSTRAINTS[f] if not np.isnan(rho) else False
    cons.append([f, CONSTRAINTS[f], round(rho, 2), "OK" if agrees else "CHECK"])
print(pd.DataFrame(cons, columns=["feature", "expected", "spearman", "consistent"])
      .to_string(index=False))

# Dependence plots for the two key physical drivers
for f in ["rain", "headway"]:
    plt.figure()
    shap.dependence_plot(f, sv.values, Xte, show=False)
    plt.tight_layout(); plt.savefig(f"shap_dependence_{f}.png", dpi=200); plt.close()

print("\nSaved: shap_summary.png, shap_importance.png, shap_dependence_*.png")
