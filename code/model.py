"""Model page: predicting smart-grid stability with linear regression and k-NN.

Run from the repository folder:   python code/model.py
Reads data/Data_for_UCI_named.csv (UCI Electrical Grid Stability Simulated Data,
CC BY 4.0) and prints every number shown on model.md. Writes the figures to figures/.
Runtime: under one minute on a laptop.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import (GridSearchCV, KFold, cross_val_score,
                                     learning_curve, train_test_split)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------- Settings, all in one place ----------
SEED = 42                 # random seed for the split, the CV folds and the permutations
TEST_SIZE = 0.2           # fraction of rows held out as the test set
N_FOLDS = 5               # folds of cross-validation
K_GRID = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100]   # k-NN search range (count)
N_REPEATS = 10            # permutation-importance repeats (count)
U = 1e-3                  # stab and errors are reported in units of 10^-3 s^-1

root = Path(__file__).resolve().parent.parent
fig_dir = root / "figures"
fig_dir.mkdir(exist_ok=True)
df = pd.read_csv(root / "data" / "Data_for_UCI_named.csv")
target = "stab"


def e3(x):
    """Format a value in s^-1 as a number in units of 10^-3 s^-1."""
    return f"{x / U:.2f}"


print(f"numpy {np.__version__}, pandas {pd.__version__}, scikit-learn {sklearn.__version__}")

# ---------- 1. Exploratory data analysis ----------
print("\n=== 1. EDA ===")
print(f"shape: {df.shape[0]} rows x {df.shape[1]} columns (counts)")
print(f"types: {dict(df.dtypes.astype(str).value_counts())}")
print(f"missing values: {int(df.isna().sum().sum())} (count)")
print(f"exact duplicate rows: {int(df.duplicated().sum())} (count)")
for group, unit in [("tau", "s"), ("p", "s^-2"), ("g", "s^-1")]:
    cols = [f"{group}{i}" for i in range(1, 5)]
    print(f"{group}1..{group}4 ranges: " + ", ".join(
        f"{c} {df[c].min():.3f} to {df[c].max():.3f}" for c in cols) + f" ({unit})")
print(f"stab: min {e3(df[target].min())}, max {e3(df[target].max())}, "
      f"mean {e3(df[target].mean())}, median {e3(df[target].median())} (10^-3 s^-1)")
balance = (df.p1 + df.p2 + df.p3 + df.p4).abs().max()
print(f"power balance check: max |p1 + p2 + p3 + p4| = {balance:.1e} s^-2 -> p1 is fixed by p2..p4, dropped")
mismatch = int(((df[target] > 0) != (df.stabf == "unstable")).sum())
print(f"stabf is the sign of stab: rows where they disagree = {mismatch} (count) -> stabf dropped (it is the answer)")
n_unst = int((df[target] > 0).sum())
print(f"unstable rows (stab > 0): {n_unst} of {len(df)} (count) = {100 * n_unst / len(df):.1f} %; "
      f"stable: {100 * (1 - n_unst / len(df)):.1f} %")
corr = df.drop(columns="stabf").corr()[target].drop(target)
print("correlation with stab (dimensionless): " +
      ", ".join(f"{c} {v:+.2f}" for c, v in corr.items()))

features = ["tau1", "tau2", "tau3", "tau4", "p2", "p3", "p4", "g1", "g2", "g3", "g4"]
print(f"features used: {len(features)} (count): {', '.join(features)}")

# ---------- 2. Split once, before any training ----------
train, test = train_test_split(df, test_size=TEST_SIZE, random_state=SEED)
X_train, y_train = train[features], train[target]
X_test, y_test = test[features], test[target]
print("\n=== 2. Split ===")
print(f"training rows {len(train)}, test rows {len(test)} (counts), random split, seed {SEED}")
cv = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
print(f"cross-validation: {N_FOLDS}-fold on the training rows only, shuffled, seed {SEED}")


def cv_mae(model):
    s = -cross_val_score(model, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
    return s.mean(), s.std(ddof=1)


def fit_report(name, model):
    m, s = cv_mae(model)
    model.fit(X_train, y_train)
    tr = mean_absolute_error(y_train, model.predict(X_train))
    te = mean_absolute_error(y_test, model.predict(X_test))
    print(f"{name}: training MAE {e3(tr)}, CV MAE {e3(m)} ± {e3(s)}, test MAE {e3(te)} (10^-3 s^-1)")
    return {"cv": m, "sd": s, "train": tr, "test": te}


# ---------- 3. Dummy baseline ----------
print("\n=== 3. Dummy baseline (predicts the training mean) ===")
dummy = DummyRegressor(strategy="mean")
res_dummy = fit_report("dummy (mean)", dummy)
print(f"training mean of stab: {e3(y_train.mean())} (10^-3 s^-1)")

# ---------- 4. Method: linear regression ----------
print("\n=== 4. Linear regression (no hyperparameter) ===")
linear = make_pipeline(StandardScaler(), LinearRegression())
res_lin = fit_report("linear regression", linear)
raw = LinearRegression().fit(X_train, y_train)   # same fit, weights in physical units
units = {"tau": "s", "p": "s^-2", "g": "s^-1"}
for c, w in zip(features, raw.coef_):
    print(f"  weight {c}: {w / U:+.3f} (10^-3 s^-1 per {units[c.rstrip('1234')]})")
print(f"  intercept: {e3(raw.intercept_)} (10^-3 s^-1)")

# Independent check: least squares from the normal equations (A^T A) w = A^T y,
# solved with np.linalg.solve; A is the training matrix with a column of ones
A = np.column_stack([np.ones(len(X_train)), X_train.to_numpy()])
w = np.linalg.solve(A.T @ A, A.T @ y_train.to_numpy())
diff = np.abs(w - np.concatenate([[raw.intercept_], raw.coef_])).max()
print(f"  normal equations with np.linalg.solve: {A.T.shape[0]} x {A.T.shape[0]} system (count), "
      f"intercept {e3(w[0])} (10^-3 s^-1), max |difference| from scikit-learn {diff:.1e}")

# ---------- 5. Comparison model: k-NN with grid search ----------
print("\n=== 5. k-NN, k chosen by grid search with 5-fold CV ===")
knn_pipe = make_pipeline(StandardScaler(), KNeighborsRegressor())
search = GridSearchCV(knn_pipe, {"kneighborsregressor__n_neighbors": K_GRID}, cv=cv,
                      scoring="neg_mean_absolute_error").fit(X_train, y_train)
fold_scores = np.array([-search.cv_results_[f"split{i}_test_score"] for i in range(N_FOLDS)])
grid_mean, grid_sd = fold_scores.mean(axis=0), fold_scores.std(axis=0, ddof=1)
for k, m, s in zip(K_GRID, grid_mean, grid_sd):
    print(f"k = {k:>3}: CV MAE {e3(m)} ± {e3(s)} (10^-3 s^-1)")
best_k = search.best_params_["kneighborsregressor__n_neighbors"]
inside = K_GRID[0] < best_k < K_GRID[-1]
print(f"chosen k = {best_k} (count); inside the searched range 1..100: {inside}")
knn = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=best_k))
res_knn = fit_report(f"k-NN (k = {best_k})", knn)

# ---------- 6. Results table ----------
print("\n=== 6. Results table (MAE in 10^-3 s^-1; test set used once) ===")
print(f"{'model':<22}{'hyperparameter':<22}{'CV MAE':>16}{'test MAE':>10}")
for name, hp, r in [("dummy (mean)", "-", res_dummy), ("linear regression", "-", res_lin),
                    ("k-NN", f"k = {best_k}", res_knn)]:
    print(f"{name:<22}{hp:<22}{e3(r['cv']) + ' ± ' + e3(r['sd']):>16}{e3(r['test']):>10}")
best_name, best_model, best_res = min([("linear regression", linear, res_lin),
                                       (f"k-NN (k = {best_k})", knn, res_knn)],
                                      key=lambda t: t[2]["cv"])
print(f"lowest CV error: {best_name}")
print(f"test MAE as a fraction of the baseline: linear {res_lin['test'] / res_dummy['test']:.2f}, "
      f"k-NN {res_knn['test'] / res_dummy['test']:.2f} (dimensionless)")
gap = abs(res_lin["cv"] - res_knn["cv"])
print(f"CV difference linear vs k-NN: {e3(gap)} (10^-3 s^-1), "
      f"{gap / max(res_lin['sd'], res_knn['sd']):.1f} fold standard deviations")

# classification view of the regression output: is the sign of stab right?
for name, model in [("linear regression", linear), (f"k-NN (k = {best_k})", knn)]:
    acc = np.mean((model.predict(X_test) > 0) == (y_test > 0))
    print(f"sign of stab predicted correctly on the test rows: {name} {100 * acc:.1f} %")
acc_dummy = np.mean((y_test > 0) == (y_train.mean() > 0))
print(f"sign of stab predicted correctly on the test rows: dummy (always 'unstable') {100 * acc_dummy:.1f} %")

# ---------- 7. Learning curve ----------
print("\n=== 7. Learning curve (5-fold CV on the training rows) ===")
sizes = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 1.0])
curves = {}
for name, model in [("linear regression", linear), (f"k-NN (k = {best_k})", knn)]:
    n, tr, va = learning_curve(model, X_train, y_train, cv=cv, train_sizes=sizes,
                               scoring="neg_mean_absolute_error")
    curves[name] = (n, -tr.mean(axis=1), -va.mean(axis=1))
    for ni, a, b in zip(n, -tr.mean(axis=1), -va.mean(axis=1)):
        print(f"{name}: {ni:>4} rows: training MAE {e3(a)}, validation MAE {e3(b)} (10^-3 s^-1)")

# ---------- 8. Residual analysis (test rows) ----------
print("\n=== 8. Residual analysis: mean residual (measured - predicted) by band of tau1 ===")
bands = [0.5, 2.5, 5.0, 7.5, 10.0]
resid = {}
for name, model in [("linear regression", linear), (f"k-NN (k = {best_k})", knn)]:
    r = y_test - model.predict(X_test)
    resid[name] = r
    cut = pd.cut(test["tau1"], bands)
    line = ", ".join(f"{iv.left:g}-{iv.right:g} s: {e3(v)}" for iv, v in r.groupby(cut, observed=False).mean().items())
    print(f"{name}: {line} (10^-3 s^-1)")
    print(f"{name}: test MAE for stab < 0 (stable) {e3(r[y_test < 0].abs().mean())}, "
          f"for stab > 0 (unstable) {e3(r[y_test > 0].abs().mean())} (10^-3 s^-1)")

# ---------- 9. Permutation importance (test rows) ----------
print(f"\n=== 9. Permutation importance of {best_name} on the test rows, {N_REPEATS} repeats ===")
pi = permutation_importance(best_model, X_test, y_test, scoring="neg_mean_absolute_error",
                            n_repeats=N_REPEATS, random_state=SEED)
order = np.argsort(pi.importances_mean)[::-1]
for i in order:
    print(f"{features[i]:>5}: MAE increase {e3(pi.importances_mean[i])} ± {e3(pi.importances_std[i])} (10^-3 s^-1)")

# ---------- 10. Figures ----------
blue, red, grey = "#0b5cad", "#c62828", "#9aa4b2"

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), dpi=200)
axes[0].hist(df[target] / U, bins=40, color=blue)
axes[0].axvline(0, color=red, ls="--", lw=1.2, label="stab = 0: stability limit")
axes[0].set_xlabel("stab (10$^{-3}$ s$^{-1}$)")
axes[0].set_ylabel("Rows (count)")
axes[0].set_title(f"stab: {100 * (df[target] > 0).mean():.1f} % of rows above 0 (unstable)", fontsize=10)
axes[0].legend(frameon=False, fontsize=8)
axes[1].barh(corr.index[::-1], corr.values[::-1], color=[blue if v > 0 else grey for v in corr.values[::-1]])
axes[1].set_xlabel("Correlation with stab (dimensionless)")
axes[1].set_title("tau and g raise stab; p barely matters linearly", fontsize=10)
axes[1].grid(axis="x", alpha=0.25)
fig.tight_layout()
fig.savefig(fig_dir / "model_eda.png")

fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
ax.errorbar(K_GRID, grid_mean / U, yerr=grid_sd / U, marker="o", color=blue, lw=2, capsize=3, label="k-NN")
ax.axhline(res_lin["cv"] / U, color=grey, ls="--", lw=1.5, label=f"linear regression {e3(res_lin['cv'])}")
ax.scatter([best_k], [search.cv_results_["mean_test_score"][K_GRID.index(best_k)] * -1 / U], s=110,
           color=red, zorder=5, label=f"chosen k = {best_k}: {e3(res_knn['cv'])}")
ax.set_xscale("log")
ax.set_xticks(K_GRID)
ax.set_xticklabels([str(k) for k in K_GRID])
ax.set_xlabel("Number of neighbours k (count)")
ax.set_ylabel("CV MAE (10$^{-3}$ s$^{-1}$), mean ± sd of 5 folds")
ax.set_title("Grid search for k on the training rows")
ax.grid(alpha=0.25)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(fig_dir / "model_cv_k.png")

fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
for (name, (n, tr, va)), colour in zip(curves.items(), [grey, blue]):
    ax.plot(n, va / U, marker="o", ls="-", color=colour, lw=2, label=f"{name}: validation")
    ax.plot(n, tr / U, marker="s", ls="--", color=colour, lw=2, label=f"{name}: training")
ax.set_xlabel("Training rows (count)")
ax.set_ylabel("MAE (10$^{-3}$ s$^{-1}$)")
ax.set_title("Learning curves, 5-fold CV on the training rows")
ax.set_ylim(bottom=0)
ax.grid(alpha=0.25)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(fig_dir / "model_learning_curve.png")

fig, axes = plt.subplots(1, 2, figsize=(9, 4), dpi=200, sharey=True)
for ax, (name, model) in zip(axes, [("linear regression", linear), (f"k-NN (k = {best_k})", knn)]):
    ax.scatter(model.predict(X_test) / U, resid[name] / U, s=6, alpha=0.4, color=blue)
    ax.axhline(0, color=red, lw=1)
    ax.set_xlabel("Predicted stab (10$^{-3}$ s$^{-1}$)")
    ax.set_title(f"{name}: test MAE {e3(mean_absolute_error(y_test, model.predict(X_test)))}", fontsize=10)
    ax.grid(alpha=0.25)
axes[0].set_ylabel("Residual, measured − predicted (10$^{-3}$ s$^{-1}$)")
fig.suptitle(f"Residuals on the {len(test)} test rows")
fig.tight_layout()
fig.savefig(fig_dir / "model_residuals.png")

fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
ax.barh([features[i] for i in order[::-1]], pi.importances_mean[order[::-1]] / U,
        xerr=pi.importances_std[order[::-1]] / U, color=blue, capsize=3)
ax.set_xlabel("Increase in test MAE when the feature is shuffled (10$^{-3}$ s$^{-1}$)")
ax.set_title(f"Permutation importance, {best_name}, {N_REPEATS} repeats")
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
fig.savefig(fig_dir / "model_importance.png")
print("\nsaved figures/model_eda.png, model_cv_k.png, model_learning_curve.png, "
      "model_residuals.png, model_importance.png")
