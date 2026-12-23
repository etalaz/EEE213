---
title: "Model: predicting smart-grid stability"
---


# Model: predicting smart-grid stability with linear regression and k-NN

Every number on this page is printed by [`code/model.py`](../code/model.py). Run `python code/model.py` from the repository folder (under one minute). Error values are given in units of 10<sup>−3</sup> s<sup>−1</sup>, the unit of the target.

## 1. Task

The grid is a 4-node star with one electricity producer in the centre and three consumers. It uses Decentral Smart Grid Control, where each participant reacts to the grid frequency as a price signal. The target **stab** is the largest real part of the roots of the characteristic equation of the linearised system, in s<sup>−1</sup>. If stab > 0 the system is linearly unstable. This is a **regression** task: predict stab from the reaction times, powers and price elasticities of the four participants.

## 2. Data card

| Question | Answer |
|---|---|
| Name and source | Electrical Grid Stability Simulated Data, UCI Machine Learning Repository |
| Creator and purpose | V. Arzamasov, 2018; studying which participant parameters make a smart grid stable |
| How it was made | Simulation: local stability analysis of the 4-node star with the method of Schäfer et al. (2016). Fixed inputs: averaging time 2 s, coupling strength 8 s<sup>−2</sup>, damping 0.1 s<sup>−1</sup> |
| One row | One simulated grid: 4 reaction times, 4 powers, 4 price elasticities and the resulting stability |
| Size; missing values | 10,000 rows × 14 columns (counts); 0 missing values |
| Columns | tau1–tau4: reaction time (s), 0.5–10 s; p1–p4: nominal power (s<sup>−2</sup>), producer p1 > 0, consumers −2 to −0.5; g1–g4: coefficient proportional to price elasticity (s<sup>−1</sup>), 0.05–1; stab: target (s<sup>−1</sup>); stabf: label stable/unstable. Index 1 is the producer |
| Known issues | p1 = −(p2 + p3 + p4) exactly; stabf is just the sign of stab |
| Licence and citation | CC BY 4.0; V. Arzamasov, "Electrical Grid Stability Simulated Data," UCI, 2018, [doi:10.24432/C5PG66](https://doi.org/10.24432/C5PG66). Used unchanged; download details in [data/README.md](https://github.com/etalaz/EEE213/blob/main/data/README.md) |
| Not suitable for | Real measured grids, other network shapes, or other values of damping, coupling and averaging time, without new validation |

## 3. Exploratory data analysis

| Step | Result | Decision |
|---|---|---|
| Shape and types | 10,000 rows × 14 columns (counts); 13 numeric, 1 text (stabf) | – |
| Missing values | 0 (count) | Nothing to remove or fill |
| Duplicates | 0 exact duplicate rows (count) | Nothing to remove |
| Ranges | tau 0.500–10.000 s, consumer p −2.000 to −0.500 s<sup>−2</sup>, g 0.050–1.000 s<sup>−1</sup>; stab −80.76 to 109.40, mean 15.73, median 17.14 (10<sup>−3</sup> s<sup>−1</sup>) | All inside the documented ranges; no impossible values |
| Power balance | max \|p1 + p2 + p3 + p4\| = 5.8×10<sup>−15</sup> s<sup>−2</sup> | Drop p1: it adds no information |
| Leakage | stabf disagrees with the sign of stab in 0 rows (count) | Drop stabf: it is the answer |
| Distribution | 6,380 of 10,000 rows unstable (stab > 0), 63.8 %; stable 36.2 % | Report MAE, and also how often the sign is right |
| Correlation with stab | tau1–tau4 +0.28 to +0.29, g1–g4 +0.28 to +0.31, p2–p4 −0.02 to +0.01 (dimensionless) | Keep all 11 remaining features; p may act non-linearly |

![Left: histogram of stab with the stability limit at 0. Right: correlation of each column with stab](../figures/model_eda.png)

*Figure 1. The target stab is spread from −80.76 to 109.40 (10<sup>−3</sup> s<sup>−1</sup>) and 63.8 % of the rows are unstable (stab > 0). Longer reaction times (tau) and larger price elasticity (g) go with higher stab; the powers (p) are almost uncorrelated with it. Data: UCI grid stability, 10,000 rows.*

**Features used:** tau1, tau2, tau3, tau4, p2, p3, p4, g1, g2, g3, g4 (11, count).

## 4. Split and pipeline

- **Split:** once, before any training, random 80 % / 20 %: 8,000 training rows and 2,000 test rows (counts). Random seed 42. The rows are independent simulations, so a random split is fair.
- **Cross-validation:** 5-fold on the training rows only, shuffled, seed 42. Reported as mean ± standard deviation of the 5 fold errors.
- **Pipeline:** `StandardScaler` → model, fitted as one unit, so in each fold the scaler sees only the fitting rows.
- **Error measure:** mean absolute error (MAE) of stab, in 10<sup>−3</sup> s<sup>−1</sup>.
- **Test set:** used once, at the end, for each final model.
- **Software:** Python with numpy 2.5.3, pandas 3.1.1, scikit-learn 1.9.1 (pinned in [requirements.txt](../requirements.txt)).

## 5. Models

**Baseline:** `DummyRegressor` that always predicts the training mean, 15.48 (10<sup>−3</sup> s<sup>−1</sup>).

**Method (number 1): linear regression.** Predicts stab as a weighted sum of the 11 features plus an intercept. Training chooses the weights by least squares. It has no hyperparameter. As an independent check, the script also solves the least-squares normal equations (A<sup>T</sup>A) w = A<sup>T</sup>y, a 12 × 12 linear system for the intercept and the 11 weights, with `np.linalg.solve`. All 12 coefficients agree with scikit-learn: the largest absolute difference is 8.6×10<sup>−16</sup> in each coefficient's own unit, the level of rounding error.

**Comparison model: k-nearest neighbours (k-NN), the method of my Week 10 presentation.** Predicts stab as the average of the k training rows closest in the scaled feature space (Euclidean distance). Hyperparameter: the number of neighbours k (count), chosen by grid search (`GridSearchCV`) over 1, 2, 3, 5, 7, 10, 15, 20, 30, 50 and 100 with the 5-fold CV above. The lowest CV error is at **k = 10**, inside the searched range.

![CV MAE of k-NN against k on a log axis, lowest at k = 10; dashed line for linear regression](../figures/model_cv_k.png)

*Figure 2. Grid search on the training rows: k-NN has its lowest CV MAE at k = 10 (12.99 ± 0.16 × 10<sup>−3</sup> s<sup>−1</sup>). Small k follows the noise (k = 1: 18.79), large k over-smooths (k = 100: 15.91). Every k from 2 to 100 beats linear regression (dashed, 17.43). Error bars: sd of the 5 folds.*

## 6. Results

| Model | Hyperparameter (chosen by CV) | CV MAE (10<sup>−3</sup> s<sup>−1</sup>) | Test MAE (10<sup>−3</sup> s<sup>−1</sup>) |
|---|---|---:|---:|
| Dummy (training mean) | – | 31.28 ± 0.63 | 31.33 |
| Linear regression | – (none) | 17.43 ± 0.41 | 17.57 |
| k-NN | k = 10 (search 1–100) | 12.99 ± 0.16 | 12.33 |

Split rule: random 80/20, seed 42; 5 folds; scikit-learn 1.9.1.

**Claim.** k-NN with k = 10 predicts grid stability with a test MAE of 12.33 × 10<sup>−3</sup> s<sup>−1</sup>, lower than linear regression and less than half of the baseline.

**Evidence.** Table above: test MAE 12.33 (k-NN), 17.57 (linear) and 31.33 (dummy), that is 0.39 and 0.56 of the baseline error (dimensionless). The CV difference between linear regression and k-NN is 4.44 × 10<sup>−3</sup> s<sup>−1</sup>, about 10.9 fold standard deviations, so the two models are clearly different. Used as a stable/unstable classifier through the sign of the prediction, k-NN is right on 87.6 % of the test rows, linear regression on 81.8 %, and always answering "unstable" on 65.3 %.

**Limitation.** k-NN is much less accurate on stable grids: its test MAE is 17.63 for rows with stab < 0 against 9.53 for unstable rows (10<sup>−3</sup> s<sup>−1</sup>). Stable rows are the minority (36.2 %), so there are fewer neighbours like them.

## 7. Diagnostics

### Learning curve

![Training and validation MAE against the number of training rows for both models](../figures/model_learning_curve.png)

*Figure 3. Linear regression is limited by its form: its validation MAE stays near 17.4 from 640 to 6,400 rows. k-NN keeps improving with more rows (validation 17.13 → 12.99 × 10<sup>−3</sup> s<sup>−1</sup>), so more data would still help it. Solid: validation; dashed: training; 5-fold CV on the training rows.*

### Residual analysis

Mean residual (measured − predicted) on the test rows, by band of the producer's reaction time tau1, in 10<sup>−3</sup> s<sup>−1</sup>:

| tau1 band (s) | 0.5–2.5 | 2.5–5 | 5–7.5 | 7.5–10 |
|---|---:|---:|---:|---:|
| Linear regression | −8.19 | +6.25 | +8.63 | −4.21 |
| k-NN, k = 10 | −10.59 | +0.01 | +0.70 | −1.81 |

The linear model's residuals change sign from band to band (−, +, +, −). The true effect of tau1 is curved, and a straight line cannot follow it. k-NN removes most of this pattern, except for very short reaction times (0.5–2.5 s), where it over-predicts stab by 10.59 × 10<sup>−3</sup> s<sup>−1</sup> on average.

![Residual against predicted stab for both models on the test rows](../figures/model_residuals.png)

*Figure 4. Residuals on the 2,000 test rows. Linear regression (left) spreads more widely around zero than k-NN (right); test MAE 17.57 against 12.33 × 10<sup>−3</sup> s<sup>−1</sup>.*

### Permutation importance

Increase in the test MAE of k-NN (k = 10) when one feature is shuffled, 10 repeats, seed 42 (mean ± sd, 10<sup>−3</sup> s<sup>−1</sup>):

| Feature | tau1 | tau2 | g1 | g3 | tau3 | g2 | tau4 | g4 | p2 | p3 | p4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MAE increase | 6.03 ± 0.26 | 5.87 ± 0.25 | 5.72 ± 0.18 | 5.60 ± 0.19 | 5.57 ± 0.19 | 5.53 ± 0.25 | 5.51 ± 0.20 | 5.39 ± 0.18 | 0.20 ± 0.11 | 0.19 ± 0.09 | 0.12 ± 0.10 |

![Permutation importance bars, tau and g features near 5.4 to 6.0, p features below 0.3](../figures/model_importance.png)

*Figure 5. k-NN relies on the reaction times (tau) and price elasticities (g), each adding 5.39–6.03 × 10<sup>−3</sup> s<sup>−1</sup> of error when shuffled. The consumer powers (p) add at most 0.20, which agrees with their near-zero correlation in Figure 1. This shows what the model uses, not what causes stability.*

## 8. Limitations

- The data are simulated for one 4-node star topology with fixed damping, coupling and averaging time. The models are not validated for real measurements or for other grids.
- k-NN cannot extrapolate. For a reaction time outside 0.5–10 s it would still average rows from inside that range.
- The k-NN error depends on k and on the feature scaling. Both are fixed by the pipeline and the grid search above.
