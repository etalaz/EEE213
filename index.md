---
title: EEE213 Term Project
---

**Home** · [Numerical problem](numerical.md) · [Model](model.md) · [Presentation](presentation.md) · [Code](code.md)

# EEE213 Term Project: a diode operating point and smart-grid stability

EEE213 Scientific Programming, İzmir Kâtip Çelebi University, 2026–27 Fall.

## Abstract: numerical problem

**Problem.** The operating point of a silicon diode in series with a 1000 Ω resistor and a 5 V source is set by a non-linear equation. **Method.** Newton–Raphson was applied to the current balance, using a hand-derived derivative, starting at 0.6 V and stopping when the residual is below 10<sup>−10</sup> A and the step below 10<sup>−10</sup> V. **Result.** It converged in 6 iterations to *V*<sub>d</sub> = 0.574147 V and *I*<sub>d</sub> = 4.425853 mA. A closed-form Lambert W solution and Brent's method agree to within 3.33×10<sup>−16</sup> V. **Limitation.** The diode model assumes a fixed temperature, an assumed saturation current and no series resistance.

## Abstract: model

**Problem.** Whether a 4-node smart grid with decentral control is stable depends on the reaction times, powers and price elasticities of its participants. Stability is measured by stab, the largest real part of the characteristic roots in s<sup>−1</sup>. **Method.** A k-nearest-neighbour regressor (k = 10, chosen by 5-fold cross-validation) and linear regression were trained on 8,000 simulated grids. **Result.** On 2,000 held-out grids the mean absolute error was 12.33 × 10<sup>−3</sup> s<sup>−1</sup> for k-NN and 17.57 for linear regression, against 31.33 for predicting the mean. k-NN gave the correct sign (stable or unstable) for 87.6 % of the test grids. **Limitation.** The data are simulations of one network shape with fixed damping, coupling and averaging time.

## Pages

- [Numerical problem](numerical.md): diode–resistor operating point with Newton–Raphson, finite-difference check and two independent checks.
- [Model](model.md): data card, exploratory analysis, baseline, linear regression and k-NN with cross-validation, diagnostics.
- [Presentation](presentation.md): presentation video and the Week 10 method slides.
- [Code](code.md): run commands, files, sources and AI-use statement.

## Earlier weeks

Weekly lab work before the term project, kept as a record (power-plant data, not part of the project):

- [Week 9–10 results](archive/week09-10_model.html): linear regression and k-NN on the combined cycle power plant data. Code: [w09.py](w09.py), [linear_regression.py](linear_regression.py), [knn.py](knn.py).
- [Week 10 method presentation](archive/week10_presentation.html): k-nearest neighbours, with the slides [knn_presentation.pptx](knn_presentation.pptx).
- Week 11: the numerical problem, now completed on the [numerical page](numerical.md). Week 11 code: [newton_diode.py](newton_diode.py).

Repository: [github.com/etalaz/EEE213](https://github.com/etalaz/EEE213)
