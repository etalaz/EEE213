---
title: Code, sources and AI use
---

[Home](index.md) · [Numerical problem](numerical.md) · [Model](model.md) · [Presentation](presentation.md) · **Code**

# Code, sources and AI-use statement

## Run

From a fresh clone of the repository, with Python 3:

```
git clone https://github.com/etalaz/EEE213.git
cd EEE213
pip install -r requirements.txt
python code/numerical.py
python code/model.py
```

`code/numerical.py` prints every number on the [numerical page](numerical.md) in under a second. `code/model.py` prints every number on the [model page](model.md) in under one minute. Each script writes its figures to `figures/`. All randomness uses the seed 42, set in one place at the top of `code/model.py`.

## Files

| File | Purpose |
|---|---|
| [code/numerical.py](code/numerical.py) | Newton–Raphson for the diode operating point, finite-difference check, Lambert W and Brent checks, Figure 1 of the numerical page |
| [code/model.py](code/model.py) | EDA, split, dummy baseline, linear regression, k-NN grid search, results table, learning curve, residuals, permutation importance, Figures 1–5 of the model page |
| [data/Data_for_UCI_named.csv](data/Data_for_UCI_named.csv) | Project dataset, unchanged from UCI |
| [data/README.md](https://github.com/etalaz/EEE213/blob/main/data/README.md) | Source, licence, download and checksum of each dataset |
| [requirements.txt](requirements.txt) | Pinned package versions |
| [figures/](https://github.com/etalaz/EEE213/tree/main/figures) | Figures written by the two scripts |

**Earlier lab work, not part of the project:** [w09.py](w09.py) (Week 9 lab), [linear_regression.py](linear_regression.py), [knn.py](knn.py), [plot_fit.py](plot_fit.py) and [plot_neighbours.py](plot_neighbours.py) (Week 9–10, power-plant data [ccpp.csv](ccpp.csv)), and [newton_diode.py](newton_diode.py) (Week 11 version of `code/numerical.py`, kept because the Week 11 report links to it). The Week 9–10 result pages are archived in [archive/](archive/week09-10_model.html) and use [style.css](style.css).

## Sources

- V. Arzamasov, "Electrical Grid Stability Simulated Data," UCI Machine Learning Repository, 2018, [doi:10.24432/C5PG66](https://doi.org/10.24432/C5PG66). Licence: CC BY 4.0.
- B. Schäfer et al., "Taming instabilities in power grid networks by decentralized control," *Eur. Phys. J. Spec. Top.*, vol. 225, no. 3, pp. 569–582, 2016.
- T. Hastie, R. Tibshirani, and J. Friedman, *The Elements of Statistical Learning*, 2nd ed. New York, NY, USA: Springer, 2009, ch. 7 and 13.
- scikit-learn developers, scikit-learn user guide: pipelines, cross-validation, grid search, learning curves, permutation importance. [Online]. Available: <https://scikit-learn.org/stable/user_guide.html>
- SciPy documentation: `scipy.optimize.brentq` and `scipy.special.lambertw`. [Online]. Available: <https://docs.scipy.org/doc/scipy/>
- EEE213 lecture notes, Weeks 6, 7 and 9–14, Dr. İsmail Akdağ, İzmir Kâtip Çelebi University.

## AI-use statement

| Field | Entry |
|---|---|
| Tool and date | Claude (Anthropic), a chat assistant with a code runner, used with the instructor's permission, November–December 2026 |
| Purpose | Suggested the dataset; drafted `code/numerical.py` and `code/model.py`; drafted the page text, captions and abstracts; explained the methods while I prepared the presentation and the defence |
| What was used | The scripts, the structure of the pages and most of the wording. The derivative of the diode residual was also derived by the assistant |
| How it was checked | Every number on the pages is printed by the two scripts, and `code/model.py` gives identical output on repeated runs. The derivative passes the finite-difference check (difference 3.31×10<sup>−6</sup> A/V); Newton agrees with Lambert W and Brent to within 3.33×10<sup>−16</sup> V. The dataset licence, DOI and column units were read on the UCI page. I ran both scripts from a fresh clone and compared the printed numbers with the pages |
| What was not used | A first dataset suggestion (Airfoil Self-Noise, UCI) was rejected because its target is an acoustic quantity, not an EEE quantity as the Week 12 criteria require |
