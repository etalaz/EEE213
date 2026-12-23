# Data

## Project dataset: Electrical Grid Stability Simulated Data

| Item | Value |
|---|---|
| File | `data/Data_for_UCI_named.csv` (10,000 rows, 14 columns, one header line, comma-separated) |
| Source | V. Arzamasov, "Electrical Grid Stability Simulated Data," UCI Machine Learning Repository, 2018, doi:10.24432/C5PG66 |
| Page | https://archive.ics.uci.edu/dataset/471/electrical+grid+stability+simulated+data |
| Download | https://archive.ics.uci.edu/static/public/471/electrical+grid+stability+simulated+data.zip, downloaded 22 December 2026 |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| Changes | None: the CSV from the zip file is stored unchanged |
| SHA-256 | `7afc3154fed9cd65258b3403b60381fe6b0d832bf817a1ea4866395d05a84a83` |

| Column | Quantity | Unit |
|---|---|---|
| tau1–tau4 | Reaction time of each participant (1 = producer) | s |
| p1–p4 | Nominal power, produced (+) or consumed (−) | s<sup>−2</sup> |
| g1–g4 | Coefficient proportional to price elasticity | s<sup>−1</sup> |
| stab | Largest real part of the characteristic roots; > 0 means unstable (target) | s<sup>−1</sup> |
| stabf | Label "stable" or "unstable" (not used: it is the sign of stab) | – |

## Week 9 lab dataset (not part of the project)

`ccpp.csv` in the repository root: P. Tüfekci and H. Kaya, "Combined Cycle Power Plant," UCI Machine Learning Repository, 2014, doi:10.24432/C5002N. CC BY 4.0. Downloaded from the EEE213 Week 9 lesson page. Used only by the Week 9–10 lab scripts and the Week 10 slides.
