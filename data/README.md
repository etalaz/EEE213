# Data: combined cycle power plant

The data file is `ccpp.csv` in the repository root, next to the scripts that read it.

## Source and licence

P. Tüfekci and H. Kaya, "Combined Cycle Power Plant," UCI Machine Learning Repository, 2014, doi:10.24432/C5002N.
Licence: CC BY 4.0. Downloaded from the EEE213 Week 09 lesson page.

## Contents

Hourly averages from a combined cycle power plant (gas and steam turbines), 2006–2011, full load only.
9,568 rows (count), 5 columns, one header line.

| Column | Quantity | Unit |
|---|---|---|
| AT | Ambient air temperature | °C |
| V | Steam-turbine exhaust vacuum | cm Hg |
| AP | Ambient air pressure | mbar |
| RH | Relative humidity | % |
| PE | Net electrical energy output (target) | MW |

## Checks (from `w09.py`)

- Missing values: 0 (count).
- Exact duplicate rows: 41 (count). Decision: kept.
- Ranges: AT 1.81–37.11 °C, V 25.36–81.56 cm Hg, AP 992.89–1033.30 mbar, RH 25.56–100.16 %, PE 420.26–495.76 MW.
  RH slightly above 100 % is treated as a small measurement error.

## Split

Training set: the first 7,654 rows. Test set: the last 1,914 rows (counts). No shuffling.
