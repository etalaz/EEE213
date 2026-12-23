"""Diode-resistor operating point solved with Newton-Raphson.

Circuit: source Vs in series with resistor R and a diode.
Unknown: diode voltage Vd (V).
Run from the repository folder:   python code/numerical.py
Prints every number shown on numerical.md and writes figures/numerical_convergence.png.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.special import lambertw

# Parameters (all in one place)
Vs = 5.0        # source voltage, V
R = 1000.0      # resistance, ohm
Is = 1e-12      # diode saturation current, A
n = 1.0         # ideality factor, dimensionless
VT = 0.02585    # thermal voltage at about 300 K, V
nVT = n * VT

# Method settings
vd0 = 0.6           # starting guess, V
tol_f = 1e-10       # residual tolerance, A
tol_step = 1e-10    # step tolerance, V
max_iter = 50       # iteration limit, count


def f(vd):
    """Residual, A: diode current minus resistor current."""
    return Is * (np.exp(vd / nVT) - 1.0) - (Vs - vd) / R


def df(vd):
    """Derivative of f with respect to Vd, A/V (derived by hand)."""
    return Is / nVT * np.exp(vd / nVT) + 1.0 / R


print(f"Parameters: Vs = {Vs} V, R = {R:.0f} ohm, Is = {Is:.0e} A, n = {n}, VT = {VT} V")
print(f"Start Vd0 = {vd0} V, tolerances {tol_f:.0e} A and {tol_step:.0e} V, at most {max_iter} iterations\n")

# Section 4: Newton-Raphson iteration
vd = vd0
history = [(0, vd, f(vd), np.nan)]
print(f"{'k':>2} {'Vd (V)':>12} {'f(Vd) (A)':>14} {'step (V)':>14}")
print(f"{0:>2} {vd:12.9f} {f(vd):14.6e} {'-':>14}")
converged = False
for k in range(1, max_iter + 1):
    step = -f(vd) / df(vd)
    vd += step
    history.append((k, vd, f(vd), step))
    print(f"{k:>2} {vd:12.9f} {f(vd):14.6e} {step:14.6e}")
    if abs(f(vd)) < tol_f and abs(step) < tol_step:
        converged = True
        break
if not converged:
    raise SystemExit(f"FAILED: no convergence after {max_iter} iterations")

i_newton = (Vs - vd) / R
print(f"\nNewton-Raphson: Vd = {vd:.6f} V, Id = {i_newton * 1e3:.6f} mA, iterations = {k} (count)")
print(f"Voltage across the resistor: {Vs - vd:.6f} V")
p_diode = vd * i_newton
p_resistor = (Vs - vd) * i_newton
print(f"Power: diode {p_diode * 1e3:.3f} mW, resistor {p_resistor * 1e3:.3f} mW, "
      f"source {Vs * i_newton * 1e3:.3f} mW")
print(f"Stopping rule: |f| < {tol_f:.0e} A and |step| < {tol_step:.0e} V, at most {max_iter} iterations")

# Section 5a: finite-difference check of the hand-derived derivative
h = 1e-6  # V
fd = (f(vd + h) - f(vd)) / h
print(f"\nDerivative at the solution: hand {df(vd):.6f} A/V, finite difference {fd:.6f} A/V (h = {h:.0e} V)")
print(f"Difference: {abs(df(vd) - fd):.2e} A/V, relative {abs(df(vd) - fd) / df(vd):.2e} (dimensionless)")

# Section 5b: independent checks with different methods
w = lambertw(R * Is / nVT * np.exp((Vs + R * Is) / nVT)).real
i_lambert = nVT / R * w - Is
vd_lambert = Vs - R * i_lambert
vd_brent = brentq(f, 0.0, Vs, xtol=1e-14)
print(f"\nLambert W:      Vd = {vd_lambert:.6f} V, Id = {i_lambert * 1e3:.6f} mA")
print(f"Brent:          Vd = {vd_brent:.6f} V, Id = {(Vs - vd_brent) / R * 1e3:.6f} mA")
print(f"Agreement: |Newton - Lambert W| = {abs(vd - vd_lambert):.2e} V, |Newton - Brent| = {abs(vd - vd_brent):.2e} V")

# Section 4 figure: residual against iteration on a logarithmic axis
ks = [row[0] for row in history]
residuals = [abs(row[2]) for row in history]
fig, ax = plt.subplots(figsize=(6.5, 4), dpi=200)
ax.semilogy(ks, residuals, marker="o", color="#0b5cad", lw=2, label="|f(Vd)|")
ax.axhline(tol_f, color="#c62828", ls="--", lw=1.2, label=f"tolerance {tol_f:.0e} A")
ax.set_xlabel("Iteration k (count)")
ax.set_ylabel("Residual |f(Vd)| (A)")
ax.set_title("Newton-Raphson: diode-resistor operating point")
ax.set_xticks(ks)
ax.grid(alpha=0.25, which="both")
ax.legend(frameon=False)
fig.tight_layout()
fig_dir = Path(__file__).resolve().parent.parent / "figures"
fig_dir.mkdir(exist_ok=True)
fig.savefig(fig_dir / "numerical_convergence.png")
print("\nsaved figures/numerical_convergence.png")
