---
title: "Numerical problem: diode–resistor operating point"
---

[Home](index.md) · **Numerical problem** · [Model](model.md) · [Presentation](presentation.md) · [Code](code.md)

# Numerical problem 1: diode–resistor operating point

Method: Newton–Raphson. Every number on this page is printed by [`code/numerical.py`](code/numerical.py). Run `python code/numerical.py` from the repository folder.

## 1. Problem statement

**Model and assumptions.** A DC voltage source *V*<sub>s</sub> drives a resistor *R* in series with a silicon diode. The diode follows the ideal Shockley equation. Temperature is constant (about 300 K), the circuit is in steady state and the diode has no internal series resistance.

**Unknown.** The diode voltage *V*<sub>d</sub> in V, with 0 < *V*<sub>d</sub> < *V*<sub>s</sub>. The current then follows as *I*<sub>d</sub> = (*V*<sub>s</sub> − *V*<sub>d</sub>) / *R* in A.

| Parameter | Value | Unit | Source |
|---|---:|---|---|
| Source voltage *V*<sub>s</sub> | 5 | V | stated assumption |
| Resistance *R* | 1000 | Ω | stated assumption |
| Saturation current *I*<sub>s</sub> | 1×10<sup>−12</sup> | A | typical textbook value, stated assumption |
| Ideality factor *n* | 1 | dimensionless | ideal-diode assumption |
| Thermal voltage *V*<sub>T</sub> = *kT*/*q* | 0.02585 | V | textbook value at about 300 K |

**Equations.** Diode current *I*<sub>d</sub> = *I*<sub>s</sub> (exp(*V*<sub>d</sub> / (*n V*<sub>T</sub>)) − 1). Resistor current *I*<sub>r</sub> = (*V*<sub>s</sub> − *V*<sub>d</sub>) / *R*. Kirchhoff's current law: *I*<sub>d</sub> = *I*<sub>r</sub>.

**Question.** What are the operating-point voltage *V*<sub>d</sub> (V) and current *I*<sub>d</sub> (mA)?

## 2. Derivation

The residual is the current balance in A. The solution is where it is zero:

*f*(*V*<sub>d</sub>) = *I*<sub>s</sub> (exp(*V*<sub>d</sub> / (*n V*<sub>T</sub>)) − 1) − (*V*<sub>s</sub> − *V*<sub>d</sub>) / *R*  (A)

Derivative, term by term: the derivative of *I*<sub>s</sub> exp(*V*<sub>d</sub> / (*n V*<sub>T</sub>)) is (*I*<sub>s</sub> / (*n V*<sub>T</sub>)) exp(*V*<sub>d</sub> / (*n V*<sub>T</sub>)). The constant −*I*<sub>s</sub> gives 0. The derivative of −(*V*<sub>s</sub> − *V*<sub>d</sub>) / *R* is +1 / *R*.

*f*′(*V*<sub>d</sub>) = (*I*<sub>s</sub> / (*n V*<sub>T</sub>)) exp(*V*<sub>d</sub> / (*n V*<sub>T</sub>)) + 1 / *R*  (A/V)

Both terms are positive, so *f* is strictly increasing and has exactly one root.

## 3. Method

- Newton–Raphson step: *V*<sub>d,k+1</sub> = *V*<sub>d,k</sub> − *f*(*V*<sub>d,k</sub>) / *f*′(*V*<sub>d,k</sub>).
- Starting value: *V*<sub>d,0</sub> = 0.6 V, a typical forward voltage of a silicon diode.
- Convergence criterion: stop when \|*f*\| < 10<sup>−10</sup> A **and** \|step\| < 10<sup>−10</sup> V. Stop with a reported failure after 50 iterations (count).

## 4. Results

| *k* (count) | *V*<sub>d</sub> (V) | *f*(*V*<sub>d</sub>) (A) | step (V) |
|---:|---:|---:|---:|
| 0 | 0.600000000 | 7.631953×10<sup>−3</sup> | – |
| 1 | 0.583638314 | 1.972900×10<sup>−3</sup> | −1.636169×10<sup>−2</sup> |
| 2 | 0.575688420 | 2.734176×10<sup>−4</sup> | −7.949894×10<sup>−3</sup> |
| 3 | 0.574192130 | 7.720213×10<sup>−6</sup> | −1.496290×10<sup>−3</sup> |
| 4 | 0.574147378 | 6.640164×10<sup>−9</sup> | −4.475232×10<sup>−5</sup> |
| 5 | 0.574147339 | 4.935288×10<sup>−15</sup> | −3.855783×10<sup>−8</sup> |
| 6 | 0.574147339 | 8.673617×10<sup>−19</sup> | −2.865807×10<sup>−14</sup> |

**Result after 6 iterations (count): *V*<sub>d</sub> = 0.574147 V, *I*<sub>d</sub> = 4.425853 mA.**

![Residual magnitude on a logarithmic axis against iteration, falling from 7.6e-3 A to 8.7e-19 A in 6 iterations](figures/numerical_convergence.png)

*Figure 1. Newton–Raphson converges quadratically: the residual \|f(V<sub>d</sub>)\| falls from 7.6×10<sup>−3</sup> A to 8.7×10<sup>−19</sup> A in 6 iterations, and from iteration 3 it is roughly squared at each step (7.7×10<sup>−6</sup> → 6.6×10<sup>−9</sup> → 4.9×10<sup>−15</sup> A). Logarithmic axis; dashed line: tolerance 10<sup>−10</sup> A. Source: `code/numerical.py`.*

## 5. Verification

**Finite-difference check** of the hand-derived derivative at the solution, with *h* = 10<sup>−6</sup> V: hand 0.172213 A/V, finite difference 0.172216 A/V. The difference is 3.31×10<sup>−6</sup> A/V (relative 1.92×10<sup>−5</sup>, dimensionless). A difference of order *h* confirms the derivative.

**Independent check** with two methods that do not use the derivative:

| Method | *V*<sub>d</sub> (V) | *I*<sub>d</sub> (mA) | \|*V*<sub>d</sub> − *V*<sub>d,Newton</sub>\| (V) |
|---|---:|---:|---:|
| Newton–Raphson | 0.574147 | 4.425853 | – |
| Closed form with the Lambert W function | 0.574147 | 4.425853 | 0.00 |
| Brent bracketing root finder on [0, 5] V | 0.574147 | 4.425853 | 3.33×10<sup>−16</sup> |

The three methods agree to within 3.33×10<sup>−16</sup> V, the level of double-precision rounding.

## 6. Interpretation

**Claim.** The diode is forward-biased at *V*<sub>d</sub> = 0.574 V and *I*<sub>d</sub> = 4.426 mA.

**Evidence.** Table in section 4 and the independent check in section 5.

**Physical meaning.** The diode takes only 0.574 V of the 5 V source. The resistor takes the remaining 4.426 V and therefore sets the current: 4.426 V / 1000 Ω = 4.426 mA. The diode dissipates 2.541 mW, the resistor 19.588 mW, and the source delivers 22.129 mW. Most of the power is lost in the resistor, not in the diode. Because the diode current grows exponentially with voltage, the diode voltage stays near 0.57 V. The circuit behaves almost like the 5 V source minus a fixed drop.

**Limitation.** The model fixes the temperature. In a real diode both *I*<sub>s</sub> and *V*<sub>T</sub> depend strongly on temperature. A real diode also has a series resistance. The measured *V*<sub>d</sub> can therefore differ from 0.574 V. The value of *I*<sub>s</sub> is an assumption, not a datasheet value.
