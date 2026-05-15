# Fuzzy Fractional Thermistor Model on a Time Scale

This repository contains the Python implementation of the numerical simulation for the fuzzy fractional thermistor problem described in the paper:

> *M. Khuddush, S. G. Georgiev, "Fuzzy Fractional Order Nonlocal Thermistor Initial Value Problem on Time Scales"*

The model is defined on the discrete time scale $\mathbb{T} = \{1,2,4,8,16\}$ with a conformable fuzzy fractional derivative of order $\alpha = 0.8$. The nonlinearity is $f(u) = u + \tilde{1}$, and the nonlocal denominator is determined self‑consistently via a fixed‑point iteration.

## Contents

- `thermistor_simulation.py` – Main script that computes the fuzzy solution, outputs tables, and generates three figures:
  - Midpoint trajectory for $\alpha = 0.75$,
  - Uncertainty width evolution (α=0 cut),
  - Nested α‑cuts (filled area plot).
- `requirements.txt` – Required Python packages (`numpy`, `matplotlib`).
- `output/` – Folder containing the generated figures and console output (tables).

