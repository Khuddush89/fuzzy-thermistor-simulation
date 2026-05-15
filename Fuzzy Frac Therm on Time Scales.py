import numpy as np
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# Parameters (same as in Example 5.1)
# ----------------------------------------------------------------------
alpha = 0.8
a_const = 0.1
lam = 0.1
y0_tri = (0.5, 1.0, 1.5)   # triangular fuzzy number (L, core, R)
m = 1

# Time scale
T_vals = np.array([1, 2, 4, 8, 16])
mu = np.array([1, 2, 4, 8, 0])
n_points = len(T_vals)

# Precompute t^{alpha-1} for t = 1,2,4,8 (integral over [1,16) only)
t_pow = T_vals[:-1] ** (alpha - 1)      # shape (4,)

# ----------------------------------------------------------------------
# Exponential functions on time scale
# ----------------------------------------------------------------------
def e_a(t, s):
    """Exponential function e_a(t,s) for constant a=0.1."""
    if t < s:
        return 1.0 / e_a(s, t)
    prod = 1.0
    for i, tau in enumerate(T_vals):
        if tau >= s and tau < t:
            prod *= (1 + a_const * mu[i])
    return prod

def e_ominus_a(t, s):
    return 1.0 / e_a(t, s)

# Precompute e_a(t_n, 1) and e_a(sigma(t_k), 1)
e_a_t0 = np.array([e_a(t, T_vals[0]) for t in T_vals])
sigma_points = [2, 4, 8, 16]
e_a_sigma_t0 = np.array([e_a(sp, T_vals[0]) for sp in sigma_points])

# ----------------------------------------------------------------------
# Compute fuzzy solution (all α-cuts) for a given Phi
# ----------------------------------------------------------------------
def solve_fuzzy_for_Phi(Phi):
    """
    Returns a tuple (yL_all, yU_all) where each is a list over α values.
    yL_all[a][i] = lower endpoint at time T_vals[i] for α = alphas[a]
    """
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    n_alpha = len(alphas)
    yL_all = np.zeros((n_alpha, n_points))
    yU_all = np.zeros((n_alpha, n_points))

    for a_idx, a in enumerate(alphas):
        # initial α‑cut
        L0 = y0_tri[0] + a * (y0_tri[1] - y0_tri[0])
        U0 = y0_tri[2] - a * (y0_tri[2] - y0_tri[1])
        yL = np.zeros(n_points)
        yU = np.zeros(n_points)
        yL[0] = L0
        yU[0] = U0

        for n in range(1, n_points):
            sumL = 0.0
            sumU = 0.0
            for k in range(n):
                termL = (yL[k] + 1.0) * e_a_t0[n] / e_a_sigma_t0[k] * mu[k] * t_pow[k]
                termU = (yU[k] + 1.0) * e_a_t0[n] / e_a_sigma_t0[k] * mu[k] * t_pow[k]
                sumL += termL
                sumU += termU
            yL[n] = L0 * e_a_t0[n] + (lam / (Phi * Phi)) * sumL
            yU[n] = U0 * e_a_t0[n] + (lam / (Phi * Phi)) * sumU
        yL_all[a_idx, :] = yL
        yU_all[a_idx, :] = yU
    return yL_all, yU_all, alphas

# ----------------------------------------------------------------------
# Fixed‑point iteration for Phi using the α=0 upper bound
# ----------------------------------------------------------------------
def compute_Phi():
    # Integral I = ∫ Δ^α ζ
    I = np.sum(t_pow * mu[:-1])
    print(f"I = {I:.6f}")
    Phi_old = m * I    # initial guess
    print("Fixed-point iteration for Φ (using α=0 upper envelope):")
    for it in range(20):
        # Compute fuzzy solution with current Phi_old
        yL_all, yU_all, alphas = solve_fuzzy_for_Phi(Phi_old)
        # Upper bound at α=0 (index 0) at times t=1,2,4,8
        upper0 = yU_all[0, :-1]      # exclude t=16 (not in integral)
        sum_D = np.sum(upper0 * mu[:-1] * t_pow)   # ∫ D(y(t),0) Δ^α t
        Phi_new = sum_D + I
        print(f"iter {it+1}: Phi = {Phi_new:.6f}")
        if abs(Phi_new - Phi_old) < 1e-8:
            break
        Phi_old = Phi_new
    return Phi_new, yL_all, yU_all, alphas

# Compute the consistent Phi and the fuzzy solution
Phi_final, yL_all, yU_all, alphas = compute_Phi()
print(f"\nFinal self‑consistent Φ = {Phi_final:.6f}\n")

# ----------------------------------------------------------------------
# Print tables
# ----------------------------------------------------------------------
print("Table 1: α-cut intervals of fuzzy temperature")
print("t (h)   α=0.0          α=0.25         α=0.5          α=0.75         α=1.0")
for i, t in enumerate(T_vals):
    row = f"{t:3d}    "
    for a_idx in range(len(alphas)):
        if alphas[a_idx] == 1.0:
            row += f"{yL_all[a_idx, i]:8.3f}       "
        else:
            row += f"[{yL_all[a_idx, i]:6.3f}, {yU_all[a_idx, i]:6.3f}]  "
    print(row)

print("\nTable 2: Uncertainty width w(t) and relative reduction")
print("t (h)   width w(t)   reduction(%)   crisp value")
initial_width = yU_all[0, 0] - yL_all[0, 0]
for i, t in enumerate(T_vals):
    width = yU_all[0, i] - yL_all[0, i]
    red = (1.0 - width / initial_width) * 100 if i > 0 else 0.0
    crisp = yL_all[-1, i]   # α=1 is the core
    print(f"{t:3d}    {width:8.6f}    {red:8.2f}%     {crisp:8.4f}")

# ----------------------------------------------------------------------
# Plot 1: Midpoint trajectory for α=0.75
# ----------------------------------------------------------------------
idx75 = alphas.index(0.75)
mid = [(yL_all[idx75, i] + yU_all[idx75, i]) / 2 for i in range(n_points)]
plt.figure(figsize=(8,5))
plt.plot(T_vals, mid, 'bo-', label='midpoint (α=0.75)')
plt.xlabel('Time t (h)')
plt.ylabel('Temperature (°C)')
plt.title('Midpoint trajectory of fuzzy temperature (α=0.75)')
plt.grid(True, linestyle='--')
plt.legend()
plt.savefig('midpoint_trajectory.png', dpi=300)
plt.show()

# ----------------------------------------------------------------------
# Plot 2: Uncertainty width evolution (α=0 cut)
# ----------------------------------------------------------------------
widths = [yU_all[0, i] - yL_all[0, i] for i in range(n_points)]
plt.figure(figsize=(8,5))
plt.bar(T_vals, widths, width=0.6, color='orange', edgecolor='black')
plt.xlabel('Time t (h)')
plt.ylabel('Uncertainty width')
plt.title('Width of α=0 cut')
plt.grid(axis='y', linestyle='--')
plt.savefig('uncertainty_width.png', dpi=300)
plt.show()

# ----------------------------------------------------------------------
# Plot 3: Fuzzy solution with all α-cuts (filled areas)
# ----------------------------------------------------------------------
plt.figure(figsize=(10,6))
colors = ['red', 'orange', 'green', 'blue', 'black']
for a_idx, a in enumerate(alphas):
    yL = yL_all[a_idx, :]
    yU = yU_all[a_idx, :]
    if a == 1.0:
        plt.plot(T_vals, yL, color=colors[a_idx], linestyle='-', marker='o',
                 label=f'α={a} (core)')
    else:
        plt.fill_between(T_vals, yL, yU, color=colors[a_idx], alpha=0.3,
                         label=f'α={a}')
        plt.plot(T_vals, yL, color=colors[a_idx], linestyle='--', linewidth=0.5)
        plt.plot(T_vals, yU, color=colors[a_idx], linestyle='--', linewidth=0.5)
plt.xlabel('Time t (h)')
plt.ylabel('Temperature (°C)')
plt.title('Fuzzy temperature solution with α-cuts')
plt.legend()
plt.grid(True, linestyle='--')
plt.savefig('fuzzy_solution.png', dpi=300)
plt.show()