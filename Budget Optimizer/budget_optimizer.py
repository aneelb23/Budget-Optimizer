"""
Budget Optimizer — Power-Law (FFA) Model
=========================================
Uses a diminishing-returns power-law curve:
    FFA = alpha * Spend^beta

Maximize total FFA across channels subject to:
  - Total spend == pool budget
  - Per-channel spend within [floor, cap] guardrails

Dependencies: numpy, scipy
    pip install numpy scipy

Usage:
    python budget_optimizer.py

To customise:
  - Edit CHANNELS, BETAS, ALPHAS with your channel data
  - Edit TOTAL_POOL_BUDGET, HISTORICAL_SPEND
  - Adjust FLOOR_PCT / CAP_PCT guardrail multipliers
"""

import numpy as np
from scipy.optimize import minimize

# ── 1. Channel Configuration ──────────────────────────────────────────────────

CHANNELS = ['Google Search', 'Applovin', 'Liftoff']

# Elasticity (beta): higher = steeper returns curve, more budget priority
BETAS = np.array([0.747, 0.629, 0.248])

# Alpha: base efficiency coefficient (FFA at $1 spend) — replace with fitted values
ALPHAS = np.array([12.5, 8.2, 45.0])

# ── 2. Budget & Guardrails ────────────────────────────────────────────────────

TOTAL_POOL_BUDGET = 1_000_000   # Total budget to allocate across all channels

# Historical baseline spend per channel (used to derive floor/cap)
# Replace with your actual Q-period historical actuals
HISTORICAL_SPEND = np.array([333_333.33, 333_333.33, 333_333.33])

FLOOR_PCT = 0.50   # Floor = 50% of historical spend
CAP_PCT   = 2.50   # Cap   = 250% of historical spend

# ── 3. Derived Guardrails ─────────────────────────────────────────────────────

floors = HISTORICAL_SPEND * FLOOR_PCT
caps   = HISTORICAL_SPEND * CAP_PCT

# ── 4. Objective & Gradient ───────────────────────────────────────────────────

def objective(spend):
    """Negative total FFA (scipy minimizes, so negate to maximize)."""
    return -np.sum(ALPHAS * (spend ** BETAS))

def gradient(spend):
    """Analytical gradient — speeds up SLSQP convergence."""
    return -(ALPHAS * BETAS * (spend ** (BETAS - 1)))

# ── 5. Constraints & Bounds ───────────────────────────────────────────────────

constraints = {'type': 'eq', 'fun': lambda x: np.sum(x) - TOTAL_POOL_BUDGET}
bounds = list(zip(floors, caps))

# Warm start: equal allocation
initial_guess = HISTORICAL_SPEND.copy()

# ── 6. Solve ──────────────────────────────────────────────────────────────────

result = minimize(
    objective,
    initial_guess,
    jac=gradient,
    method='SLSQP',
    bounds=bounds,
    constraints=constraints,
    options={'ftol': 1e-9, 'maxiter': 2000}
)

# ── 7. Output ─────────────────────────────────────────────────────────────────

if result.success or np.isclose(np.sum(result.x), TOTAL_POOL_BUDGET, rtol=1e-4):
    spend = result.x
    ffa   = ALPHAS * (spend ** BETAS)

    print("\n=== Optimized Budget Allocation ===")
    print(f"{'Channel':<20} {'Spend':>14} {'% Budget':>10} {'Est. FFA':>12}  Status")
    print("-" * 72)
    for i, ch in enumerate(CHANNELS):
        at_cap   = spend[i] >= caps[i]   * 0.999
        at_floor = spend[i] <= floors[i] * 1.001
        status   = "AT CAP ▲" if at_cap else ("AT FLOOR ▼" if at_floor else "✓")
        print(f"{ch:<20} ${spend[i]:>13,.2f} {spend[i]/TOTAL_POOL_BUDGET*100:>9.1f}%"
              f" {ffa[i]:>11,.1f}  {status}")
    print("-" * 72)
    print(f"{'TOTAL':<20} ${sum(spend):>13,.2f} {'100.0%':>10} {sum(ffa):>11,.1f}")
    print(f"\nSolver: {result.message}\n")
else:
    print("Optimization failed:", result.message)
