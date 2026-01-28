"""
Observable Calculations for DDMC

Based on arXiv:1612.05184 - Determinant Diagrammatic Monte Carlo

Key observables from the paper:
1. Double occupancy: D = <n↑n↓>
2. Pressure: P
3. Density: n

Paper parameters: U/t = 4, βt = 5, half-filling (μ = U/2 = 2t)

Numerical results from Figure 3 (left panel):
- Double occupancy D ≈ 0.143 at order 8 (converged)
- DiagMC extrapolated: D ≈ 0.1431

From Figure 3 (right panel):
- Pressure P ≈ 1.774200 at high orders (converged)
"""

import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass


# ============================================================
# PAPER BENCHMARK VALUES
# ============================================================

# From Figure 3 of arXiv:1612.05184
# Parameters: U/t = 4, βt = 5, half-filling
PAPER_PARAMS = {
    'U_over_t': 4.0,
    'beta_t': 5.0,
    't': 1.0,
    'U': 4.0,
    'beta': 5.0,
    'mu': 2.0,  # Half-filling: μ = U/2
}

# Double occupancy from Figure 3 (left panel)
# Values read from the plot at different truncation orders
DOUBLE_OCCUPANCY_VS_ORDER = {
    2: 0.1460,   # Approximate from plot
    3: 0.1425,   # Approximate from plot
    4: 0.1437,   # Approximate from plot
    5: 0.1433,   # Approximate from plot
    6: 0.1434,   # Approximate from plot
    7: 0.1434,   # Approximate from plot
    8: 0.1434,   # Converged value
}

# DiagMC extrapolated value (green point in Fig 3)
DOUBLE_OCCUPANCY_DIAGMC = 0.1431

# Final converged double occupancy
DOUBLE_OCCUPANCY_CONVERGED = 0.1434

# Error estimate from figure
DOUBLE_OCCUPANCY_ERROR = 0.001

# Pressure from Figure 3 (right panel)
# Note: These are very precise values showing convergence
PRESSURE_VS_ORDER = {
    6: 1.774214,
    7: 1.774192,
    8: 1.774204,
    9: 1.774202,
    10: 1.774202,
    11: 1.774200,
}

PRESSURE_CONVERGED = 1.774200
PRESSURE_ERROR = 0.000005


# ============================================================
# PERTURBATION THEORY COEFFICIENTS
# ============================================================

def double_occupancy_perturbative(U: float, t: float, beta: float, 
                                   max_order: int = 2) -> float:
    """
    Compute double occupancy using perturbation theory.
    
    At zeroth order (U=0): D = <n↑><n↓> = 0.25 (at half-filling)
    
    First order correction: D^(1) = ...
    
    This is a simplified placeholder - full calculation requires
    the DDMC algorithm.
    """
    # Zeroth order: independent particles
    n_sigma = 0.5  # Half-filling
    D0 = n_sigma * n_sigma  # = 0.25
    
    if max_order == 0:
        return D0
    
    # Higher orders require actual DDMC computation
    # For now, return the zeroth order
    return D0


def pressure_free_fermion_2d(t: float, mu: float, beta: float, 
                              n_k: int = 256) -> float:
    """
    Compute the pressure for free fermions on a 2D square lattice.
    
    P = (1/β) * (1/N) * Σ_k ln(1 + e^{-β(εk - μ)})
    
    For the grand canonical ensemble.
    """
    kx = np.linspace(0, 2*np.pi, n_k, endpoint=False)
    ky = np.linspace(0, 2*np.pi, n_k, endpoint=False)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    
    # Dispersion
    eps_k = -2.0 * t * (np.cos(KX) + np.cos(KY))
    
    # Argument for log
    x = -beta * (eps_k - mu)
    
    # Stable computation of ln(1 + e^x)
    # For x > 0: ln(1 + e^x) = x + ln(1 + e^{-x})
    # For x < 0: ln(1 + e^x) = ln(1 + e^x)
    log_term = np.where(x > 0,
                        x + np.log1p(np.exp(-x)),
                        np.log1p(np.exp(x)))
    
    # Pressure per site (multiply by 2 for spin)
    P = (2.0 / beta) * np.mean(log_term)
    
    return P


def energy_free_fermion_2d(t: float, mu: float, beta: float,
                           n_k: int = 256) -> float:
    """
    Compute the energy for free fermions on a 2D square lattice.
    
    E = (1/N) * Σ_k εk * f(εk)
    """
    kx = np.linspace(0, 2*np.pi, n_k, endpoint=False)
    ky = np.linspace(0, 2*np.pi, n_k, endpoint=False)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    
    # Dispersion
    eps_k = -2.0 * t * (np.cos(KX) + np.cos(KY))
    
    # Fermi function (stable computation)
    x = beta * (eps_k - mu)
    f_k = np.where(x > 0,
                   np.exp(-x) / (1.0 + np.exp(-x)),
                   1.0 / (1.0 + np.exp(x)))
    
    # Energy per site (multiply by 2 for spin)
    E = 2.0 * np.mean(eps_k * f_k)
    
    return E


# ============================================================
# ATOMIC LIMIT (t=0) - EXACT RESULTS
# ============================================================

def double_occupancy_atomic_limit(U: float, mu: float, beta: float) -> float:
    """
    Exact double occupancy in the atomic limit (t=0).
    
    D = <n↑n↓> = e^{-β(U-2μ)} / Z
    
    where Z = 1 + 2e^{βμ} + e^{-β(U-2μ)}
    
    At half-filling (μ = U/2):
    D = e^{0} / (1 + 2e^{βU/2} + e^{0}) = 1 / (2 + 2e^{βU/2})
    """
    # Energies: E0=0, E1=-μ (×2 for spin), E2=U-2μ
    Z = 1.0 + 2.0 * np.exp(beta * mu) + np.exp(-beta * (U - 2*mu))
    D = np.exp(-beta * (U - 2*mu)) / Z
    return D


def density_atomic_limit(U: float, mu: float, beta: float) -> float:
    """
    Exact density in the atomic limit (t=0).
    
    n = (2e^{βμ} + 2e^{-β(U-2μ)}) / Z
    """
    Z = 1.0 + 2.0 * np.exp(beta * mu) + np.exp(-beta * (U - 2*mu))
    n = (2.0 * np.exp(beta * mu) + 2.0 * np.exp(-beta * (U - 2*mu))) / Z
    return n


def pressure_atomic_limit(U: float, mu: float, beta: float) -> float:
    """
    Exact pressure in the atomic limit (t=0).
    
    P = (1/β) * ln(Z)
    
    where Z = 1 + 2e^{βμ} + e^{-β(U-2μ)}
    """
    Z = 1.0 + 2.0 * np.exp(beta * mu) + np.exp(-beta * (U - 2*mu))
    P = np.log(Z) / beta
    return P


# ============================================================
# PERTURBATION SERIES STRUCTURE
# ============================================================

@dataclass
class PerturbationCoefficient:
    """
    Represents a coefficient in the perturbation series.
    
    For observable O:
    O = Σ_n c_n * U^n
    """
    order: int
    value: float
    error: Optional[float] = None


def compute_perturbation_series(coefficients: List[PerturbationCoefficient],
                                U: float, max_order: Optional[int] = None) -> float:
    """
    Evaluate a perturbation series at given U.
    
    O(U) = Σ_{n=0}^{max_order} c_n * U^n
    """
    if max_order is None:
        max_order = max(c.order for c in coefficients)
    
    result = 0.0
    for c in coefficients:
        if c.order <= max_order:
            result += c.value * (U ** c.order)
    
    return result


# ============================================================
# CONVERGENCE CHECK
# ============================================================

def check_convergence(values_by_order: dict, threshold: float = 1e-4) -> Tuple[bool, int, float]:
    """
    Check if a series has converged.
    
    Returns:
    - converged: bool
    - converged_order: int (order at which convergence occurred)
    - converged_value: float
    """
    orders = sorted(values_by_order.keys())
    
    if len(orders) < 2:
        return False, orders[-1], values_by_order[orders[-1]]
    
    for i in range(1, len(orders)):
        diff = abs(values_by_order[orders[i]] - values_by_order[orders[i-1]])
        if diff < threshold:
            return True, orders[i], values_by_order[orders[i]]
    
    return False, orders[-1], values_by_order[orders[-1]]

