"""
Free Green's Function in the Thermodynamic Limit

Based on arXiv:1612.05184 - Determinant Diagrammatic Monte Carlo
For the 2D square lattice Hubbard model.

The free Green's function in the TL is:
G0(r, τ) = ∫_{BZ} d²k/(2π)² * f(εk) * e^{ik·r} * e^{-(εk-μ)τ}

where:
- εk = -2t(cos(kx) + cos(ky)) is the dispersion
- f(ε) = 1/(e^{β(ε-μ)} + 1) is the Fermi function
- τ ∈ [0, β) is the imaginary time
"""

import numpy as np
from scipy import fft
from typing import Tuple, Optional
from functools import lru_cache


class FreeGreenFunction:
    """
    Free fermionic Green's function for the 2D Hubbard model
    in the thermodynamic limit.
    
    Parameters
    ----------
    t : float
        Hopping amplitude (default: 1.0, sets energy scale)
    mu : float
        Chemical potential
    beta : float
        Inverse temperature (β = 1/T)
    n_k : int
        Number of k-points in each direction for BZ integration
    n_tau : int
        Number of imaginary time points
    """
    
    def __init__(self, t: float = 1.0, mu: float = 0.0, beta: float = 5.0,
                 n_k: int = 64, n_tau: int = 256):
        self.t = t
        self.mu = mu
        self.beta = beta
        self.n_k = n_k
        self.n_tau = n_tau
        
        # Precompute the Green's function on a grid
        self._precompute()
    
    def _dispersion(self, kx: np.ndarray, ky: np.ndarray) -> np.ndarray:
        """
        2D square lattice tight-binding dispersion.
        εk = -2t(cos(kx) + cos(ky))
        """
        return -2.0 * self.t * (np.cos(kx) + np.cos(ky))
    
    def _fermi_function(self, energy: np.ndarray) -> np.ndarray:
        """
        Fermi-Dirac distribution.
        f(ε) = 1 / (exp(β(ε-μ)) + 1)
        
        Uses stable computation to avoid overflow.
        """
        x = self.beta * (energy - self.mu)
        # Stable computation
        result = np.zeros_like(x)
        pos_mask = x > 0
        neg_mask = ~pos_mask
        
        result[pos_mask] = np.exp(-x[pos_mask]) / (1.0 + np.exp(-x[pos_mask]))
        result[neg_mask] = 1.0 / (1.0 + np.exp(x[neg_mask]))
        
        return result
    
    def _precompute(self):
        """
        Precompute G0(r, τ) on a real-space and imaginary-time grid
        using FFT.
        
        The Green's function in momentum space is:
        G0(k, τ) = -(1 - n_F(ξk)) * e^{-ξk τ}  for 0 < τ < β
        
        where ξk = εk - μ and n_F(ξ) = 1/(e^{βξ} + 1)
        
        For numerical stability, we use the equivalent form:
        G0(k, τ) = -e^{ξk(β - τ)} / (1 + e^{βξk})
        
        This form is stable for all τ ∈ [0, β] and all ξk.
        
        Antiperiodicity: G0(τ+β) = -G0(τ)
        Jump condition: G0(0^+) - G0(0^-) = -1
        """
        # k-space grid
        kx = np.linspace(0, 2*np.pi, self.n_k, endpoint=False)
        ky = np.linspace(0, 2*np.pi, self.n_k, endpoint=False)
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        
        # Dispersion: ξk = εk - μ
        eps_k = self._dispersion(KX, KY)
        xi_k = eps_k - self.mu
        
        # Imaginary time grid (only positive τ since we handle negative via antiperiodicity)
        self.tau_grid = np.linspace(0, self.beta, self.n_tau, endpoint=False)
        
        # Precompute 1/(1 + e^{βξk}) for stability
        # Use the stable form to avoid overflow
        beta_xi = self.beta * xi_k
        # For large positive beta_xi: 1/(1+e^{βξ}) ≈ e^{-βξ}
        # For large negative beta_xi: 1/(1+e^{βξ}) ≈ 1
        denom = np.where(beta_xi > 0,
                        1.0 + np.exp(-beta_xi),  # = e^{-βξ}(e^{βξ} + 1)
                        1.0 + np.exp(beta_xi))
        
        # Compute G0(r, τ) for each tau using FFT
        self.G0_grid = np.zeros((self.n_k, self.n_k, self.n_tau), dtype=complex)
        
        for i, tau in enumerate(self.tau_grid):
            # G0(k, τ) = -e^{ξk(β - τ)} / (1 + e^{βξk})
            # Stable computation:
            exponent = xi_k * (self.beta - tau)
            
            # Split into positive and negative exponents for stability
            G0_k = np.where(beta_xi > 0,
                           -np.exp(exponent - beta_xi) / denom,  # = -e^{ξk(β-τ)-βξk} / (e^{-βξ} + 1)
                           -np.exp(exponent) / denom)
            
            # FFT to real space: G0(r, τ) = (1/N) Σ_k e^{ik·r} G0(k, τ)
            # numpy's ifft2 already includes the 1/N factor
            self.G0_grid[:, :, i] = fft.ifft2(G0_k)
        
        # Store real-space coordinates
        self.r_grid = np.arange(self.n_k)
    
    def __call__(self, rx: int, ry: int, tau: float) -> complex:
        """
        Get G0(r, τ) by interpolation.
        
        Parameters
        ----------
        rx, ry : int
            Real-space coordinates (lattice units)
        tau : float
            Imaginary time in [0, β)
        
        Returns
        -------
        complex
            The Green's function value
        """
        # Handle periodicity in real space
        rx = rx % self.n_k
        ry = ry % self.n_k
        
        # Handle antiperiodicity in imaginary time
        sign = 1.0
        while tau < 0:
            tau += self.beta
            sign *= -1.0
        while tau >= self.beta:
            tau -= self.beta
            sign *= -1.0
        
        # Linear interpolation in tau
        dtau = self.beta / self.n_tau
        i_tau = tau / dtau
        i_low = int(i_tau) % self.n_tau
        i_high = (i_low + 1) % self.n_tau
        w = i_tau - int(i_tau)
        
        G0 = (1.0 - w) * self.G0_grid[rx, ry, i_low] + w * self.G0_grid[rx, ry, i_high]
        
        return sign * G0
    
    def at_equal_time(self, rx: int, ry: int) -> float:
        """
        Equal-time Green's function G0(r, τ=0^-).
        
        Using the standard convention G(τ) = -<T_τ c(τ) c†(0)>:
        - G(0^+) = -<c c†> = n - 1  (for r=0)
        - G(0^-) = <c† c> = n       (for r=0)
        - Jump: G(0^+) - G(0^-) = -1
        
        Via antiperiodicity: G(0^-) = -G(β^-)
        """
        # Use τ very close to β (which equals 0^- via antiperiodicity with sign flip)
        tau_near_beta = self.beta * (1 - 1e-6)
        G0_beta_minus = self(rx, ry, tau_near_beta)
        # G0(0^-) = -G0(β^-)
        return (-G0_beta_minus).real
    
    def density(self) -> float:
        """
        Compute the particle density: n = <n↑> + <n↓> = 2<n_σ>
        
        For a single spin species:
        <n_σ> = (1/N) Σ_k f(εk)
        
        This is computed directly from the Fermi function, which is more accurate
        than extracting it from G0(0, 0^-).
        """
        # k-space grid
        kx = np.linspace(0, 2*np.pi, self.n_k, endpoint=False)
        ky = np.linspace(0, 2*np.pi, self.n_k, endpoint=False)
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        
        eps_k = self._dispersion(KX, KY)
        f_k = self._fermi_function(eps_k)
        
        # Single-spin density
        n_sigma = np.mean(f_k)
        
        # Total density (both spins)
        return 2.0 * n_sigma


def analytical_G0_atomic_limit(tau: float, beta: float, mu: float) -> float:
    """
    Analytical Green's function in the atomic limit (t=0).
    
    For a single site with no hopping, the Green's function is:
    G0(τ) = -f(-μ) * e^{μτ}  for 0 < τ < β
    
    where f(ε) = 1/(e^{βε} + 1)
    
    Antiperiodicity: G0(τ + β) = -G0(τ)
    """
    # Handle antiperiodicity
    sign = 1.0
    while tau < 0:
        tau += beta
        sign *= -1.0
    while tau >= beta:
        tau -= beta
        sign *= -1.0
    
    # Now tau is in [0, β)
    # f(-μ) = 1/(e^{-βμ} + 1)
    x = -beta * mu
    if x > 0:
        f = np.exp(-x) / (1.0 + np.exp(-x))
    else:
        f = 1.0 / (1.0 + np.exp(x))
    
    # G0(τ) = -f(-μ) * e^{μτ} for τ ∈ [0, β)
    G0_value = -f * np.exp(mu * tau)
    
    return sign * G0_value


def analytical_density_free_fermion_2d(t: float, mu: float, beta: float, 
                                        n_k: int = 256, total: bool = True) -> float:
    """
    Compute the density for free fermions on a 2D square lattice.
    
    Single-spin density: n_σ = (1/N) Σ_k f(εk)
    Total density: n = 2 * n_σ (both spins)
    
    This is exact in the limit n_k → ∞.
    
    Parameters
    ----------
    t : float
        Hopping amplitude
    mu : float
        Chemical potential
    beta : float
        Inverse temperature
    n_k : int
        Number of k-points per direction
    total : bool
        If True, return total density (both spins). If False, single-spin density.
    
    Returns
    -------
    float
        Density
    """
    kx = np.linspace(0, 2*np.pi, n_k, endpoint=False)
    ky = np.linspace(0, 2*np.pi, n_k, endpoint=False)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    
    # Dispersion
    eps_k = -2.0 * t * (np.cos(KX) + np.cos(KY))
    
    # Fermi function with stable computation
    x = beta * (eps_k - mu)
    f_k = np.where(x > 0, 
                   np.exp(-x) / (1.0 + np.exp(-x)),
                   1.0 / (1.0 + np.exp(x)))
    
    # Single-spin density
    n_sigma = np.mean(f_k)
    
    if total:
        return 2.0 * n_sigma
    else:
        return n_sigma


def analytical_double_occupancy_atomic_limit(U: float, mu: float, beta: float) -> float:
    """
    Analytical double occupancy in the atomic limit (t=0).
    
    <n↑n↓> = Tr[n↑n↓ e^{-βH}] / Z
    
    For the atomic Hubbard model:
    H = U n↑n↓ - μ(n↑ + n↓)
    
    States: |0⟩, |↑⟩, |↓⟩, |↑↓⟩
    Energies: 0, -μ, -μ, U-2μ
    """
    E0 = 0.0
    E1 = -mu  # |↑⟩ or |↓⟩
    E2 = U - 2*mu  # |↑↓⟩
    
    # Partition function
    Z = np.exp(-beta * E0) + 2 * np.exp(-beta * E1) + np.exp(-beta * E2)
    
    # Double occupancy
    d = np.exp(-beta * E2) / Z
    
    return d

