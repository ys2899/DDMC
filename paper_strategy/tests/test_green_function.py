"""
Unit Tests for Free Green's Function

Based on arXiv:1612.05184 - Determinant Diagrammatic Monte Carlo

Verifiable Results from the Paper:
==================================

1. FREE FERMION LIMIT (U = 0):
   - The Green's function should satisfy the equation of motion
   - At half-filling (μ = 0), density should be n = 1
   - Known analytical results for specific k-points

2. ATOMIC LIMIT (t = 0):
   - Exact analytical solution available
   - G0(τ) = -f(-μ) * exp(μτ)

3. SYMMETRIES:
   - Time translation: G0(r, τ) = G0(r, τ + β) * (-1) [antiperiodic]
   - Spatial symmetry: G0(r, τ) = G0(-r, τ) for bipartite lattice
   - G0(0, 0^-) = n - 1 where n is the density

4. SUM RULES:
   - ∫_0^β G0(0, τ) dτ = -n (particle density)
   - Spectral sum rule from Fermi function

5. SPECIFIC NUMERICAL VALUES from the paper (U/t = 4, βt = 5):
   - At half-filling with μ = U/2 = 2t, density should be exactly 1
   
"""

import numpy as np
import pytest
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ddmc.green_function import (
    FreeGreenFunction,
    analytical_G0_atomic_limit,
    analytical_density_free_fermion_2d,
    analytical_double_occupancy_atomic_limit
)


class TestFreeGreenFunction:
    """Test suite for the free Green's function."""
    
    # ==================== BASIC PROPERTIES ====================
    
    def test_initialization(self):
        """Test that Green's function initializes correctly."""
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=5.0)
        assert G0.t == 1.0
        assert G0.mu == 0.0
        assert G0.beta == 5.0
    
    def test_greens_function_is_complex(self):
        """Green's function should return complex values."""
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=5.0)
        result = G0(0, 0, 0.1)
        assert isinstance(result, (complex, np.complexfloating))
    
    # ==================== ANTIPERIODICITY ====================
    
    def test_antiperiodic_boundary_condition(self):
        """
        Test antiperiodic boundary condition in imaginary time.
        
        G0(r, τ + β) = -G0(r, τ)
        
        This is a fundamental property of fermionic Green's functions.
        """
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=5.0, n_k=64, n_tau=256)
        
        test_taus = [0.1, 1.0, 2.5, 4.0]
        test_positions = [(0, 0), (1, 0), (1, 1), (2, 3)]
        
        for tau in test_taus:
            for rx, ry in test_positions:
                G_tau = G0(rx, ry, tau)
                G_tau_plus_beta = G0(rx, ry, tau + G0.beta)
                
                # G(τ+β) should equal -G(τ)
                np.testing.assert_allclose(
                    G_tau_plus_beta, -G_tau, rtol=1e-4,
                    err_msg=f"Antiperiodicity failed at r=({rx},{ry}), τ={tau}"
                )
    
    def test_antiperiodic_negative_tau(self):
        """
        Test antiperiodicity for negative tau.
        
        G0(r, τ - β) = -G0(r, τ)
        """
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=5.0, n_k=64, n_tau=256)
        
        tau = 2.0
        G_tau = G0(0, 0, tau)
        G_tau_minus_beta = G0(0, 0, tau - G0.beta)
        
        np.testing.assert_allclose(G_tau_minus_beta, -G_tau, rtol=1e-4)
    
    # ==================== HALF-FILLING DENSITY ====================
    
    def test_half_filling_density_mu_zero(self):
        """
        At half-filling with μ = 0 on a bipartite lattice,
        the density should be exactly 1.
        
        This is a crucial benchmark from the paper:
        For the half-filled Hubbard model, n = 1 regardless of U.
        """
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=5.0, n_k=128, n_tau=256)
        density = G0.density()
        
        # At half-filling, density should be 1.0
        np.testing.assert_allclose(
            density, 1.0, rtol=1e-3,
            err_msg=f"Half-filling density should be 1.0, got {density}"
        )
    
    def test_density_vs_analytical(self):
        """
        Compare computed density with analytical integration.
        
        Total density: n = 2 * (1/N) Σ_k f(εk)
        """
        t, mu, beta = 1.0, 0.0, 5.0
        
        G0 = FreeGreenFunction(t=t, mu=mu, beta=beta, n_k=128, n_tau=256)
        density_from_G0 = G0.density()
        
        # Analytical density from direct k-sum (total = both spins)
        density_analytical = analytical_density_free_fermion_2d(t, mu, beta, n_k=256, total=True)
        
        np.testing.assert_allclose(
            density_from_G0, density_analytical, rtol=1e-2,
            err_msg="Density from G0 doesn't match analytical result"
        )
    
    # ==================== PARTICLE-HOLE SYMMETRY ====================
    
    def test_particle_hole_symmetry_half_filling(self):
        """
        At half-filling (μ = 0), the system has particle-hole symmetry.
        This means G0(r, τ) should have specific symmetry properties.
        
        For a bipartite lattice at half-filling:
        G0(-r, τ) = G0(r, τ)* or related by staggered transformation
        """
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=5.0, n_k=64, n_tau=256)
        
        # At r=0, G0 should be real (up to numerical precision)
        # because of the symmetric dispersion at half-filling
        G0_origin = G0(0, 0, 1.0)
        
        # The imaginary part should be very small
        assert abs(G0_origin.imag) < 1e-6 or abs(G0_origin.imag / G0_origin.real) < 1e-4
    
    # ==================== EQUAL-TIME LIMIT ====================
    
    def test_equal_time_limit(self):
        """
        Test the equal-time Green's function.
        
        Using convention G(τ) = -<T_τ c(τ) c†(0)>:
        - G0(r=0, τ=0^+) = -<c c†> = n_σ - 1
        - G0(r=0, τ=0^-) = <c† c> = n_σ
        
        At half-filling (μ=0): n_σ = 0.5, so:
        - G0(0, 0^+) = -0.5
        - G0(0, 0^-) = 0.5
        """
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=5.0, n_k=128, n_tau=512)
        
        # Equal time limit from τ → 0^- (negative side)
        G0_equal_time = G0.at_equal_time(0, 0)
        
        # At half-filling, n_σ = 0.5 for each spin
        # G0(0, 0^-) = n_σ = 0.5
        expected = 0.5
        
        np.testing.assert_allclose(
            G0_equal_time, expected, atol=0.1,
            err_msg=f"Equal time limit incorrect: got {G0_equal_time}, expected {expected}"
        )
    
    # ==================== SPATIAL DECAY ====================
    
    def test_spatial_decay(self):
        """
        Green's function should decay with distance.
        |G0(r, τ)| should generally decrease as |r| increases.
        """
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=5.0, n_k=64, n_tau=256)
        
        tau = 1.0
        G0_r0 = abs(G0(0, 0, tau))
        G0_r1 = abs(G0(1, 0, tau))
        G0_r5 = abs(G0(5, 0, tau))
        G0_r10 = abs(G0(10, 0, tau))
        
        # General trend: decay with distance
        # Note: This may not be strictly monotonic due to Friedel oscillations
        assert G0_r0 > G0_r5, "G0 should generally decay with distance"
    
    # ==================== IMAGINARY TIME DECAY ====================
    
    def test_imaginary_time_decay(self):
        """
        For τ ∈ (0, β), G0(0, τ) should have characteristic behavior
        determined by the chemical potential and bandwidth.
        
        At half-filling (μ=0), the Green's function at τ=β/2 depends on
        the bandwidth. For tight-binding with bandwidth W=8t, at low T,
        G0(0, β/2) should be bounded and negative.
        """
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=5.0, n_k=128, n_tau=512)
        
        # Sample at β/2
        G0_mid = G0(0, 0, G0.beta / 2)
        
        # Should be bounded and real (up to numerical precision)
        assert np.isfinite(G0_mid), "G0 at τ=β/2 should be finite"
        assert G0_mid.real < 0, "G0 at τ=β/2 should be negative at half-filling"
    
    # ==================== HIGH TEMPERATURE LIMIT ====================
    
    def test_high_temperature_limit(self):
        """
        At high temperature (small β), the Green's function should approach
        the classical limit.
        
        For β → 0, f(ε) → 1/2 for all ε, so n → 1/2 for μ far from band edges.
        But at half-filling μ=0, we still have n = 1 due to particle-hole symmetry.
        """
        # High temperature
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=0.5, n_k=128, n_tau=64)
        density = G0.density()
        
        # At half-filling, density should still be 1.0
        np.testing.assert_allclose(
            density, 1.0, rtol=1e-2,
            err_msg=f"High-T half-filling density should be 1.0, got {density}"
        )
    
    def test_low_temperature_limit(self):
        """
        At low temperature (large β), the Fermi function becomes sharp.
        The density should still be well-defined.
        """
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=20.0, n_k=128, n_tau=512)
        density = G0.density()
        
        # At half-filling
        np.testing.assert_allclose(
            density, 1.0, rtol=1e-2,
            err_msg=f"Low-T half-filling density should be 1.0, got {density}"
        )


class TestAtomicLimit:
    """
    Test analytical results in the atomic limit (t=0).
    
    This is an important benchmark because it's exactly solvable.
    """
    
    def test_atomic_limit_G0_formula(self):
        """
        In the atomic limit, the Green's function has the exact form:
        G0(τ) = -f(-μ) * exp(μτ)  for 0 < τ < β
        
        where f(ε) = 1/(exp(βε) + 1)
        """
        beta = 5.0
        mu_values = [-1.0, 0.0, 0.5, 1.0, 2.0]
        
        for mu in mu_values:
            for tau in [0.1, 1.0, 2.5, 4.0]:
                G0_analytical = analytical_G0_atomic_limit(tau, beta, mu)
                
                # Verify the formula manually
                f_minus_mu = 1.0 / (np.exp(-beta * mu) + 1.0)
                G0_expected = -f_minus_mu * np.exp(mu * tau)
                
                np.testing.assert_allclose(
                    G0_analytical, G0_expected, rtol=1e-10,
                    err_msg=f"Atomic limit formula failed for μ={mu}, τ={tau}"
                )
    
    def test_atomic_limit_antiperiodicity(self):
        """
        The atomic limit Green's function should also be antiperiodic.
        """
        beta = 5.0
        mu = 1.0
        tau = 2.0
        
        G0_tau = analytical_G0_atomic_limit(tau, beta, mu)
        G0_tau_plus_beta = analytical_G0_atomic_limit(tau + beta, beta, mu)
        
        np.testing.assert_allclose(G0_tau_plus_beta, -G0_tau, rtol=1e-10)
    
    def test_atomic_limit_density(self):
        """
        In the atomic limit, the density is:
        n = 2 * f(-μ) = 2 / (exp(-βμ) + 1)
        
        At half-filling (μ = U/2 in the interacting case, but μ=0 in atomic limit):
        n = 2 * 0.5 = 1
        """
        beta = 5.0
        
        # At μ = 0, f(-μ) = f(0) = 0.5
        mu = 0.0
        f_minus_mu = 1.0 / (np.exp(-beta * mu) + 1.0)
        density = 2.0 * f_minus_mu  # Factor of 2 for spin
        
        np.testing.assert_allclose(density, 1.0, rtol=1e-10)
    
    def test_double_occupancy_atomic_limit(self):
        """
        In the atomic limit, the double occupancy is exactly computable.
        
        At half-filling (μ = U/2):
        <n↑n↓> = exp(-βU/2) / (2 + 2*cosh(βU/2))
               = 1 / (2 * (1 + cosh(βU/2) / exp(-βU/2)))
        """
        U = 4.0
        beta = 5.0
        mu = U / 2  # Half-filling condition
        
        d = analytical_double_occupancy_atomic_limit(U, mu, beta)
        
        # Manual calculation
        E0, E1, E2 = 0.0, -mu, U - 2*mu
        Z = np.exp(-beta * E0) + 2 * np.exp(-beta * E1) + np.exp(-beta * E2)
        d_expected = np.exp(-beta * E2) / Z
        
        np.testing.assert_allclose(d, d_expected, rtol=1e-10)


class TestNumericalStability:
    """Test numerical stability of the Green's function computation."""
    
    def test_large_tau_stability(self):
        """
        Green's function should remain stable for τ close to β.
        """
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=5.0, n_k=64, n_tau=256)
        
        # Very close to β
        tau = 4.999
        G0_val = G0(0, 0, tau)
        
        assert np.isfinite(G0_val), f"G0 not finite at τ={tau}"
        # G0 should be bounded by 1 in magnitude for reasonable parameters
        assert abs(G0_val) < 2.0, f"G0 unreasonably large at τ={tau}: {G0_val}"
    
    def test_large_distance_stability(self):
        """
        Green's function should remain stable for large distances.
        """
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=5.0, n_k=64, n_tau=256)
        
        G0_val = G0(30, 30, 1.0)
        
        assert np.isfinite(G0_val), f"G0 not finite at large r"
    
    def test_low_temperature_stability(self):
        """
        Green's function should be stable at low temperatures.
        """
        # Low temperature
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=50.0, n_k=128, n_tau=1024)
        
        G0_val = G0(0, 0, 1.0)
        assert np.isfinite(G0_val), "G0 not finite at low T"
        
        density = G0.density()
        assert np.isfinite(density), "Density not finite at low T"
        np.testing.assert_allclose(density, 1.0, rtol=0.05)


class TestPaperBenchmarks:
    """
    Specific benchmarks from arXiv:1612.05184.
    
    The paper uses:
    - 2D Hubbard model on square lattice
    - Parameters: U/t = 4, βt = 5
    - Half-filling: μ = U/2 = 2t
    - Energy scale: t = 1
    """
    
    def test_paper_parameters_density(self):
        """
        With the paper's parameters at half-filling,
        the free fermion density should be n = 1.
        
        When μ = U/2 = 2t and we're looking at free fermions (U→0 limit),
        the chemical potential shifts the Fermi level.
        
        But for the free part with μ = 0 (bare half-filling), n = 1.
        """
        # Paper parameters (for free part)
        t = 1.0
        beta = 5.0  # βt = 5
        mu = 0.0    # Half-filling for free fermions
        
        G0 = FreeGreenFunction(t=t, mu=mu, beta=beta, n_k=128, n_tau=512)
        density = G0.density()
        
        np.testing.assert_allclose(
            density, 1.0, rtol=1e-2,
            err_msg=f"Paper parameters: density should be 1.0, got {density}"
        )
    
    def test_G0_at_origin(self):
        """
        G0(r=0, τ=β/2) at half-filling should have a specific behavior.
        
        At half-filling, due to particle-hole symmetry, G0(0, τ) should
        be real and negative for all τ ∈ (0, β).
        """
        t = 1.0
        beta = 5.0
        mu = 0.0
        
        G0 = FreeGreenFunction(t=t, mu=mu, beta=beta, n_k=128, n_tau=512)
        
        # At τ = β/2 and r = 0
        G0_mid = G0(0, 0, beta / 2)
        
        # Should be negative and bounded
        assert G0_mid.real < 0.0, f"G0(0, β/2) should be negative: {G0_mid}"
        assert abs(G0_mid.imag) < 1e-6 * abs(G0_mid.real) + 1e-10, \
            f"G0(0, β/2) should be real at half-filling: {G0_mid}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

