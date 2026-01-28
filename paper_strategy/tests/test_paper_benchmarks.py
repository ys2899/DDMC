"""
Tests for Paper Benchmark Values

Based on arXiv:1612.05184 - Figure 3

These tests verify the specific numerical values reported in the paper:

1. Double occupancy D ≈ 0.143 at U/t=4, βt=5, half-filling
2. Pressure P ≈ 1.7742 at the same parameters
3. Convergence behavior with truncation order

NOTE: Full verification requires implementing the complete DDMC algorithm.
These tests verify:
- The benchmark values are correctly recorded
- Limiting cases (atomic limit, free fermion) are correct
- The expected convergence behavior
"""

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ddmc.observables import (
    PAPER_PARAMS,
    DOUBLE_OCCUPANCY_VS_ORDER,
    DOUBLE_OCCUPANCY_DIAGMC,
    DOUBLE_OCCUPANCY_CONVERGED,
    DOUBLE_OCCUPANCY_ERROR,
    PRESSURE_VS_ORDER,
    PRESSURE_CONVERGED,
    PRESSURE_ERROR,
    double_occupancy_atomic_limit,
    density_atomic_limit,
    pressure_atomic_limit,
    pressure_free_fermion_2d,
    energy_free_fermion_2d,
    check_convergence,
)


class TestPaperBenchmarkValues:
    """
    Test that the benchmark values from the paper are correctly recorded
    and self-consistent.
    """
    
    def test_paper_parameters(self):
        """Verify paper parameters are correctly set."""
        assert PAPER_PARAMS['U_over_t'] == 4.0
        assert PAPER_PARAMS['beta_t'] == 5.0
        assert PAPER_PARAMS['U'] == 4.0
        assert PAPER_PARAMS['beta'] == 5.0
        assert PAPER_PARAMS['mu'] == 2.0  # Half-filling: μ = U/2
    
    def test_double_occupancy_benchmark_range(self):
        """
        Double occupancy from Figure 3 (left) should be in range [0.142, 0.147].
        """
        for order, value in DOUBLE_OCCUPANCY_VS_ORDER.items():
            assert 0.142 < value < 0.147, \
                f"D at order {order} = {value} out of expected range"
    
    def test_double_occupancy_convergence(self):
        """
        Double occupancy should converge as order increases.
        Values at high orders should be close to the converged value.
        """
        # Orders 6, 7, 8 should all be close to converged value
        for order in [6, 7, 8]:
            if order in DOUBLE_OCCUPANCY_VS_ORDER:
                diff = abs(DOUBLE_OCCUPANCY_VS_ORDER[order] - DOUBLE_OCCUPANCY_CONVERGED)
                assert diff < 0.001, \
                    f"D at order {order} not converged: diff = {diff}"
    
    def test_double_occupancy_matches_diagmc(self):
        """
        The converged DDMC value should agree with DiagMC extrapolation.
        """
        diff = abs(DOUBLE_OCCUPANCY_CONVERGED - DOUBLE_OCCUPANCY_DIAGMC)
        assert diff < 0.001, \
            f"DDMC ({DOUBLE_OCCUPANCY_CONVERGED}) ≠ DiagMC ({DOUBLE_OCCUPANCY_DIAGMC})"
    
    def test_pressure_benchmark_range(self):
        """
        Pressure from Figure 3 (right) should be around 1.7742.
        """
        for order, value in PRESSURE_VS_ORDER.items():
            assert 1.77419 < value < 1.77422, \
                f"P at order {order} = {value} out of expected range"
    
    def test_pressure_convergence(self):
        """
        Pressure should converge as order increases.
        """
        converged, order, value = check_convergence(PRESSURE_VS_ORDER, threshold=1e-5)
        # Should converge by order 9 or 10
        assert order >= 8, "Pressure converges too early"
        assert abs(value - PRESSURE_CONVERGED) < 1e-5


class TestAtomicLimitBenchmarks:
    """
    Test exact results in the atomic limit (t=0).
    
    These serve as important benchmarks because they are analytically solvable.
    """
    
    def test_double_occupancy_atomic_half_filling(self):
        """
        At half-filling (μ = U/2), double occupancy in atomic limit:
        
        States: |0⟩, |↑⟩, |↓⟩, |↑↓⟩ with energies 0, -μ, -μ, U-2μ
        At μ = U/2: E↑↓ = 0
        
        Z = 1 + 2e^{βμ} + 1 = 2 + 2e^{βU/2}
        D = e^{-β·0} / Z = 1 / (2 + 2e^{βU/2})
        
        For U=4, β=5: D = 1 / (2 + 2e^{10}) ≈ 2.27e-5
        """
        U, mu, beta = 4.0, 2.0, 5.0  # Paper parameters with t=0
        
        D = double_occupancy_atomic_limit(U, mu, beta)
        
        # Manual calculation at half-filling
        # Z = 2 + 2*exp(β*U/2)
        # D = 1 / Z
        D_expected = 1.0 / (2.0 + 2.0 * np.exp(beta * U / 2))
        
        np.testing.assert_allclose(D, D_expected, rtol=1e-10)
        
        # Should be very small due to large βU
        assert D < 1e-4, f"Atomic limit D = {D} should be very small"
    
    def test_density_atomic_half_filling(self):
        """
        At half-filling in atomic limit, density should be exactly 1.
        """
        U, mu, beta = 4.0, 2.0, 5.0
        
        n = density_atomic_limit(U, mu, beta)
        
        # At half-filling, density should be 1
        np.testing.assert_allclose(n, 1.0, rtol=1e-6)
    
    def test_pressure_atomic_limit(self):
        """
        Test pressure in atomic limit.
        """
        U, mu, beta = 4.0, 2.0, 5.0
        
        P = pressure_atomic_limit(U, mu, beta)
        
        # Manual calculation: P = (1/β) * ln(1 + 2e^{βμ} + e^{-β(U-2μ)})
        # At half-filling: P = (1/β) * ln(1 + 2e^{βU/2} + 1)
        #                    = (1/β) * ln(2 + 2e^{βU/2})
        Z = 2.0 + 2.0 * np.exp(beta * U / 2)
        P_expected = np.log(Z) / beta
        
        np.testing.assert_allclose(P, P_expected, rtol=1e-10)
    
    def test_atomic_limit_thermodynamic_relations(self):
        """
        Test thermodynamic consistency in atomic limit.
        
        At half-filling: dP/dμ = n = 1
        """
        U, beta = 4.0, 5.0
        mu = U / 2  # Half-filling
        
        # Numerical derivative of pressure
        dmu = 1e-6
        P_plus = pressure_atomic_limit(U, mu + dmu, beta)
        P_minus = pressure_atomic_limit(U, mu - dmu, beta)
        dP_dmu = (P_plus - P_minus) / (2 * dmu)
        
        # Should equal density
        n = density_atomic_limit(U, mu, beta)
        
        np.testing.assert_allclose(dP_dmu, n, rtol=1e-4)


class TestFreeFermionBenchmarks:
    """
    Test free fermion (U=0) results.
    
    These are exact and serve as benchmarks.
    """
    
    def test_pressure_free_fermion_half_filling(self):
        """
        Test pressure for free fermions at half-filling.
        """
        t, mu, beta = 1.0, 0.0, 5.0
        
        P = pressure_free_fermion_2d(t, mu, beta, n_k=256)
        
        # Should be positive and finite
        assert P > 0, f"Pressure should be positive, got {P}"
        assert np.isfinite(P), "Pressure should be finite"
        
        # At half-filling with μ=0, pressure has a specific value
        # This serves as a reference for the interacting case
        print(f"Free fermion pressure at half-filling: P = {P}")
    
    def test_energy_free_fermion_half_filling(self):
        """
        Test energy for free fermions at half-filling.
        
        At half-filling (μ=0), the energy should be negative due to
        the band structure.
        """
        t, mu, beta = 1.0, 0.0, 5.0
        
        E = energy_free_fermion_2d(t, mu, beta, n_k=256)
        
        # Energy should be negative (bound states)
        assert E < 0, f"Energy should be negative at half-filling, got {E}"
    
    def test_free_fermion_double_occupancy(self):
        """
        For free fermions (U=0), double occupancy is simply:
        D = <n↑><n↓> = n² / 4 (independent particles)
        
        At half-filling: D = 0.5 * 0.5 = 0.25
        """
        # For U=0, spins are independent
        n_sigma = 0.5  # Half-filling
        D_free = n_sigma * n_sigma
        
        assert D_free == 0.25, "Free fermion D should be 0.25 at half-filling"
        
        # Compare to interacting value: D ≈ 0.143 < 0.25
        # The interaction reduces double occupancy!
        assert DOUBLE_OCCUPANCY_CONVERGED < D_free, \
            "Interaction should reduce double occupancy"


class TestInteractionEffects:
    """
    Test that interaction effects are qualitatively correct.
    """
    
    def test_interaction_reduces_double_occupancy(self):
        """
        Repulsive interaction (U > 0) should reduce double occupancy
        compared to free fermions.
        
        Free fermions: D = 0.25
        Interacting (U/t=4): D ≈ 0.143
        """
        D_free = 0.25
        D_interacting = DOUBLE_OCCUPANCY_CONVERGED
        
        assert D_interacting < D_free, \
            f"U > 0 should reduce D: D_int={D_interacting} should be < D_free={D_free}"
        
        # Reduction should be significant
        reduction = (D_free - D_interacting) / D_free
        assert reduction > 0.4, \
            f"D reduction ({reduction*100:.1f}%) should be > 40% for U/t=4"
    
    def test_double_occupancy_bounds(self):
        """
        Double occupancy must satisfy: 0 ≤ D ≤ min(n↑, n↓) = 0.5
        
        At half-filling with repulsive U: D should be closer to 0.
        """
        D = DOUBLE_OCCUPANCY_CONVERGED
        
        assert 0 < D < 0.5, f"D = {D} out of physical bounds"
        
        # For strong coupling, D → 0
        # For U/t = 4, D ≈ 0.143 is intermediate
        assert 0.1 < D < 0.3, f"D = {D} unexpected for U/t=4"


class TestConvergenceProperties:
    """
    Test the convergence properties of the perturbation series.
    """
    
    def test_double_occupancy_oscillation_then_convergence(self):
        """
        From Figure 3, double occupancy shows oscillation at low orders
        then converges:
        - Order 2: 0.146 (high)
        - Order 3: 0.1425 (low)
        - Orders 4-8: converge to ~0.1434
        """
        D2 = DOUBLE_OCCUPANCY_VS_ORDER[2]
        D3 = DOUBLE_OCCUPANCY_VS_ORDER[3]
        D8 = DOUBLE_OCCUPANCY_VS_ORDER[8]
        
        # Order 2 is higher than converged
        assert D2 > D8, "Order 2 should overshoot"
        
        # Order 3 is lower than converged
        assert D3 < D8, "Order 3 should undershoot"
        
        # Oscillation amplitude decreases
        amp_23 = abs(D2 - D3)
        amp_78 = abs(DOUBLE_OCCUPANCY_VS_ORDER.get(7, D8) - D8)
        assert amp_78 < amp_23 / 10, "Oscillation should damp out"
    
    def test_pressure_convergence_at_higher_order(self):
        """
        Pressure converges at higher orders than double occupancy
        (starts from order 6 in the figure).
        """
        orders = sorted(PRESSURE_VS_ORDER.keys())
        min_order = min(orders)
        
        # Pressure convergence starts at order 6
        assert min_order >= 6, "Pressure series starts at higher order"


class TestPhysicalConsistency:
    """
    Test physical consistency of the benchmark values.
    """
    
    def test_half_filling_condition(self):
        """
        At half-filling, μ = U/2 should give n = 1.
        
        Verify this is consistent in the atomic limit.
        """
        U = PAPER_PARAMS['U']
        mu = PAPER_PARAMS['mu']
        beta = PAPER_PARAMS['beta']
        
        assert mu == U / 2, f"μ = {mu} should equal U/2 = {U/2}"
        
        # In atomic limit, this gives n = 1
        n_atomic = density_atomic_limit(U, mu, beta)
        np.testing.assert_allclose(n_atomic, 1.0, rtol=1e-6)
    
    def test_energy_scale(self):
        """
        All quantities should be in units of t.
        
        For βt = 5: moderately low temperature
        For U/t = 4: intermediate coupling
        """
        U_over_t = PAPER_PARAMS['U_over_t']
        beta_t = PAPER_PARAMS['beta_t']
        
        # Temperature: T/t = 1/(βt) = 0.2
        T_over_t = 1.0 / beta_t
        assert 0.1 < T_over_t < 0.5, "Should be low but not zero temperature"
        
        # Coupling: U/t = 4 is intermediate
        # Weak coupling: U/t << 1
        # Strong coupling: U/t >> 8t (bandwidth)
        assert 1 < U_over_t < 8, "Should be intermediate coupling"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

