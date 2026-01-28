"""
Unit Tests for Determinant Calculations

Based on arXiv:1612.05184 - Determinant Diagrammatic Monte Carlo

Key Verifiable Results:
=======================

1. FIRST ORDER PERTURBATION (n=1):
   The first-order contribution is simply G0(0, 0^+).
   det(A) where A = [G0(0,0)] for a single vertex.

2. SECOND ORDER (n=2):
   For two vertices at (r₁, τ₁) and (r₂, τ₂):
   det(A) = G0(0,0) * G0(0,0) - G0(r₁-r₂, τ₁-τ₂) * G0(r₂-r₁, τ₂-τ₁)
   
   This represents the sum of connected diagrams.

3. LIMITING CASES:
   - Zero interaction (U→0): All contributions should vanish except zeroth order
   - Symmetric configurations: Determinant should have specific symmetries

4. SHERMAN-MORRISON IDENTITY:
   det(A + uv^T) = det(A) * (1 + v^T A^{-1} u)

5. NUMERICAL CONSISTENCY:
   - Determinant should be invariant under row/column permutations (up to sign)
   - Adding and then removing a vertex should return to original state

"""

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ddmc.green_function import FreeGreenFunction
from ddmc.determinant import (
    Vertex,
    construct_A_matrix,
    compute_determinant,
    compute_log_determinant,
    sherman_morrison_update,
    determinant_ratio_add_vertex,
    determinant_ratio_remove_vertex,
    DeterminantCalculator
)


class TestAMatrixConstruction:
    """Test the A matrix construction from vertices."""
    
    def test_single_vertex(self):
        """
        For a single vertex, A = [G0(0, 0, 0)].
        """
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=5.0, n_k=64, n_tau=256)
        
        v = Vertex(rx=0, ry=0, tau=1.0)
        A = construct_A_matrix([v], G0)
        
        assert A.shape == (1, 1)
        expected = G0(0, 0, 0.0)  # G0(r_i - r_i, τ_i - τ_i) = G0(0, 0)
        np.testing.assert_allclose(A[0, 0], expected, rtol=1e-10)
    
    def test_two_vertices_same_position(self):
        """
        Two vertices at the same spatial position, different times.
        """
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=5.0, n_k=64, n_tau=256)
        
        v1 = Vertex(rx=0, ry=0, tau=1.0)
        v2 = Vertex(rx=0, ry=0, tau=2.0)
        
        A = construct_A_matrix([v1, v2], G0)
        
        assert A.shape == (2, 2)
        
        # Diagonal elements
        np.testing.assert_allclose(A[0, 0], G0(0, 0, 0.0), rtol=1e-10)
        np.testing.assert_allclose(A[1, 1], G0(0, 0, 0.0), rtol=1e-10)
        
        # Off-diagonal elements
        np.testing.assert_allclose(A[0, 1], G0(0, 0, 1.0 - 2.0), rtol=1e-10)
        np.testing.assert_allclose(A[1, 0], G0(0, 0, 2.0 - 1.0), rtol=1e-10)
    
    def test_two_vertices_different_positions(self):
        """
        Two vertices at different positions.
        """
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=5.0, n_k=64, n_tau=256)
        
        v1 = Vertex(rx=0, ry=0, tau=1.0)
        v2 = Vertex(rx=1, ry=1, tau=2.0)
        
        A = construct_A_matrix([v1, v2], G0)
        
        # Check off-diagonal elements correctly use position difference
        np.testing.assert_allclose(
            A[0, 1], 
            G0(0 - 1, 0 - 1, 1.0 - 2.0),  # G0(-1, -1, -1.0)
            rtol=1e-10
        )
        np.testing.assert_allclose(
            A[1, 0],
            G0(1 - 0, 1 - 0, 2.0 - 1.0),  # G0(1, 1, 1.0)
            rtol=1e-10
        )
    
    def test_matrix_symmetry_for_symmetric_config(self):
        """
        For a symmetric vertex configuration, test expected matrix properties.
        """
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=5.0, n_k=64, n_tau=256)
        
        # Two vertices symmetric in time around β/2
        tau_mid = 2.5
        delta_tau = 1.0
        
        v1 = Vertex(rx=0, ry=0, tau=tau_mid - delta_tau)
        v2 = Vertex(rx=0, ry=0, tau=tau_mid + delta_tau)
        
        A = construct_A_matrix([v1, v2], G0)
        
        # Diagonal elements should be equal
        np.testing.assert_allclose(A[0, 0], A[1, 1], rtol=1e-10)


class TestDeterminantComputation:
    """Test determinant computation."""
    
    def test_determinant_1x1(self):
        """
        det([a]) = a
        """
        A = np.array([[3.0 + 1.0j]])
        det = compute_determinant(A)
        np.testing.assert_allclose(det, 3.0 + 1.0j, rtol=1e-10)
    
    def test_determinant_2x2(self):
        """
        det([[a, b], [c, d]]) = ad - bc
        """
        A = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex)
        det = compute_determinant(A)
        expected = 1.0 * 4.0 - 2.0 * 3.0  # -2
        np.testing.assert_allclose(det, expected, rtol=1e-10)
    
    def test_determinant_identity(self):
        """
        det(I) = 1
        """
        for n in [1, 2, 3, 5, 10]:
            A = np.eye(n, dtype=complex)
            det = compute_determinant(A)
            np.testing.assert_allclose(det, 1.0, rtol=1e-10)
    
    def test_log_determinant(self):
        """
        Test log-determinant for numerical stability.
        """
        A = np.array([[2.0, 1.0], [1.0, 3.0]], dtype=complex)
        det = compute_determinant(A)
        
        logdet, sign = compute_log_determinant(A)
        
        # Check consistency
        det_from_log = sign * np.exp(logdet)
        np.testing.assert_allclose(det_from_log, det, rtol=1e-10)
    
    def test_determinant_permutation(self):
        """
        Swapping two rows/columns changes sign of determinant.
        """
        A = np.array([[1.0, 2.0, 3.0],
                      [4.0, 5.0, 6.0],
                      [7.0, 8.0, 10.0]], dtype=complex)
        
        det_original = compute_determinant(A)
        
        # Swap rows 0 and 1
        A_swapped = A[[1, 0, 2], :]
        det_swapped = compute_determinant(A_swapped)
        
        np.testing.assert_allclose(det_swapped, -det_original, rtol=1e-10)


class TestShermanMorrison:
    """Test Sherman-Morrison update formula."""
    
    def test_rank1_update(self):
        """
        Test (A + uv^T)^{-1} computation via Sherman-Morrison.
        """
        n = 4
        A = np.random.rand(n, n) + np.eye(n) * 2  # Make it well-conditioned
        A = A.astype(complex)
        A_inv = np.linalg.inv(A)
        
        u = np.random.rand(n)
        v = np.random.rand(n)
        
        # Direct update
        A_new = A + np.outer(u, v)
        A_new_inv_direct = np.linalg.inv(A_new)
        
        # Sherman-Morrison update
        A_new_inv_sm = sherman_morrison_update(A_inv, u, v)
        
        np.testing.assert_allclose(A_new_inv_sm, A_new_inv_direct, rtol=1e-10)
    
    def test_determinant_ratio_formula(self):
        """
        det(A + uv^T) / det(A) = 1 + v^T A^{-1} u
        """
        n = 4
        A = np.random.rand(n, n) + np.eye(n) * 2
        A = A.astype(complex)
        A_inv = np.linalg.inv(A)
        
        u = np.random.rand(n)
        v = np.random.rand(n)
        
        A_new = A + np.outer(u, v)
        
        det_A = compute_determinant(A)
        det_A_new = compute_determinant(A_new)
        
        ratio_direct = det_A_new / det_A
        ratio_formula = 1.0 + v @ A_inv @ u
        
        np.testing.assert_allclose(ratio_formula, ratio_direct, rtol=1e-10)


class TestDeterminantRatios:
    """Test efficient determinant ratio computations for MC updates."""
    
    def test_add_vertex_ratio(self):
        """
        Test determinant ratio when adding a vertex.
        
        Uses Schur complement: det(A') / det(A) = D - C A^{-1} B
        where A' = [[A, B], [C, D]]
        """
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=5.0, n_k=64, n_tau=256)
        
        # Start with one vertex
        v1 = Vertex(rx=0, ry=0, tau=1.0)
        A1 = construct_A_matrix([v1], G0)
        det1 = compute_determinant(A1)
        A1_inv = np.linalg.inv(A1)
        
        # Add second vertex
        v2 = Vertex(rx=1, ry=0, tau=2.0)
        
        # Compute the new row and column
        new_row = np.array([G0(v2.rx - v1.rx, v2.ry - v1.ry, v2.tau - v1.tau)])
        new_col = np.array([G0(v1.rx - v2.rx, v1.ry - v2.ry, v1.tau - v2.tau)])
        diag = G0(0, 0, 0.0)
        
        # Ratio from Schur complement
        ratio_schur = determinant_ratio_add_vertex(A1_inv, new_row, new_col, diag)
        
        # Direct computation
        A2 = construct_A_matrix([v1, v2], G0)
        det2 = compute_determinant(A2)
        ratio_direct = det2 / det1
        
        np.testing.assert_allclose(ratio_schur, ratio_direct, rtol=1e-8)
    
    def test_remove_vertex_ratio(self):
        """
        Test determinant ratio when removing a vertex.
        
        The ratio is 1 / A^{-1}[idx, idx] for removing vertex at idx.
        """
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=5.0, n_k=64, n_tau=256)
        
        # Start with two vertices
        v1 = Vertex(rx=0, ry=0, tau=1.0)
        v2 = Vertex(rx=1, ry=0, tau=2.0)
        
        A2 = construct_A_matrix([v1, v2], G0)
        det2 = compute_determinant(A2)
        A2_inv = np.linalg.inv(A2)
        
        # Remove vertex 1 (index 1)
        idx = 1
        ratio_formula = determinant_ratio_remove_vertex(A2_inv, idx)
        
        # Direct computation
        A1 = construct_A_matrix([v1], G0)  # After removing v2
        det1 = compute_determinant(A1)
        ratio_direct = det1 / det2
        
        np.testing.assert_allclose(ratio_formula, ratio_direct, rtol=1e-8)


class TestDeterminantCalculator:
    """Test the DeterminantCalculator class."""
    
    def test_empty_state(self):
        """
        Empty state (no vertices) should have determinant 1.
        """
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=5.0, n_k=64, n_tau=256)
        calc = DeterminantCalculator(G0)
        
        assert calc.order == 0
        assert calc.determinant == 1.0
    
    def test_add_single_vertex(self):
        """
        Adding a single vertex should give correct determinant.
        """
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=5.0, n_k=64, n_tau=256)
        calc = DeterminantCalculator(G0)
        
        v = Vertex(rx=0, ry=0, tau=1.0)
        calc.add_vertex(v)
        
        assert calc.order == 1
        
        # Direct computation
        A = construct_A_matrix([v], G0)
        expected_det = compute_determinant(A)
        
        np.testing.assert_allclose(calc.determinant, expected_det, rtol=1e-10)
    
    def test_add_multiple_vertices(self):
        """
        Adding multiple vertices incrementally.
        """
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=5.0, n_k=64, n_tau=256)
        calc = DeterminantCalculator(G0)
        
        vertices = [
            Vertex(rx=0, ry=0, tau=1.0),
            Vertex(rx=1, ry=0, tau=2.0),
            Vertex(rx=0, ry=1, tau=3.0),
        ]
        
        for v in vertices:
            calc.add_vertex(v)
        
        assert calc.order == 3
        
        # Direct computation
        A = construct_A_matrix(vertices, G0)
        expected_det = compute_determinant(A)
        
        np.testing.assert_allclose(calc.determinant, expected_det, rtol=1e-6)
    
    def test_add_then_remove(self):
        """
        Adding and then removing a vertex should restore original determinant.
        """
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=5.0, n_k=64, n_tau=256)
        calc = DeterminantCalculator(G0)
        
        v1 = Vertex(rx=0, ry=0, tau=1.0)
        calc.add_vertex(v1)
        det_after_v1 = calc.determinant
        
        v2 = Vertex(rx=1, ry=0, tau=2.0)
        calc.add_vertex(v2)
        
        # Remove v2
        calc.remove_vertex(1)
        
        assert calc.order == 1
        np.testing.assert_allclose(calc.determinant, det_after_v1, rtol=1e-6)
    
    def test_connected_contribution_sign(self):
        """
        Test the sign factor (-1)^n in the connected contribution.
        """
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=5.0, n_k=64, n_tau=256)
        calc = DeterminantCalculator(G0)
        
        # Order 0: (-1)^0 * det = 1
        contrib_0 = calc.get_connected_contribution()
        assert contrib_0 == 1.0
        
        # Order 1: (-1)^1 * det
        v1 = Vertex(rx=0, ry=0, tau=1.0)
        calc.add_vertex(v1)
        contrib_1 = calc.get_connected_contribution()
        expected_1 = -1 * calc.determinant
        np.testing.assert_allclose(contrib_1, expected_1, rtol=1e-10)
        
        # Order 2: (-1)^2 * det
        v2 = Vertex(rx=1, ry=0, tau=2.0)
        calc.add_vertex(v2)
        contrib_2 = calc.get_connected_contribution()
        expected_2 = 1 * calc.determinant
        np.testing.assert_allclose(contrib_2, expected_2, rtol=1e-10)


class TestPerturbationTheory:
    """
    Test that the determinant approach reproduces perturbation theory.
    
    The key result from the paper is that:
    Σ_{connected diagrams at order n} = (-1)^n det(A)
    
    where A_ij = G0(r_i - r_j, τ_i - τ_j)
    """
    
    def test_first_order_contribution(self):
        """
        First order contribution: a single vertex.
        
        In standard perturbation theory, this gives -U * G0(0, 0^+)
        But here we're just testing the determinant structure.
        
        For n=1: det([G0(0,0)]) = G0(0, 0, 0)
        Connected contribution: (-1)^1 * G0(0,0,0) = -G0(0,0,0)
        """
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=5.0, n_k=64, n_tau=256)
        
        v = Vertex(rx=0, ry=0, tau=1.0)  # Position doesn't matter for n=1
        A = construct_A_matrix([v], G0)
        
        det_A = compute_determinant(A)
        G0_00 = G0(0, 0, 0.0)
        
        np.testing.assert_allclose(det_A, G0_00, rtol=1e-10)
        
        # Connected contribution with sign
        connected = (-1)**1 * det_A
        np.testing.assert_allclose(connected, -G0_00, rtol=1e-10)
    
    def test_second_order_structure(self):
        """
        Second order: two vertices.
        
        det([[G0(0,0), G0(r₁-r₂,τ₁-τ₂)],
             [G0(r₂-r₁,τ₂-τ₁), G0(0,0)]])
        
        = G0(0,0)² - G0(r₁-r₂,τ₁-τ₂) * G0(r₂-r₁,τ₂-τ₁)
        
        This represents the connected diagram cancellation.
        """
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=5.0, n_k=64, n_tau=256)
        
        v1 = Vertex(rx=0, ry=0, tau=1.0)
        v2 = Vertex(rx=2, ry=1, tau=3.0)
        
        A = construct_A_matrix([v1, v2], G0)
        det_A = compute_determinant(A)
        
        # Manual calculation
        G00 = G0(0, 0, 0.0)
        G12 = G0(v1.rx - v2.rx, v1.ry - v2.ry, v1.tau - v2.tau)
        G21 = G0(v2.rx - v1.rx, v2.ry - v1.ry, v2.tau - v1.tau)
        
        expected = G00 * G00 - G12 * G21
        
        np.testing.assert_allclose(det_A, expected, rtol=1e-8)
    
    def test_same_position_vertices(self):
        """
        When all vertices are at the same spatial position,
        the matrix structure simplifies.
        """
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=5.0, n_k=64, n_tau=256)
        
        # All at origin, different times
        vertices = [
            Vertex(rx=0, ry=0, tau=1.0),
            Vertex(rx=0, ry=0, tau=2.0),
            Vertex(rx=0, ry=0, tau=3.0),
        ]
        
        A = construct_A_matrix(vertices, G0)
        
        # All diagonal elements should be equal
        for i in range(3):
            np.testing.assert_allclose(A[i, i], G0(0, 0, 0.0), rtol=1e-10)
        
        # Off-diagonal elements depend only on time difference
        np.testing.assert_allclose(A[0, 1], G0(0, 0, 1.0 - 2.0), rtol=1e-10)
        np.testing.assert_allclose(A[1, 2], G0(0, 0, 2.0 - 3.0), rtol=1e-10)


class TestNumericalStability:
    """Test numerical stability of determinant calculations."""
    
    def test_near_singular_matrix(self):
        """
        Test behavior with nearly singular matrices.
        """
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=5.0, n_k=64, n_tau=256)
        
        # Vertices very close together
        eps = 1e-6
        v1 = Vertex(rx=0, ry=0, tau=1.0)
        v2 = Vertex(rx=0, ry=0, tau=1.0 + eps)
        
        A = construct_A_matrix([v1, v2], G0)
        det_A = compute_determinant(A)
        
        # Should be small but finite
        assert np.isfinite(det_A)
    
    def test_large_order_stability(self):
        """
        Test determinant calculation at higher orders.
        """
        G0 = FreeGreenFunction(t=1.0, mu=0.0, beta=5.0, n_k=64, n_tau=256)
        
        # Generate well-separated vertices
        n_vertices = 6
        vertices = [
            Vertex(rx=i % 4, ry=i // 4, tau=i * 0.5 + 0.1)
            for i in range(n_vertices)
        ]
        
        A = construct_A_matrix(vertices, G0)
        det_A = compute_determinant(A)
        
        assert np.isfinite(det_A)
        
        # Also test log-determinant
        logdet, sign = compute_log_determinant(A)
        assert np.isfinite(logdet)
        assert abs(sign) == 1.0 or sign == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

