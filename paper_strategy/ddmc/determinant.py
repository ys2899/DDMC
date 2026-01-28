"""
Determinant Calculation Module

The key insight from arXiv:1612.05184 is that the sum over all connected
Feynman diagrams at a given order can be expressed as a determinant:

Σ_{connected G} value(G) = (-1)^n det(A)

where A_ij = G0(r_i - r_j, τ_i - τ_j)

This is the core computational trick that enables efficient DDMC.
"""

import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class Vertex:
    """
    Represents an interaction vertex in space-time.
    
    Attributes
    ----------
    rx, ry : int
        Spatial position (lattice coordinates)
    tau : float
        Imaginary time position
    """
    rx: int
    ry: int
    tau: float


def construct_A_matrix(vertices: List[Vertex], G0_func) -> np.ndarray:
    """
    Construct the A matrix from a configuration of vertices.
    
    A_ij = G0(r_i - r_j, τ_i - τ_j)
    
    Parameters
    ----------
    vertices : List[Vertex]
        List of interaction vertices
    G0_func : callable
        Green's function G0(rx, ry, tau)
    
    Returns
    -------
    np.ndarray
        The A matrix of shape (n, n)
    """
    n = len(vertices)
    if n == 0:
        return np.array([[1.0]])
    
    A = np.zeros((n, n), dtype=complex)
    
    for i in range(n):
        for j in range(n):
            dr_x = vertices[i].rx - vertices[j].rx
            dr_y = vertices[i].ry - vertices[j].ry
            dtau = vertices[i].tau - vertices[j].tau
            A[i, j] = G0_func(dr_x, dr_y, dtau)
    
    return A


def compute_determinant(A: np.ndarray) -> complex:
    """
    Compute the determinant of the A matrix.
    
    For numerical stability with large matrices, we could use
    LU decomposition, but for small matrices (order < 10),
    direct computation is fine.
    """
    return np.linalg.det(A)


def compute_log_determinant(A: np.ndarray) -> Tuple[float, complex]:
    """
    Compute log|det(A)| and sign(det(A)) for numerical stability.
    
    Returns
    -------
    log_abs_det : float
        log(|det(A)|)
    sign : complex
        sign of the determinant (det/|det|)
    """
    sign, logdet = np.linalg.slogdet(A)
    return logdet, sign


def sherman_morrison_update(A_inv: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    Update A^{-1} when A → A + u v^T using Sherman-Morrison formula:
    
    (A + uv^T)^{-1} = A^{-1} - (A^{-1} u v^T A^{-1}) / (1 + v^T A^{-1} u)
    
    This reduces update complexity from O(n³) to O(n²).
    
    Parameters
    ----------
    A_inv : np.ndarray
        Current inverse matrix
    u : np.ndarray
        Column vector of the rank-1 update
    v : np.ndarray
        Row vector of the rank-1 update
    
    Returns
    -------
    np.ndarray
        Updated inverse matrix
    """
    u = u.reshape(-1, 1)
    v = v.reshape(1, -1)
    
    Ainv_u = A_inv @ u
    vT_Ainv = v @ A_inv
    
    denominator = 1.0 + (v @ Ainv_u)[0, 0]
    
    if abs(denominator) < 1e-14:
        raise ValueError("Sherman-Morrison update singular")
    
    return A_inv - (Ainv_u @ vT_Ainv) / denominator


def determinant_ratio_add_vertex(A_inv: np.ndarray, G0_new_row: np.ndarray, 
                                  G0_new_col: np.ndarray, G0_diag: complex) -> complex:
    """
    Compute the ratio det(A')/det(A) when adding a new vertex.
    
    The new matrix A' has the structure:
    A' = | A        G0_new_col |
         | G0_new_row  G0_diag  |
    
    The ratio is:
    det(A')/det(A) = G0_diag - G0_new_row @ A^{-1} @ G0_new_col
    
    This is the Schur complement formula.
    """
    if A_inv.size == 0:
        return G0_diag
    
    return G0_diag - G0_new_row @ A_inv @ G0_new_col


def determinant_ratio_remove_vertex(A_inv: np.ndarray, idx: int) -> complex:
    """
    Compute the ratio det(A')/det(A) when removing vertex at index idx.
    
    Derivation:
    - The minor M_ii is the determinant of the submatrix with row i and col i removed
    - Cofactor: C_ii = (-1)^{2i} * M_ii = M_ii
    - Inverse relation: A^{-1}[i,i] = C_ii / det(A) = M_ii / det(A)
    - Therefore: M_ii = det(A) * A^{-1}[i,i]
    - And: det(A') / det(A) = M_ii / det(A) = A^{-1}[i,i]
    
    So the ratio is A^{-1}[idx, idx], NOT 1/A^{-1}[idx, idx].
    """
    return A_inv[idx, idx]


class DeterminantCalculator:
    """
    Efficient determinant calculator for DDMC.
    
    Maintains the inverse matrix and allows efficient updates
    when vertices are added, removed, or shifted.
    """
    
    def __init__(self, G0_func):
        """
        Parameters
        ----------
        G0_func : callable
            Free Green's function G0(rx, ry, tau)
        """
        self.G0 = G0_func
        self.vertices: List[Vertex] = []
        self.A: Optional[np.ndarray] = None
        self.A_inv: Optional[np.ndarray] = None
        self._det: Optional[complex] = None
    
    def reset(self):
        """Clear all vertices and reset matrices."""
        self.vertices = []
        self.A = None
        self.A_inv = None
        self._det = None
    
    @property
    def order(self) -> int:
        """Return the current perturbation order."""
        return len(self.vertices)
    
    @property
    def determinant(self) -> complex:
        """Return the current determinant value."""
        if self._det is None:
            self._recompute()
        return self._det
    
    def _recompute(self):
        """Recompute A, A^{-1}, and det(A) from scratch."""
        if len(self.vertices) == 0:
            self.A = np.array([[1.0]], dtype=complex)
            self.A_inv = np.array([[1.0]], dtype=complex)
            self._det = complex(1.0)
            return
        
        self.A = construct_A_matrix(self.vertices, self.G0)
        self._det = compute_determinant(self.A)
        
        if abs(self._det) > 1e-14:
            self.A_inv = np.linalg.inv(self.A)
        else:
            self.A_inv = None
    
    def add_vertex(self, v: Vertex) -> complex:
        """
        Add a vertex and return the determinant ratio.
        
        Returns det(A_new) / det(A_old)
        """
        if len(self.vertices) == 0:
            self.vertices.append(v)
            self._recompute()
            return self._det
        
        # Compute the new row and column
        n = len(self.vertices)
        new_row = np.array([self.G0(v.rx - vi.rx, v.ry - vi.ry, v.tau - vi.tau) 
                           for vi in self.vertices])
        new_col = np.array([self.G0(vi.rx - v.rx, vi.ry - v.ry, vi.tau - v.tau) 
                           for vi in self.vertices])
        diag = self.G0(0, 0, 0.0)
        
        # Compute ratio using Schur complement
        if self.A_inv is not None:
            ratio = determinant_ratio_add_vertex(self.A_inv, new_row, new_col, diag)
        else:
            # Fall back to full recomputation
            self.vertices.append(v)
            old_det = self._det
            self._recompute()
            return self._det / old_det if abs(old_det) > 1e-14 else self._det
        
        self.vertices.append(v)
        self._det *= ratio
        
        # Update inverse using block matrix formula
        # This is more involved, so for simplicity we recompute
        self._recompute()
        
        return ratio
    
    def remove_vertex(self, idx: int) -> complex:
        """
        Remove a vertex at index idx and return the determinant ratio.
        
        Returns det(A_new) / det(A_old)
        """
        if len(self.vertices) <= 1:
            self.vertices.pop(idx)
            old_det = self._det
            self._recompute()
            return complex(1.0) / old_det if old_det is not None and abs(old_det) > 1e-14 else complex(1.0)
        
        if self.A_inv is not None:
            ratio = determinant_ratio_remove_vertex(self.A_inv, idx)
        else:
            ratio = None
        
        self.vertices.pop(idx)
        
        if ratio is not None:
            self._det *= ratio
        
        self._recompute()
        
        return ratio if ratio is not None else (self._det / complex(1.0))
    
    def get_connected_contribution(self) -> complex:
        """
        Return the connected diagram contribution: (-1)^n * det(A)
        
        This is the key formula from the paper.
        """
        n = len(self.vertices)
        return ((-1)**n) * self.determinant

