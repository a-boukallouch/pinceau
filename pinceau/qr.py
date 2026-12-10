"""
Moindres carrés avec la factorisation QR mince (Lab 2.4) — version NumPy de thinQR.py.

    A c ≈ b   ->   A = Q R   ->   R c = Qᵀ b   (remontée)
"""
import numpy as np


def thin_qr(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gram-Schmidt modifié. A : (m, n) avec m >= n. Renvoie Q (m, n) et R (n, n)."""
    V = np.array(A, dtype=float)
    m, n = V.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    for j in range(n):
        R[j, j] = np.linalg.norm(V[:, j])
        if R[j, j] > 1e-12:                           # colonne non dépendante des précédentes
            Q[:, j] = V[:, j] / R[j, j]
        R[j, j + 1:] = Q[:, j] @ V[:, j + 1:]         # projections sur q_j, toutes d'un coup
        V[:, j + 1:] -= np.outer(Q[:, j], R[j, j + 1:])
    return Q, R


def back_substitution(R: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Résout R x = c (R triangulaire supérieure). c peut avoir plusieurs colonnes."""
    c = np.asarray(c, dtype=float)
    x = np.zeros_like(c)
    n = R.shape[0]
    for i in range(n - 1, -1, -1):
        s = c[i] - R[i, i + 1:] @ x[i + 1:]
        x[i] = s / R[i, i] if abs(R[i, i]) > 1e-12 else 0.0
    return x


def least_squares(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    Q, R = thin_qr(A)
    return back_substitution(R, Q.T @ b)


def monomial_exponents(d: int, max_i: int | None = None, max_j: int | None = None) -> np.ndarray:
    """Exposants (i, j) des monômes u^i v^j avec i + j <= d : 1, u, v, u², uv, v², ..."""
    max_i = d if max_i is None else max_i
    max_j = d if max_j is None else max_j
    exps = [(i, total - i) for total in range(d + 1) for i in range(total, -1, -1)
            if i <= max_i and total - i <= max_j]
    return np.array(exps, dtype=int).reshape(-1, 2)


def vandermonde_2d(u: np.ndarray, v: np.ndarray, exps: np.ndarray) -> np.ndarray:
    """A[k, p] = u_k^i · v_k^j avec (i, j) = exps[p]."""
    return u[:, None] ** exps[None, :, 0] * v[:, None] ** exps[None, :, 1]
