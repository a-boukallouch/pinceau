"""
ÉTAPE C2 — Résoudre un système tridiagonal (algorithme de Thomas).

Une matrice tridiagonale n'a que 3 diagonales non nulles. Faire l'élimination de Gauss
(ton LU du Lab 2.3, sans pivot) dessus est très simple : à chaque ligne, on n'élimine
qu'UN seul coefficient. Coût : O(n) au lieu de O(n³).

    sub[i] x_{i-1} + diag[i] x_i + sup[i] x_{i+1} = rhs[i]
"""
import numpy as np


def solve_tridiagonal(sub, diag, sup, rhs) -> np.ndarray:
    sub, diag, sup, rhs = (np.asarray(a, dtype=float) for a in (sub, diag, sup, rhs))
    n = diag.size
    x = np.zeros(n)
    if n == 0:
        return x
    c = np.zeros(n)   # nouveaux coefficients au-dessus de la diagonale
    d = np.zeros(n)   # nouveau second membre
    # descente : on élimine sub[i] avec la ligne précédente
    c[0] = sup[0] / diag[0] if n > 1 else 0.0
    d[0] = rhs[0] / diag[0]
    for i in range(1, n):
        denom = diag[i] - sub[i] * c[i - 1]
        c[i] = sup[i] / denom if i < n - 1 else 0.0
        d[i] = (rhs[i] - sub[i] * d[i - 1]) / denom
    # remontée : comme la remontée de LU
    x[-1] = d[-1]
    for i in range(n - 2, -1, -1):
        x[i] = d[i] - c[i] * x[i + 1]
    return x
