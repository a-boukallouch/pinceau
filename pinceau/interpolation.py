"""
ÉTAPES C3 et D — Deux façons de faire passer une courbe par des points (x_k, y_k).

- CubicSpline          : un polynôme de degré 3 PAR MORCEAU, recollés proprement (Lab 3.4).
- LagrangeInterpolator : UN SEUL polynôme de degré n pour tous les points (Lab 3.2).

Les deux s'utilisent pareil (c'est tout l'intérêt de la classe de base) :
    f = CubicSpline(x, y)
    f(2.5)            -> une valeur
    f(np.linspace(...)) -> un tableau de valeurs
"""
from abc import ABC, abstractmethod

import numpy as np

from .tridiagonal import solve_tridiagonal


class Interpolator(ABC):
    """Classe de base : stocke les nœuds, vérifie les entrées, gère scalaire / tableau."""

    name = "interpolation"

    def __init__(self, x, y):
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        if self.x.ndim != 1 or self.x.shape != self.y.shape:
            raise ValueError("x et y doivent être deux tableaux 1D de même taille")
        if self.x.size < 1:
            raise ValueError("il faut au moins un nœud")
        if np.any(np.diff(self.x) <= 0):
            raise ValueError("les nœuds x doivent être strictement croissants")
        self._fit()

    @abstractmethod
    def _fit(self) -> None:
        """Calcule ce qu'il faut une fois pour toutes (coefficients...)."""

    @abstractmethod
    def _evaluate(self, z: np.ndarray) -> np.ndarray:
        """Évalue sur un tableau 1D de points."""

    def __call__(self, z):
        z_arr = np.asarray(z, dtype=float)
        values = self._evaluate(np.atleast_1d(z_arr).ravel()).reshape(z_arr.shape)
        return float(values) if values.ndim == 0 else values

    @property
    def n_nodes(self) -> int:
        return self.x.size

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.n_nodes} nœuds sur [{self.x[0]:g}, {self.x[-1]:g}])"


class LagrangeInterpolator(Interpolator):
    """
    p_n(z) = Σ_i y_i · ℓ_i(z),   ℓ_i(z) = Π_{j≠i} (z − x_j) / (x_i − x_j)

    Passe exactement par tous les nœuds, mais avec des nœuds équidistants et n grand,
    il oscille violemment près des bords (phénomène de Runge).
    """

    name = "Lagrange global"

    def _fit(self) -> None:
        pass   # rien à précalculer dans la forme de Lagrange

    @property
    def degree(self) -> int:
        return self.n_nodes - 1

    def basis(self, i: int, z: np.ndarray) -> np.ndarray:
        """ℓ_i(z) : vaut 1 au nœud i et 0 à tous les autres nœuds."""
        others = np.arange(self.n_nodes) != i
        xo = self.x[others]
        return np.prod((z[:, None] - xo[None, :]) / (self.x[i] - xo)[None, :], axis=1)

    def _evaluate(self, z: np.ndarray) -> np.ndarray:
        out = np.zeros_like(z)
        for i in range(self.n_nodes):
            out += self.y[i] * self.basis(i, z)
        return out


class CubicSpline(Interpolator):
    """
    Spline cubique NATURELLE. Sur [x_k, x_{k+1}], avec s = z − x_k :

        S_k(z) = a_k + b_k s + c_k s² + d_k s³

    Conditions : passe par les nœuds, S, S' et S'' continues, S'' = 0 aux deux bouts.
    Inconnues : M_k = S''(x_k). Pour k = 1..n−1 :

        h_{k−1} M_{k−1} + 2 (h_{k−1} + h_k) M_k + h_k M_{k+1}
            = 6 [ (y_{k+1} − y_k)/h_k − (y_k − y_{k−1})/h_{k−1} ]

    -> un système tridiagonal (voir tridiagonal.py).
    """

    name = "spline cubique naturelle"

    def _fit(self) -> None:
        x, y = self.x, self.y
        n = x.size - 1                          # nombre de morceaux
        if n == 0:                              # un seul point : constante
            self.a, self.b, self.c, self.d = y.copy(), np.zeros(1), np.zeros(1), np.zeros(1)
            return
        h = np.diff(x)
        slopes = np.diff(y) / h
        M = np.zeros(n + 1)                     # M_0 = M_n = 0 : spline naturelle
        if n >= 2:
            sub = h[:-1].copy()
            diag = 2 * (h[:-1] + h[1:])
            sup = h[1:].copy()
            rhs = 6 * (slopes[1:] - slopes[:-1])
            M[1:-1] = solve_tridiagonal(sub, diag, sup, rhs)
        self.a = y[:-1].copy()
        self.b = slopes - h * (2 * M[:-1] + M[1:]) / 6
        self.c = M[:-1] / 2
        self.d = (M[1:] - M[:-1]) / (6 * h)

    @property
    def n_pieces(self) -> int:
        return self.a.size

    def piece_index(self, z: np.ndarray) -> np.ndarray:
        """Numéro du morceau [x_k, x_{k+1}] qui contient chaque z (hors bornes : 1er ou dernier)."""
        return np.clip(np.searchsorted(self.x, z, side="right") - 1, 0, self.n_pieces - 1)

    def _evaluate(self, z: np.ndarray) -> np.ndarray:
        k = self.piece_index(z)
        s = z - self.x[k]
        return self.a[k] + s * (self.b[k] + s * (self.c[k] + s * self.d[k]))   # schéma de Horner

    def coefficients(self, k: int) -> tuple[float, float, float, float]:
        """(a_k, b_k, c_k, d_k) du morceau k — pratique pour afficher l'équation."""
        return float(self.a[k]), float(self.b[k]), float(self.c[k]), float(self.d[k])


METHODS = {"spline": CubicSpline, "lagrange": LagrangeInterpolator}
