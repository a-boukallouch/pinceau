"""
ÉTAPE C1 — D'une chaîne de pixels à une courbe mathématique x(t), y(t).

Un contour peut revenir en arrière ou faire une boucle : y n'est pas une fonction de x.
On repère donc chaque point par t = la distance parcourue depuis le début de la chaîne,
et on interpole séparément x(t) et y(t).
"""
import numpy as np

from .interpolation import METHODS, Interpolator


class ParametricCurve:
    """
    Courbe (x(t), y(t)) passant par un nœud tous les `step` pixels d'une chaîne.

    method = "spline"   -> deux CubicSpline
    method = "lagrange" -> deux LagrangeInterpolator (au plus `lagrange_max_nodes` nœuds,
                           sinon les nombres deviennent astronomiques)
    """

    def __init__(self, pixels: np.ndarray, step: int = 5, method: str = "spline",
                 lagrange_max_nodes: int = 26):
        if method not in METHODS:
            raise ValueError(f"méthode inconnue : {method!r} (choix : {', '.join(METHODS)})")
        pts = np.asarray(pixels, dtype=float) + 0.5          # centre des pixels
        if len(pts) < 2:
            raise ValueError("une courbe a besoin d'au moins 2 pixels")
        self.method = method
        self.pixels = np.asarray(pixels)

        stride = step
        if method == "lagrange":
            stride = max(step, int(np.ceil((len(pts) - 1) / (lagrange_max_nodes - 1))))
        idx = list(range(0, len(pts) - 1, stride)) + [len(pts) - 1]
        if len(idx) > 2 and idx[-1] - idx[-2] < stride / 2:   # évite deux nœuds collés à la fin
            del idx[-2]
        self.nodes = pts[idx]                                  # (k, 2) : colonnes x, y

        steps = np.hypot(*np.diff(self.nodes, axis=0).T)
        self.t = np.concatenate([[0.0], np.cumsum(steps)])     # longueur parcourue à chaque nœud

        cls = METHODS[method]
        self.fx: Interpolator = cls(self.t, self.nodes[:, 0])
        self.fy: Interpolator = cls(self.t, self.nodes[:, 1])

    @property
    def length(self) -> float:
        return float(self.t[-1])

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_polynomials(self) -> int:
        """Nombre de polynômes utilisés (x et y) : 2 par morceau pour la spline, 2 en tout pour Lagrange."""
        return 2 * (self.n_nodes - 1) if self.method == "spline" else 2

    def sample(self, ds: float = 0.7) -> np.ndarray:
        """Points de la courbe tous les `ds` pixels environ : tableau (m, 2)."""
        m = max(2, int(np.ceil(self.length / ds)) + 1)
        tt = np.linspace(0.0, self.length, m)
        return np.column_stack([self.fx(tt), self.fy(tt)])

    def __repr__(self) -> str:
        return f"ParametricCurve({self.method}, {self.n_nodes} nœuds, longueur {self.length:.0f} px)"
