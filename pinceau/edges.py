"""
ÉTAPES A3 → B2 — Trouver les contours d'une image.

1. Lisser un peu l'image (sinon la dérivée réagit au bruit de chaque pixel).
2. Norme du gradient  |∇L| = sqrt(gx² + gy²)  : « à quel point ça change, peu importe la direction ».
3. Ne garder que les maxima locaux dans la direction du gradient -> contours d'1 pixel d'épaisseur.
4. Double seuil (hystérésis) : un pixel fort est gardé ; un pixel moyen n'est gardé
   que s'il est relié à un pixel fort. Ça évite les contours en pointillés.
"""
from dataclasses import dataclass

import numpy as np

from .derivative import gradient

# filtre binomial 1-4-6-4-1 : une moyenne pondérée des voisins (approximation d'une gaussienne)
_SMOOTH_KERNEL = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0


def smooth(image: np.ndarray, passes: int = 1) -> np.ndarray:
    """Floute l'image : chaque pixel devient la moyenne pondérée de ses voisins (horizontal puis vertical)."""
    out = np.asarray(image, dtype=float)
    H, W = out.shape
    for _ in range(passes):
        p = np.pad(out, ((0, 0), (2, 2)), mode="edge")
        out = sum(w * p[:, k:k + W] for k, w in enumerate(_SMOOTH_KERNEL))
        p = np.pad(out, ((2, 2), (0, 0)), mode="edge")
        out = sum(w * p[k:k + H, :] for k, w in enumerate(_SMOOTH_KERNEL))
    return out


def _shift(padded: np.ndarray, dy: int, dx: int, H: int, W: int) -> np.ndarray:
    """Voisin (y+dy, x+dx) de chaque pixel, à partir d'un tableau entouré d'1 pixel de bordure."""
    return padded[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]


def non_max_suppression(mag: np.ndarray, gx: np.ndarray, gy: np.ndarray, min_mag: float = 1.0) -> np.ndarray:
    """
    Garde un pixel seulement s'il est au moins aussi fort que ses 2 voisins
    DANS LA DIRECTION DU GRADIENT (perpendiculaire au contour). Résultat : contours fins.

    La direction est arrondie à l'une des 4 directions possibles sur une grille :
    horizontale, verticale, ou l'une des deux diagonales (tan 22,5° ≈ 0,4142).
    """
    H, W = mag.shape
    ax, ay = np.abs(gx), np.abs(gy)
    horizontal = ay <= ax * 0.4142
    vertical = ay >= ax * 2.4142
    diagonal = ~horizontal & ~vertical
    same_sign = gx * gy > 0
    padded = np.pad(mag, 1)
    keep = np.zeros_like(mag, dtype=bool)
    for mask, (dy, dx) in [(horizontal, (0, 1)), (vertical, (1, 0)),
                           (diagonal & same_sign, (1, 1)), (diagonal & ~same_sign, (1, -1))]:
        # « > » d'un côté et « >= » de l'autre : si deux voisins sont exactement à égalité
        # (bord pile entre deux pixels), on n'en garde qu'un seul
        is_max = (mag > _shift(padded, dy, dx, H, W)) & (mag >= _shift(padded, -dy, -dx, H, W))
        keep |= mask & is_max
    keep &= mag >= min_mag
    keep[0, :] = keep[-1, :] = keep[:, 0] = keep[:, -1] = False
    return np.where(keep, mag, 0.0)


def hysteresis(nms: np.ndarray, low: float, high: float) -> np.ndarray:
    """
    Double seuil. On part des pixels forts (>= high) et on « fait pousser » la zone
    vers les pixels voisins moyens (>= low), jusqu'à ce que plus rien ne bouge.
    """
    H, W = nms.shape
    weak = nms >= low
    edges = nms >= high
    while True:
        padded = np.pad(edges, 1)
        grown = np.zeros_like(edges)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                grown |= _shift(padded, dy, dx, H, W)
        new_edges = grown & weak
        if np.array_equal(new_edges, edges):
            return edges
        edges = new_edges


@dataclass
class EdgeResult:
    smoothed: np.ndarray
    gx: np.ndarray
    gy: np.ndarray
    magnitude: np.ndarray
    thin: np.ndarray       # après suppression des non-maxima
    edges: np.ndarray      # carte finale (booléens)
    high: float
    low: float


class EdgeDetector:
    """
    Détecteur de contours (même principe que le détecteur de Canny).

    detail (1..100) : plus il est grand, plus le seuil est bas, donc plus de contours.
    Le seuil fort est un quantile de |∇L| : detail = 55 -> on garde environ les 12 % de
    pixels où le gradient est le plus fort.
    """

    def __init__(self, detail: float = 55, smooth_passes: int = 1, low_ratio: float = 0.4):
        if not 1 <= detail <= 100:
            raise ValueError("detail doit être entre 1 et 100")
        self.detail = detail
        self.smooth_passes = smooth_passes
        self.low_ratio = low_ratio

    def thresholds(self, magnitude: np.ndarray) -> tuple[float, float]:
        q = 0.985 - (self.detail / 100) * 0.2
        high = max(3.0, float(np.quantile(magnitude, q)))
        return self.low_ratio * high, high

    def detect(self, gray: np.ndarray) -> EdgeResult:
        smoothed = smooth(gray, self.smooth_passes)
        gx, gy = gradient(smoothed)
        magnitude = np.hypot(gx, gy)
        thin = non_max_suppression(magnitude, gx, gy)
        low, high = self.thresholds(magnitude)
        edges = hysteresis(thin, low, high)
        return EdgeResult(smoothed, gx, gy, magnitude, thin, edges, high, low)
