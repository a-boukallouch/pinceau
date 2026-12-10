"""
ÉTAPE A2 — Dérivée d'une suite de nombres (exactement ton Lab 3.1).
ÉTAPE A3 — Gradient d'une image : la dérivée dans les deux directions.

Intérieur (différence centrée, ordre 2) :   f'(x_i) ≈ (f_{i+1} − f_{i−1}) / (2h)
Bords (décentré, ordre 2, question 3.1c) :
    f'(x_0) ≈ (−3 f_0 + 4 f_1 − f_2) / (2h)
    f'(x_N) ≈ ( f_{N−2} − 4 f_{N−1} + 3 f_N) / (2h)

Dans une image, h = 1 pixel. Une dérivée grande = la luminosité change vite = un bord.
"""
import numpy as np


def derivative_1d(f: np.ndarray, h: float = 1.0, axis: int = -1) -> np.ndarray:
    """
    Dérivée discrète de f le long d'un axe.

    Pour un tableau 1D, c'est le D_x f du Lab 3.1. Pour un tableau 2D, `axis=1`
    dérive chaque LIGNE (variation horizontale), `axis=0` chaque COLONNE (verticale).
    Tout est vectorisé : aucune boucle Python sur les pixels.
    """
    f = np.moveaxis(np.asarray(f, dtype=float), axis, -1)   # l'axe à dériver passe en dernier
    n = f.shape[-1]
    df = np.zeros_like(f)
    if n == 2:                                   # deux points : pente simple
        slope = (f[..., 1] - f[..., 0]) / h
        df[..., 0] = slope
        df[..., 1] = slope
    elif n >= 3:
        df[..., 1:-1] = (f[..., 2:] - f[..., :-2]) / (2 * h)
        df[..., 0] = (-3 * f[..., 0] + 4 * f[..., 1] - f[..., 2]) / (2 * h)
        df[..., -1] = (f[..., -3] - 4 * f[..., -2] + 3 * f[..., -1]) / (2 * h)
    return np.moveaxis(df, -1, axis)


def gradient(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Gradient d'une image en niveaux de gris.

    gx = dérivée le long de chaque ligne   (≈ ∂L/∂x, x vers la droite)
    gy = dérivée le long de chaque colonne (≈ ∂L/∂y, y vers le BAS en image)
    """
    gx = derivative_1d(gray, axis=1)
    gy = derivative_1d(gray, axis=0)
    return gx, gy
