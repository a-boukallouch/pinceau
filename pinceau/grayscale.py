"""
ÉTAPE A1 — Passer une image en niveaux de gris.

Une image couleur est un tableau (H, W, 3) : pour chaque pixel, Rouge, Vert, Bleu.
La luminosité perçue est une moyenne PONDÉRÉE (l'œil voit mieux le vert que le bleu) :

    L = 0.299 R + 0.587 G + 0.114 B
"""
import numpy as np

LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114])


def rgb_to_gray(image: np.ndarray) -> np.ndarray:
    """(H, W, 3) -> (H, W). Une image déjà grise (H, W) est renvoyée telle quelle (copie)."""
    image = np.asarray(image, dtype=float)
    if image.ndim == 2:
        return image.copy()
    # image[..., :3] a la forme (H, W, 3) ; le produit avec un vecteur de 3 poids
    # fait la somme pondérée sur le dernier axe -> (H, W)
    return image[..., :3] @ LUMA_WEIGHTS
