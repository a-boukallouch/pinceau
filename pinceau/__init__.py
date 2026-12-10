"""
pinceau — redessine les contours d'une image avec des courbes polynomiales.

Pipeline (dans l'ordre de la feuille de route) :
    grayscale     A1  couleur -> niveaux de gris
    derivative    A2  dérivée discrète (Lab 3.1) et gradient d'une image
    edges         A3-B2  contours : lissage, norme du gradient, maxima locaux, double seuil
    chains        B3  relier les pixels de contour en chaînes ordonnées
    curve         C1  chaîne de pixels -> courbe paramétrée x(t), y(t)
    tridiagonal   C2  système tridiagonal (algorithme de Thomas, Lab 2.3)
    interpolation C3/D  spline cubique naturelle (Lab 3.4) et Lagrange (Lab 3.2)
    qr, fill          remplissage couleur par moindres carrés 2D (Lab 2.4)
    pipeline          tout assemblé : Pinceau(config).run(image)
    render            dessin et animation matplotlib
"""
from .pipeline import Pinceau, PinceauConfig, PinceauResult

__all__ = ["Pinceau", "PinceauConfig", "PinceauResult"]
