"""Images d'exemple calculées pixel par pixel (aucun fichier nécessaire)."""
import numpy as np


def joukowsky(w: int = 480, h: int = 300) -> np.ndarray:
    """
    Le profil d'aile du Lab 3.4 dans un écoulement : écoulement potentiel autour d'un
    cylindre (circulation fixée par la condition de Kutta), transporté par z = ζ + 1/ζ.
    Les bandes colorées sont les lignes de courant.
    """
    s = complex(-0.10, 0.12)                       # centre du cercle
    R = abs(1 - s)                                 # le cercle passe par ζ = 1 (bord de fuite)
    alpha, U = np.radians(9), 1.0
    theta_te = np.angle(1 - s)
    gamma = -4 * np.pi * U * R * np.sin(theta_te - alpha)
    xmax = 2.35
    half_h = xmax * h / w
    xs = np.linspace(-xmax, xmax, w, endpoint=False) + xmax / w
    ys = np.linspace(half_h + 0.15, -half_h + 0.15, h, endpoint=False) - half_h / h
    z = xs[None, :] + 1j * ys[:, None]
    root = np.sqrt(z * z - 4)
    zeta = (z + root) / 2
    inside_unit = np.abs(zeta) < 1
    zeta[inside_unit] = ((z - root) / 2)[inside_unit]       # racine hors du cercle unité
    zp = zeta - s
    airfoil = np.abs(zp) < R
    zp_safe = np.where(airfoil, R * 2, zp)
    W_pot = U * (zp_safe * np.exp(-1j * alpha) + R**2 * np.exp(1j * alpha) / zp_safe) \
        + 1j * gamma / (2 * np.pi) * np.log(zp_safe)
    psi = W_pot.imag
    dW = U * (np.exp(-1j * alpha) - R**2 * np.exp(1j * alpha) / zp_safe**2) + 1j * gamma / (2 * np.pi * zp_safe)
    zeta_safe = np.where(airfoil, 2, zeta)
    speed = np.minimum(2.4, np.abs(dW) / np.maximum(1e-6, np.abs(1 - 1 / zeta_safe**2)))

    band = psi * 4.2
    frac = band - np.floor(band)
    line = np.exp(-((frac - 0.5) / 0.07) ** 2)
    t = np.minimum(1, speed / 2)
    alt = np.where(np.floor(band).astype(int) & 1, 1.0, 0.86)
    img = np.stack([(18 + 60 * t + 190 * t * t) * alt + 170 * line,
                    (40 + 120 * t - 20 * t * t) * alt + 190 * line,
                    (90 + 110 * (1 - t)) * alt + 200 * line], axis=-1)
    shade = 225 + 25 * (ys[:, None] + 0.2)
    wing = np.stack([shade, shade + 4, shade + 10], axis=-1) * np.ones((1, w, 1))
    img = np.where(airfoil[..., None], wing, img)
    return np.clip(img, 0, 255)


def vitrail(w: int = 420, h: int = 420, n_cells: int = 46, seed: int = 2024) -> np.ndarray:
    """Un vitrail : diagramme de Voronoï, cellules colorées séparées par des plombs sombres."""
    rng = np.random.default_rng(seed)
    palette = np.array([[231, 72, 86], [255, 179, 71], [72, 181, 163], [66, 116, 214],
                        [155, 89, 182], [246, 213, 92], [40, 160, 220], [236, 112, 160]], float)
    pts = rng.random((n_cells, 2)) * [w, h]
    colors = palette[rng.integers(0, len(palette), n_cells)]
    light = 0.75 + 0.35 * rng.random(n_cells)
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.hypot(xx[..., None] - pts[:, 0], yy[..., None] - pts[:, 1])   # (h, w, n)
    order = np.argsort(d, axis=-1)
    nearest, second = order[..., 0], order[..., 1]
    d1 = np.take_along_axis(d, nearest[..., None], -1)[..., 0]
    d2 = np.take_along_axis(d, second[..., None], -1)[..., 0]
    edge = d2 - d1
    glow = 0.8 + 0.45 * np.exp(-((xx - w * 0.35) ** 2 + (yy - h * 0.3) ** 2) / (2 * (w * 0.35) ** 2))
    inner = np.minimum(1, edge / 14)
    img = colors[nearest] * (light[nearest] * glow * (0.75 + 0.25 * inner))[..., None]
    img[edge < 2.2] = [28, 26, 38]
    return np.clip(img, 0, 255)


SAMPLES = {"joukowsky": joukowsky, "vitrail": vitrail}
