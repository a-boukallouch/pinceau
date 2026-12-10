"""
Tout assemblé : image -> contours -> chaînes -> courbes polynomiales (+ remplissage).

    from pinceau import Pinceau, PinceauConfig
    result = Pinceau(PinceauConfig(method="spline", detail=55)).run(image)
"""
import time
from dataclasses import dataclass, field

import numpy as np

from .chains import ChainTracer
from .curve import ParametricCurve
from .edges import EdgeDetector, EdgeResult
from .fill import QuadTreeFill
from .grayscale import rgb_to_gray
from .image_io import resize_max_side


@dataclass
class PinceauConfig:
    """Tous les réglages, avec leur sens (ce sont les mêmes que sur le site)."""
    max_side: int = 340          # taille de travail (px) : plus grand = plus de détails mais plus lent
    detail: float = 55           # 1..100 : plus haut = seuil plus bas = plus de contours
    step: int = 5                # pixels entre deux nœuds d'une courbe
    method: str = "spline"       # "spline" (stable) ou "lagrange" (Runge !)
    min_chain: int = 12          # on ignore les contours plus courts que ça (pixels)
    max_chains: int = 2500
    fill: bool = True            # remplir la couleur par moindres carrés 2D à la fin
    fill_degree: int = 2
    fill_budget: int = 9000      # nombre total de coefficients pour le remplissage
    fill_side: int = 170         # taille de l'image utilisée pour le remplissage


@dataclass
class PinceauResult:
    image: np.ndarray                       # image de travail (H, W, 3)
    edges: EdgeResult
    chains: list
    curves: list                            # list[ParametricCurve]
    fill: QuadTreeFill | None
    timings: dict = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        return self.image.shape[:2]

    def summary(self) -> str:
        n_nodes = sum(c.n_nodes for c in self.curves)
        n_poly = sum(c.n_polynomials for c in self.curves)
        H, W = self.shape
        lines = [f"Image de travail : {W} x {H} px",
                 f"Pixels de contour : {int(self.edges.edges.sum())}  (seuils : {self.edges.low:.1f} / {self.edges.high:.1f})",
                 f"Courbes : {len(self.curves)}   nœuds : {n_nodes}   polynômes : {n_poly}"]
        if self.fill is not None:
            lines.append(f"Remplissage : {self.fill.n_blocks} blocs, {self.fill.n_coeffs} coefficients")
        lines.append("Temps : " + ", ".join(f"{k} {v * 1000:.0f} ms" for k, v in self.timings.items()))
        return "\n".join(lines)


class Pinceau:
    def __init__(self, config: PinceauConfig | None = None):
        self.config = config or PinceauConfig()

    def run(self, image: np.ndarray) -> PinceauResult:
        cfg = self.config
        timings = {}

        t0 = time.perf_counter()
        work = resize_max_side(np.asarray(image, dtype=float)[..., :3], cfg.max_side)
        gray = rgb_to_gray(work)
        edges = EdgeDetector(detail=cfg.detail).detect(gray)
        timings["contours"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        chains = ChainTracer(cfg.min_chain, cfg.max_chains).trace(edges.edges)
        timings["chaînage"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        curves = [ParametricCurve(ch, step=cfg.step, method=cfg.method) for ch in chains]
        timings["courbes"] = time.perf_counter() - t0

        fill = None
        if cfg.fill:
            t0 = time.perf_counter()
            small = resize_max_side(work, cfg.fill_side)
            fill = QuadTreeFill(cfg.fill_degree, cfg.fill_budget).fit(small)
            timings["remplissage"] = time.perf_counter() - t0

        return PinceauResult(work, edges, chains, curves, fill, timings)
