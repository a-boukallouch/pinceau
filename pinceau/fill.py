"""
Remplissage couleur par moindres carrés 2D (Lab 2.4 en deux dimensions) + quadtree.

Dans chaque bloc rectangulaire, la couleur est approximée par un polynôme
    p(u, v) = Σ c_ij u^i v^j   (u, v dans [−1, 1], i + j <= degré)
On découpe toujours en 4 le bloc qui fait la plus grosse erreur, jusqu'au budget
de coefficients.
"""
import heapq
import itertools
from dataclasses import dataclass, field

import numpy as np

from .qr import back_substitution, monomial_exponents, thin_qr, vandermonde_2d


@dataclass
class Block:
    x: int
    y: int
    w: int
    h: int
    exps: np.ndarray = field(repr=False, default=None)
    coeffs: np.ndarray = field(repr=False, default=None)   # (n_monômes, 3)
    mse: float = 0.0

    @property
    def priority(self) -> float:
        """Erreur totale du bloc = erreur moyenne × aire. Un bloc de 1 pixel ne se découpe plus."""
        return self.mse * self.w * self.h if (self.w > 1 or self.h > 1) else 0.0


class QuadTreeFill:
    def __init__(self, degree: int = 2, budget: int = 9000, grid: int = 18):
        self.degree = degree
        self.budget = budget
        self.grid = grid          # au plus grid x grid pixels échantillonnés par bloc
        self._cache = {}

    def _factor(self, nu: int, nv: int):
        """Même grille d'échantillons -> même matrice A -> même QR : on la calcule une fois."""
        key = (nu, nv)
        if key not in self._cache:
            a, b = np.meshgrid(np.arange(nu), np.arange(nv))          # b = ligne, a = colonne
            u = (2 * (a.ravel() + 0.5) / nu - 1)
            v = (2 * (b.ravel() + 0.5) / nv - 1)
            exps = monomial_exponents(self.degree, nu - 1, nv - 1)
            A = vandermonde_2d(u, v, exps)
            Q, R = thin_qr(A)
            self._cache[key] = (exps, A, Q, R)
        return self._cache[key]

    def _fit_block(self, blk: Block) -> Block:
        nu, nv = min(blk.w, self.grid), min(blk.h, self.grid)
        exps, A, Q, R = self._factor(nu, nv)
        rows = blk.y + ((np.arange(nv) + 0.5) * blk.h / nv).astype(int)
        cols = blk.x + ((np.arange(nu) + 0.5) * blk.w / nu).astype(int)
        b = self.image[np.ix_(rows, cols)].reshape(-1, 3)             # (m, 3) : R, G, B
        C = back_substitution(R, Q.T @ b)                              # 3 moindres carrés d'un coup
        blk.exps, blk.coeffs = exps, C
        blk.mse = float(np.mean((b - A @ C) ** 2))
        return blk

    def fit(self, image: np.ndarray) -> "QuadTreeFill":
        self.image = np.asarray(image, dtype=float)[..., :3]
        H, W = self.image.shape[:2]
        counter = itertools.count()
        root = self._fit_block(Block(0, 0, W, H))
        heap = [(-root.priority, next(counter), root)]
        self.leaves = {id(root): root}
        n_coeffs = len(root.exps) * 3
        while heap and n_coeffs < self.budget:
            neg_p, _, blk = heapq.heappop(heap)
            if -neg_p <= 1e-6:
                break
            del self.leaves[id(blk)]
            n_coeffs -= len(blk.exps) * 3
            for child in self._split(blk):
                self._fit_block(child)
                self.leaves[id(child)] = child
                n_coeffs += len(child.exps) * 3
                heapq.heappush(heap, (-child.priority, next(counter), child))
        self.n_coeffs = n_coeffs
        return self

    @staticmethod
    def _split(b: Block) -> list[Block]:
        w1, h1 = b.w // 2, b.h // 2
        if b.w >= 2 and b.h >= 2:
            return [Block(b.x, b.y, w1, h1), Block(b.x + w1, b.y, b.w - w1, h1),
                    Block(b.x, b.y + h1, w1, b.h - h1), Block(b.x + w1, b.y + h1, b.w - w1, b.h - h1)]
        if b.w >= 2:
            return [Block(b.x, b.y, w1, b.h), Block(b.x + w1, b.y, b.w - w1, b.h)]
        return [Block(b.x, b.y, b.w, h1), Block(b.x, b.y + h1, b.w, b.h - h1)]

    def render(self, out_h: int, out_w: int) -> np.ndarray:
        """Évalue les polynômes sur une grille de taille (out_h, out_w) — n'importe quelle résolution."""
        H, W = self.image.shape[:2]
        sy, sx = out_h / H, out_w / W
        out = np.zeros((out_h, out_w, 3))
        for b in self.leaves.values():
            y0, y1 = round(b.y * sy), round((b.y + b.h) * sy)
            x0, x1 = round(b.x * sx), round((b.x + b.w) * sx)
            if y1 <= y0 or x1 <= x0:
                continue
            v = 2 * ((np.arange(y0, y1) + 0.5) / sy - b.y) / b.h - 1
            u = 2 * ((np.arange(x0, x1) + 0.5) / sx - b.x) / b.w - 1
            U, V = np.meshgrid(u, v)
            vals = vandermonde_2d(U.ravel(), V.ravel(), b.exps) @ b.coeffs
            out[y0:y1, x0:x1] = vals.reshape(y1 - y0, x1 - x0, 3)
        return np.clip(out, 0, 255)

    @property
    def n_blocks(self) -> int:
        return len(self.leaves)
