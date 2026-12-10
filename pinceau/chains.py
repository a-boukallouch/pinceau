"""
ÉTAPE B3 — Relier les pixels de contour en chaînes ordonnées.

La carte de contours n'est qu'un tableau de vrai/faux. Pour dessiner une courbe, il faut
une LISTE DE POINTS DANS L'ORDRE. On part d'un pixel de contour et on « marche » de
voisin en voisin (8 voisins possibles), en préférant continuer tout droit.
"""
import numpy as np

# les 8 directions, dans l'ordre du cercle : droite, bas-droite, bas, bas-gauche, ...
DX = (1, 1, 0, -1, -1, -1, 0, 1)
DY = (0, 1, 1, 1, 0, -1, -1, -1)


class ChainTracer:
    """Transforme une carte de contours (H, W) booléenne en liste de chaînes de pixels."""

    def __init__(self, min_length: int = 12, max_chains: int = 2500):
        self.min_length = min_length
        self.max_chains = max_chains

    def _walk(self, start, edges, visited):
        """Marche depuis `start` tant qu'il existe un voisin de contour pas encore visité."""
        H, W = edges.shape
        path = [start]
        y, x = start
        direction = -1
        while True:
            if direction < 0:
                order = range(8)
            else:   # d'abord tout droit, puis de plus en plus tourné (jamais demi-tour)
                d = direction
                order = (d, (d + 1) % 8, (d + 7) % 8, (d + 2) % 8, (d + 6) % 8, (d + 3) % 8, (d + 5) % 8)
            for d in order:
                ny, nx = y + DY[d], x + DX[d]
                if 0 <= ny < H and 0 <= nx < W and edges[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    path.append((ny, nx))
                    y, x, direction = ny, nx, d
                    break
            else:
                return path

    def trace(self, edges: np.ndarray) -> list[np.ndarray]:
        """
        OUTPUT : liste de tableaux (n, 2) de coordonnées (x, y) entières, triée de la
        plus longue à la plus courte chaîne.
        """
        edges = np.asarray(edges, dtype=bool)
        visited = np.zeros_like(edges)
        chains = []
        for y, x in np.argwhere(edges):
            if visited[y, x]:
                continue
            visited[y, x] = True
            forward = self._walk((y, x), edges, visited)
            backward = self._walk((y, x), edges, visited)     # l'autre sens depuis le même départ
            chain = backward[::-1] + forward[1:]
            if len(chain) >= self.min_length:
                chains.append(np.array([(px, py) for py, px in chain], dtype=int))
        chains.sort(key=len, reverse=True)
        return chains[: self.max_chains]
