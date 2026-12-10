"""
Dessin et animation avec matplotlib.

    Renderer("couleur").save_final(result, "sortie.png")
    Renderer("neon").animate(result)          # fenêtre animée
    Renderer("encre").animate(result, save="anim.gif")
"""
import colorsys
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection

from .grayscale import rgb_to_gray

STYLES = {
    #          fond        remplissage : opacité, luminosité
    "couleur": ("#0b1c30", 1.00, 0.72),
    "neon":    ("#050a16", 1.00, 0.60),
    "encre":   ("#f1ece0", 0.55, 1.00),
}


@dataclass
class Stroke:
    """Tous les petits segments à dessiner, dans l'ordre où les pinceaux les tracent."""
    segments: np.ndarray        # (S, 2, 2)
    colors: np.ndarray          # (S, 4)
    end_of_frame: np.ndarray    # nb de segments déjà tracés à la fin de chaque image
    heads: list                 # positions des pinceaux à chaque image


class Renderer:
    def __init__(self, style: str = "couleur", figsize: float = 8.0):
        if style not in STYLES:
            raise ValueError(f"style inconnu : {style!r} (choix : {', '.join(STYLES)})")
        self.style = style
        self.background, self.fill_alpha, self.fill_brightness = STYLES[style]
        self.figsize = figsize

    # ------------------------------------------------------------------ couleurs
    def _color(self, image, x, y, curve_id, k):
        if self.style == "encre":
            return (24 / 255, 30 / 255, 48 / 255, 0.85)
        if self.style == "neon":
            hue = ((190 + (curve_id * 37 + k * 0.4) % 160) % 360) / 360
            return (*colorsys.hsv_to_rgb(hue, 0.75, 1.0), 1.0)
        H, W = image.shape[:2]
        r, g, b = image[min(H - 1, max(0, int(y))), min(W - 1, max(0, int(x)))] / 255
        lift = 0.35                                    # éclaircit pour ressortir sur le fond sombre
        return (r + (1 - r) * lift, g + (1 - g) * lift, b + (1 - b) * lift, 1.0)

    def fill_image(self, result) -> np.ndarray | None:
        if result.fill is None:
            return None
        H, W = result.shape
        img = result.fill.render(2 * H, 2 * W) / 255
        if self.style == "neon":
            img = plt.get_cmap("magma")(rgb_to_gray(img * 255) / 255)[..., :3]
        return np.clip(img * self.fill_brightness, 0, 1)

    # ------------------------------------------------------------------ ordre de tracé
    def schedule(self, result, n_pens: int = 8, speed: int = 4, max_frames: int = 360) -> Stroke:
        """
        Simule `n_pens` pinceaux : chacun prend la prochaine courbe (les plus longues d'abord)
        et avance de `speed` points par image. Si ça fait trop d'images, on accélère.
        """
        H, W = result.shape
        paths = [c.sample() for c in result.curves]
        total = sum(len(p) for p in paths)
        speed = max(speed, int(np.ceil(total / (n_pens * max_frames))))
        segments, colors, end_of_frame, heads = [], [], [], []
        queue, pens = 0, []
        while pens or queue < len(paths):
            while len(pens) < n_pens and queue < len(paths):
                pens.append([queue, 0])
                queue += 1
            frame_heads = []
            for pen in pens:
                cid, i = pen
                pts = paths[cid]
                to = min(len(pts) - 1, i + speed)
                for k in range(i, to):
                    a, b = pts[k], pts[k + 1]
                    # Lagrange peut « exploser » (Runge) : on ne dessine pas ce qui sort du cadre
                    if np.all(np.isfinite([a, b])) and max(abs(a[0] - W / 2), abs(b[0] - W / 2)) < 1.5 * W \
                            and max(abs(a[1] - H / 2), abs(b[1] - H / 2)) < 1.5 * H:
                        segments.append((a, b))
                        colors.append(self._color(result.image, a[0], a[1], cid, k))
                pen[1] = to
                if np.all(np.isfinite(pts[to])):
                    frame_heads.append(pts[to])
            pens = [p for p in pens if p[1] < len(paths[p[0]]) - 1]
            end_of_frame.append(len(segments))
            heads.append(np.array(frame_heads).reshape(-1, 2))
        return Stroke(np.array(segments).reshape(-1, 2, 2), np.array(colors).reshape(-1, 4),
                      np.array(end_of_frame), heads)

    # ------------------------------------------------------------------ figure
    def _figure(self, result):
        H, W = result.shape
        fig = plt.figure(figsize=(self.figsize, self.figsize * H / W), facecolor=self.background)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_facecolor(self.background)
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)            # l'axe y des images pointe vers le bas
        ax.set_aspect("equal")
        ax.axis("off")
        return fig, ax

    def _layers(self, ax, result):
        H, W = result.shape
        fill = self.fill_image(result)
        fill_artist = None
        if fill is not None:
            fill_artist = ax.imshow(fill, extent=(0, W, H, 0), alpha=0.0, zorder=0, interpolation="bilinear")
        width = {"encre": 1.1, "neon": 0.9, "couleur": 1.2}[self.style]
        glow = LineCollection([], linewidths=4.0, alpha=0.18, zorder=1, capstyle="round") if self.style == "neon" else None
        if glow is not None:
            ax.add_collection(glow)
        ink = LineCollection([], linewidths=width, zorder=2, capstyle="round")
        ax.add_collection(ink)
        return fill_artist, glow, ink

    def save_final(self, result, path, dpi: int = 150):
        """Image finale (tous les traits + remplissage) enregistrée en PNG."""
        stroke = self.schedule(result, n_pens=1, speed=10**9, max_frames=1)
        fig, ax = self._figure(result)
        fill_artist, glow, ink = self._layers(ax, result)
        if fill_artist is not None:
            fill_artist.set_alpha(self.fill_alpha)
        for lc in (glow, ink):
            if lc is not None:
                lc.set_segments(stroke.segments)
                lc.set_color(stroke.colors)
        fig.savefig(path, dpi=dpi, facecolor=self.background)
        plt.close(fig)

    def animate(self, result, n_pens: int = 8, speed: int = 4, fps: int = 30,
                save: str | None = None, show: bool = True, max_frames: int | None = None):
        """
        Anime le tracé, puis fait apparaître la couleur. `save="x.gif"` enregistre un GIF.
        Pour un GIF, on limite le nombre d'images (sinon le fichier est énorme et long à créer).
        """
        if max_frames is None:
            max_frames = 120 if save else 360
        stroke = self.schedule(result, n_pens, speed, max_frames=max_frames)
        n_draw = len(stroke.end_of_frame)
        n_fade = (12 if save else 30) if result.fill is not None else 0
        fig, ax = self._figure(result)
        fill_artist, glow, ink = self._layers(ax, result)
        pens = ax.scatter([], [], s=22, c="#ffb547", zorder=3, edgecolors="none")

        def update(frame):
            n = stroke.end_of_frame[min(frame, n_draw - 1)] if n_draw else 0
            for lc in (glow, ink):
                if lc is not None:
                    lc.set_segments(stroke.segments[:n])
                    lc.set_color(stroke.colors[:n])
            if frame < n_draw:
                pens.set_offsets(stroke.heads[frame])
            else:
                pens.set_offsets(np.empty((0, 2)))
                if fill_artist is not None:
                    fill_artist.set_alpha(self.fill_alpha * min(1.0, (frame - n_draw + 1) / n_fade))
            return [a for a in (fill_artist, glow, ink, pens) if a is not None]

        anim = FuncAnimation(fig, update, frames=n_draw + n_fade, interval=1000 / fps, blit=False, repeat=False)
        if save:
            anim.save(save, writer=PillowWriter(fps=fps), dpi=70, savefig_kwargs={"facecolor": self.background})
        if show:
            plt.show()
        else:
            plt.close(fig)
        return anim
