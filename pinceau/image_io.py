"""Charger une image depuis un fichier et la réduire à une taille de travail."""
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


def load_image(path: str | Path) -> np.ndarray:
    """Fichier image -> tableau (H, W, 3) de float entre 0 et 255 (transparence ignorée)."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=float)


def resize_max_side(image: np.ndarray, max_side: int) -> np.ndarray:
    """Réduit l'image pour que son plus grand côté fasse au plus `max_side` pixels (jamais d'agrandissement)."""
    H, W = image.shape[:2]
    scale = min(1.0, max_side / max(H, W))
    if scale == 1.0:
        return np.asarray(image, dtype=float)
    size = (max(2, round(W * scale)), max(2, round(H * scale)))
    im = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8))
    return np.asarray(im.resize(size, Image.LANCZOS), dtype=float)


def latest_image_in(folder: str | Path) -> Path | None:
    """Image la plus récemment modifiée d'un dossier (ou None s'il n'y en a pas)."""
    folder = Path(folder)
    if not folder.is_dir():
        return None
    images = [p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]
    return max(images, key=lambda p: p.stat().st_mtime) if images else None
