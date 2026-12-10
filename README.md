# Pinceau — redrawing a photo with polynomials

Pinceau ("paintbrush" in French) takes an image, finds its edges, and redraws each one as a
smooth curve made of polynomials, then fills in the colour. Everything is written by hand in
Python and NumPy: no OpenCV, no SciPy in the pipeline, no neural network.

| Cubic splines (default) | Global Lagrange polynomial | Neon style |
|---|---|---|
| ![spline](docs/spline.jpg) | ![lagrange](docs/lagrange.jpg) | ![neon](docs/neon.jpg) |

The middle image is on purpose: one high-degree polynomial per curve oscillates wildly
between the points (Runge's phenomenon). Cubic splines go through the same points without
that problem.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt

python main.py --sample vitrail            # built-in example image
python main.py my_photo.jpg                # your own image
python main.py my_photo.jpg --style neon --method lagrange
python main.py my_photo.jpg --gif          # also save the drawing animation
```

With no argument, `main.py` takes the most recent image in `images/`. Results are written to
`resultats/`. Python 3.10 or newer.

| Option | Default | Effect |
|---|---|---|
| `--method` | `spline` | `spline`: smooth, stable curves. `lagrange`: one polynomial per curve (Runge) |
| `--detail` | 55 | 1 to 100. Higher means a lower gradient threshold, so more edges |
| `--step` | 5 | Pixels between two nodes |
| `--style` | `couleur` | `couleur`, `neon` or `encre` (visual only) |
| `--size` | 340 | Working size in pixels |
| `--no-fill` | — | Skip the colour fill |

## How it works

1. **Grayscale.** `0.299 R + 0.587 G + 0.114 B`, one number per pixel.
2. **Gradient.** Second-order finite differences, written with shifted slices (no loops).
   The image is first smoothed with the separable kernel `[1, 4, 6, 4, 1] / 16`.
3. **Thin edges.** Non-maximum suppression along the gradient direction, then hysteresis with
   two thresholds. The high threshold is a quantile, so it adapts to each image (Canny method).
4. **Chains.** Edge pixels are linked into ordered chains by walking from neighbour to
   neighbour; short chains are dropped.
5. **Curves.** Each chain is parametrised by arc length `t`, giving two functions `x(t)` and
   `y(t)`, so a curve can be vertical or turn back on itself.
6. **Cubic splines.** Natural cubic splines through the nodes. The second derivatives at the
   nodes solve a tridiagonal system, solved with the Thomas algorithm (about `8n` operations
   instead of `n³/3`).
7. **Colour fill.** Each block of the image is approximated by a 2D polynomial with least
   squares, solved with a QR factorisation (Gram-Schmidt). A quadtree splits the block with the
   largest error first, using a priority queue (`heapq`).
8. **Rendering.** matplotlib draws and animates the curves (`LineCollection`, `FuncAnimation`).

The interpolation methods share one interface (an abstract base class), so the spline and the
Lagrange polynomial are interchangeable. The numerical parts were checked against reference
implementations (SciPy's `CubicSpline`, `numpy.linalg.solve`).

## Code layout

| File | What it does |
|---|---|
| `pinceau/grayscale.py` | Colour to grayscale |
| `pinceau/derivative.py` | Discrete derivative, image gradient |
| `pinceau/edges.py` | Smoothing, gradient norm, non-maximum suppression, hysteresis |
| `pinceau/chains.py` | Links edge pixels into ordered chains |
| `pinceau/curve.py` | Chain to curve `x(t), y(t)` with arc-length parameter |
| `pinceau/tridiagonal.py` | Thomas algorithm |
| `pinceau/interpolation.py` | `CubicSpline` and `LagrangeInterpolator`, same interface |
| `pinceau/qr.py`, `pinceau/fill.py` | Least squares with QR, quadtree colour fill |
| `pinceau/pipeline.py` | `Pinceau(config).run(image)`: the whole pipeline |
| `pinceau/render.py` | Final drawing and animation |
| `main.py` | Command-line entry point |

Use it as a library:

```python
from pinceau import Pinceau, PinceauConfig
from pinceau.image_io import load_image
from pinceau.render import Renderer

result = Pinceau(PinceauConfig(method="spline", detail=55)).run(load_image("photo.jpg"))
print(result.summary())
Renderer("neon").animate(result)
```

Code comments are in French.

## Context

Personal project built during my third year at INSA Toulouse, to apply
numerical analysis (finite differences, interpolation, linear systems, least squares) to
images. It is the first part of a series; the second one, a sketch classifier in PyTorch, is
[SketchNet](https://github.com/a-boukallouch/sketchnet).

Author: Amine Boukallouch.
