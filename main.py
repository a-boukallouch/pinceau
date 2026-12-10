"""
PINCEAU — redessine les contours d'une image avec des polynômes.

UTILISATION LA PLUS SIMPLE (VS Code) :
    1. Mets une image dans le dossier  images/
    2. Lance ce fichier (bouton ▶ « Run Python File »)
    -> il prend l'image la plus récente, affiche l'animation et enregistre le
       résultat dans  resultats/

EN LIGNE DE COMMANDE :
    python main.py                           (dernière image de images/, sinon un exemple)
    python main.py photo.jpg
    python main.py photo.jpg --style neon --method lagrange --gif
    python main.py --sample vitrail
    python main.py --help                    (tous les réglages)
"""
import argparse
import sys
from pathlib import Path

from pinceau import Pinceau, PinceauConfig
from pinceau.image_io import latest_image_in, load_image
from pinceau.render import STYLES, Renderer
from pinceau.samples import SAMPLES

ROOT = Path(__file__).parent

# ======================= RÉGLAGES PAR DÉFAUT (modifie-les ici) =======================
METHODE = "spline"       # "spline" ou "lagrange"
DETAILS = 55             # 1..100 : plus haut = plus de contours
PAS = 5                  # pixels entre deux nœuds
STYLE = "couleur"        # "couleur", "neon" ou "encre"
PINCEAUX = 8             # nombre de pinceaux qui dessinent en même temps
VITESSE = 4              # points avancés par pinceau à chaque image de l'animation
TAILLE = 340             # taille de travail en pixels (plus grand = plus lent)
REMPLIR = True           # faire apparaître la couleur à la fin
# ======================================================================================


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Redessine les contours d'une image avec des polynômes.")
    p.add_argument("image", nargs="?", help="chemin de l'image (par défaut : la plus récente de images/)")
    p.add_argument("--sample", choices=SAMPLES, help="utiliser une image d'exemple")
    p.add_argument("--method", choices=["spline", "lagrange"], default=METHODE)
    p.add_argument("--detail", type=float, default=DETAILS, help="1..100, plus haut = plus de contours")
    p.add_argument("--step", type=int, default=PAS, help="pixels entre deux nœuds")
    p.add_argument("--style", choices=STYLES, default=STYLE)
    p.add_argument("--pens", type=int, default=PINCEAUX)
    p.add_argument("--speed", type=int, default=VITESSE)
    p.add_argument("--size", type=int, default=TAILLE, help="taille de travail en pixels")
    p.add_argument("--no-fill", action="store_true", help="ne pas remplir la couleur")
    p.add_argument("--gif", action="store_true", help="enregistrer aussi l'animation en GIF")
    p.add_argument("--no-show", action="store_true", help="ne pas ouvrir de fenêtre")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if args.sample:
        name, image = args.sample, SAMPLES[args.sample]()
    else:
        path = Path(args.image) if args.image else latest_image_in(ROOT / "images")
        if path is None:
            print("Aucune image dans images/ : j'utilise l'exemple « joukowsky ».")
            name, image = "joukowsky", SAMPLES["joukowsky"]()
        else:
            if not path.exists():
                sys.exit(f"Fichier introuvable : {path}")
            print(f"Image : {path}")
            name, image = path.stem, load_image(path)

    config = PinceauConfig(max_side=args.size, detail=args.detail, step=args.step,
                           method=args.method, fill=REMPLIR and not args.no_fill)
    result = Pinceau(config).run(image)
    print(result.summary())

    out_dir = ROOT / "resultats"
    out_dir.mkdir(exist_ok=True)
    stem = f"{name}_{args.method}_{args.style}"
    renderer = Renderer(args.style)
    png = out_dir / f"{stem}.png"
    renderer.save_final(result, png)
    print(f"Résultat enregistré : {png}")

    gif = out_dir / f"{stem}.gif" if args.gif else None
    if gif or not args.no_show:
        if gif:
            print("Enregistrement du GIF (environ 20 à 40 secondes)…")
        renderer.animate(result, n_pens=args.pens, speed=args.speed, save=gif, show=not args.no_show)
        if gif:
            print(f"Animation enregistrée : {gif}")


if __name__ == "__main__":
    main()
