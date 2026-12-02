"""Écrit les marqueurs ArUco à coller sur le cube du pick & place (calib/cube_A4.pdf).

    uv run python calib/cube_markers.py              # cube de 30 mm
    uv run python calib/cube_markers.py --side 32    # --side = côté mesuré du cube [mm]

Chaque face porte un marqueur différent : la caméra du bras retrouve ainsi la position du cube et son
orientation. Les six faces sont dessinées en patron (une croix) ; cube_corners() donne la position des coins
de chaque marqueur dans le repère du cube, pour le patron plié tel qu'il est imprimé.
"""
import argparse
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

SIDE = 0.030    # côté du cube [m]
MARKER = 0.8    # côté d'un marqueur / côté du cube : il reste une marge blanche, nécessaire à la détection
DICTIONARY = cv2.aruco.DICT_4X4_50  # celui de la mire de fit_offsets.py, qui en utilise les numéros 0 à 16
FACES = {"+x": 20, "-x": 21, "+y": 22, "-y": 23, "+z": 24, "-z": 25}  # numéro du marqueur de chaque face

# Centre de chaque face sur le patron, en côtés de cube, depuis le centre de la face +z (u à droite, v en haut)
#          +y
#     -x   +z   +x   -z
#          -y
NET = {"+z": (0, 0), "+x": (1, 0), "-x": (-1, 0), "+y": (0, 1), "-y": (0, -1), "-z": (2, 0)}


def fold(face, u, v, side):
    """Point (u, v) du patron -> point du cube une fois le patron plié autour de lui (origine au centre du cube)."""
    h = side / 2
    return {"+z": (u, v, h), "+x": (h, v, 2 * h - u), "-x": (-h, v, 2 * h + u),
            "+y": (u, h, 2 * h - v), "-y": (u, -h, 2 * h + v), "-z": (4 * h - u, v, -h)}[face]


def net_corners(face, side, marker=MARKER):
    """Coins du marqueur d'une face sur le patron, dans l'ordre d'OpenCV (haut gauche, puis sens horaire)."""
    centre = np.array(NET[face]) * side
    return centre + np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]]) * marker * side / 2


def cube_corners(side=SIDE, marker=MARKER):
    """{numéro du marqueur: ses 4 coins dans le repère du cube}, dans l'ordre d'OpenCV."""
    return {FACES[face]: np.array([fold(face, u, v, side) for u, v in net_corners(face, side, marker)])
            for face in FACES}


def write_markers(path, side=SIDE):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mm = side * 1000
    page = np.array([210.0, 297.0])  # A4 en portrait [mm]
    copies = 2 if 6 * mm + 60 <= page[1] else 1  # un patron de rechange s'il tient sur la feuille
    if 4 * mm + 20 > page[0] or 3 * mm + 60 > page[1]:
        raise SystemExit("a %.0f mm cube does not fit on an A4 sheet" % mm)

    fig = plt.figure(figsize=page / 25.4)
    ax = fig.add_axes([0, 0, 1, 1])  # un axe sur toute la feuille, gradué en mm
    ax.set_xlim(0, page[0])
    ax.set_ylim(0, page[1])
    ax.axis("off")

    dictionary = cv2.aruco.getPredefinedDictionary(DICTIONARY)
    px = 100  # pixels par case du marqueur (6 cases de côté, bordure noire comprise)
    for copy in range(copies):
        # centre de la face +z : le patron dépasse de 1,5 côté à gauche et de 2,5 côtés à droite
        origin = np.array([page[0] / 2 - mm / 2, page[1] - 25 - 1.5 * mm - copy * (3 * mm + 15)])
        for face, number in FACES.items():
            centre = origin + np.array(NET[face]) * mm
            corners = origin + net_corners(face, mm)
            image = cv2.aruco.generateImageMarker(dictionary, number, 6 * px)
            ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="none", aspect="auto",
                      extent=[corners[3, 0], corners[1, 0], corners[3, 1], corners[1, 1]])
            # trait de coupe et nom de la face, en gris clair dans la marge
            ax.add_patch(plt.Rectangle(centre - mm / 2, mm, mm, fill=False, edgecolor="0.6", linewidth=0.3))
            ax.text(centre[0], centre[1] - mm / 2 + 0.3, "%s  n° %d" % (face, number), ha="center", va="bottom",
                    fontsize=3.5, color="0.6")

    # trait de 100 mm pour vérifier l'échelle de l'impression
    ax.plot([55, 155], [22, 22], color="black", linewidth=0.5)
    for x in (55, 155):
        ax.plot([x, x], [20.5, 23.5], color="black", linewidth=0.5)
    ax.text(105, 14, "Imprimer à 100 %% (taille réelle, sans ajustement à la page) : le trait ci-dessus doit mesurer "
            "100 mm.\nCube de %.0f mm, marqueurs de %.0f mm. Découper le patron d'une pièce et le plier autour du "
            "cube,\nou coller les faces une à une en gardant la même disposition et le même sens."
            % (mm, MARKER * mm), ha="center", va="center", fontsize=7)
    fig.savefig(path)
    print("wrote %s: print it at 100%%, then check the 100 mm line with a ruler" % path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Marqueurs ArUco à coller sur le cube du pick & place")
    parser.add_argument("--side", type=float, default=SIDE * 1000, help="côté du cube [mm]")
    parser.add_argument("--out", type=str, default=os.path.join(HERE, "cube_A4.pdf"))
    args = parser.parse_args()
    write_markers(args.out, args.side / 1000)
