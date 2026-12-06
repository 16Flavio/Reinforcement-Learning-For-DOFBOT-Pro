# Pick & place sur le vrai DOFBOT Pro

`pickplace_robot.py` fait tourner sur le vrai bras la politique entraînée dans MuJoCo (`src/PickPlace`).
**État : testé seulement en simulation** (`--dry-run`, environ 87 % de succès). Le premier essai sur le vrai bras
est à faire en suivant les étapes ci-dessous, une main près de l'alimentation.

## 1. Sur le PC : exporter la politique

    uv run python src/PickPlace/export_robot.py --model src/PickPlace/checkpoints/sac_pickplace_delicat_last.pt

Cela écrit `robot/pickplace_policy.npz`. À refaire après chaque entraînement ou changement de `env.py`.

## 2. Copier sur le robot

Quatre fichiers de code et la politique, en gardant les trois dossiers côte à côte :

    robot/pickplace_robot.py
    robot/pickplace_policy.npz
    calib/capture_robot.py
    calib/cube_markers.py
    sysid/record_robot.py

Le robot n'a besoin ni de PyTorch ni de MuJoCo : Python 3, numpy, OpenCV (module aruco) et Arm_Lib suffisent.

## 3. Préparer la table

- Cube de 30 mm avec ses six marqueurs (`calib/cube_A4.pdf`), posé à plat devant le bras, du côté court du plateau.
- Zone où le cube peut être : de 12 à 25 cm devant l'axe du socle, jusqu'à 20 cm à gauche ou à droite, et à
  moins de 26 cm du socle. Le point de dépôt est tiré dans la même zone, à 10 cm au moins du cube.
- Rien d'autre sur la table dans un rayon de 35 cm. Socle tenu ou lesté.
- Arrêter l'application d'usine (`arm-stop`) et lancer la caméra dans un autre terminal :
  `roslaunch orbbec_camera dabai_dcw2.launch`

## 4. Premier essai, dans cet ordre

1. **Regarder sans saisir** : `python3 pickplace_robot.py --look`
   Le bras passe par ses poses de recherche (six au plus) et affiche où il voit le cube.
   À vérifier : la position affichée correspond à la règle (x vers la droite, y vers l'avant, en mètres depuis
   l'axe du socle), et la hauteur de table affichée est proche de 18 mm.
   Attention aux trois dernières poses : le servo 3 y est à 0°, en butée, et la pince passe à 4 cm de la table.
2. **Un pick & place** : `python3 pickplace_robot.py --tries 1`
   Ou vers un point choisi : `python3 pickplace_robot.py --tries 1 --target 0.08 0.20`
3. **Avec deuxième essai** (par défaut) : `python3 pickplace_robot.py`

`Ctrl+C` arrête à tout moment : le bras retourne à la verticale.

## Ce qui protège le bras

- Les consignes restent dans les limites des servos et des articulations du modèle.
- Une consigne qui enverrait le bout de la pince à moins de 3 mm au-dessus de la table est remontée (`--floor-margin`).
- Quand la pince est bloquée (sur le cube ou autre chose) depuis trois décisions (0,6 s), son servo ne reçoit plus que
  l'angle où elle est plus 3° de serrage, jusqu'à ce que la politique la rouvre : il ne force pas en continu.
- Le servo 6 ne reçoit jamais plus de 140° (`--grip-cap`, et `--cube-grip` une fois le blocage détecté), deux
  degrés de plus que l'angle mesuré à la main où le cube est tenu assez fort pour être soulevé. Ne pas mettre cette
  limite dans `LIMITS` : le script ne saurait plus que la pince tient le cube, et la rouvrirait.
- Chaque consigne est étalée sur les 200 ms de la décision (`--move-ms`) et le bras exécute la moyenne de l'action
  et de la précédente, pour des mouvements sans à-coups.
- Si un servo reste à plus de 20° de sa consigne pendant 0,8 s, l'essai s'arrête (« arm blocked »).
- Après l'essai, la pince s'ouvre, monte de 6 cm à la verticale, puis le bras retourne regarder le cube.

Rien ne détecte un obstacle posé sur la table ni une main : la zone doit être libre.

## Journal

Chaque essai écrit dans `robot/runs/` :

- `<date>_tryN.csv` : une ligne par décision (angles lus, consignes, action, cube estimé, marqueurs vus, états) ;
- `<date>_tryN.json` : le bilan (cube soulevé, fini, distance finale mesurée, durée d'une décision) ;
- `<date>_tryN/` : l'image du départ, une image toutes les 5 décisions, l'image finale.

Si le bras ne fait pas ce qu'on attend, ce sont ces fichiers qu'il faut regarder. Une durée par décision nettement
au-dessus de 200 ms (`period` dans le bilan) veut dire que le bus ou la caméra ne suivent pas le rythme de
l'entraînement.

## Sans robot

    uv run python robot/pickplace_robot.py --dry-run --episodes 50

Options de `--dry-run` : `--pixel-noise`, `--joint-error`, `--table-shift`, `--always-seen`, `--coverage`.
