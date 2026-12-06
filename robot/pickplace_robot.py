"""Fait tourner la politique du pick & place (entraînée dans MuJoCo) sur le vrai DOFBOT Pro.

Sur le robot, il faut les dossiers robot/, calib/ et sysid/ côte à côte, Python 3 avec Arm_Lib, numpy et OpenCV
(module aruco). Ni PyTorch ni MuJoCo : la politique et la géométrie du bras sont dans pickplace_policy.npz,
écrit sur le PC par src/PickPlace/export_robot.py. Le pilote de la caméra doit tourner dans un autre terminal :
    roslaunch orbbec_camera dabai_dcw2.launch
puis :
    python3 pickplace_robot.py --look             # va à la pose de départ, cherche le cube, l'affiche et revient
    python3 pickplace_robot.py                    # un pick & place vers un point tiré au hasard sur la table
    python3 pickplace_robot.py --target 0.08 0.20 # point de dépôt choisi [m] : x vers la droite, y vers l'avant
    python3 pickplace_robot.py --tries 1          # un seul essai (par défaut 2 : il recommence si le cube n'est pas sur la cible)
Chaque essai sur le vrai bras laisse un journal dans runs/ (angles, consignes, cube estimé, images) : voir README.md.
Sur le PC, sans robot (bras et caméra simulés par MuJoCo) :
    uv run python robot/pickplace_robot.py --dry-run --episodes 50

Ce que fait le script, dix fois par seconde, comme env.py dans la simulation :
    1. relit les six servos ;
    2. cherche les marqueurs du cube (calib/cube_markers.py) dans l'image, et en déduit où est le cube ;
    3. construit la même observation que env.py, la donne à la politique ;
    4. envoie aux servos les consignes augmentées de l'action.
La caméra ne voit plus le cube dès que la pince en est à moins de 4 cm environ, et pas du tout quand il est
entre les doigts : pendant ce temps le script garde la dernière position vue, puis suppose que le cube suit la
pince tant qu'elle le serre (voir Cube).
"""
import argparse
import json
import os
import signal
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sysid"))
sys.path.insert(0, os.path.join(HERE, "..", "calib"))
import capture_robot as cr  # noqa: E402
import cube_markers as cm   # noqa: E402
import record_robot as rr   # noqa: E402

DEG = np.pi / 180
# servo : (angle du servo au zéro de l'articulation [deg], gain), avec q [rad] = gain * (deg - zéro) * DEG.
# Servos 1 à 4 : mesurés avec la caméra (calib/data/offsets.csv). Servo 5 : valeurs théoriques.
# Pince : 30° (ouverte) -> 0 et 180° (fermée) -> -pi/2, comme dans sysid/fit_xml.py.
SERVOS = np.array([(90.00, 0.9776), (90.17, 1.0103), (89.15, 0.9839), (91.87, 1.0104), (90.0, 1.0), (30.0, -0.6)])
LIMITS = np.array([(0, 180), (0, 180), (0, 180), (0, 180), (0, 270), (30, 180)], dtype=float)  # consignes acceptées [deg]

# Calibration publiée par le pilote de la caméra (calib/data/intrinsics.json), utilisée si le pilote ne la donne pas
INTRINSICS = {"K": [482.08203125, 0.0, 322.5279541015625, 0.0, 482.27789306640625, 240.06964111328125, 0.0, 0.0, 1.0],
              "D": [-0.020782265812158585, 0.0031796202529221773, -3.553408896550536e-05, -0.00014007378194946796, 0.0]}
IMAGE = (640, 480)

# Durée [ms] donnée aux servos pour atteindre chaque consigne : celle d'une décision, pour qu'ils avancent sans
# s'arrêter d'une consigne à la suivante. Plus courte, le vrai bras bondit puis attend, cinq fois par seconde
MOVE_MS = 200
RETREAT = 0.06        # après l'épisode, la pince monte d'autant [m] à la verticale avant tout autre mouvement
MIN_TARGET = 0.10     # distance minimale [m] entre le cube et un point de dépôt tiré au hasard
# Le bout de la pince (grip_site, entre les doigts) ne descend pas plus bas que la table + FLOOR_MARGIN [m] : une
# consigne plus basse est remontée. La politique pose les doigts sur la table pour saisir, et sur le vrai bras
# elle y appuyait franchement avec l'ancienne marge de -5 mm
FLOOR_MARGIN = 0.003
# Un servo du bras resté à plus de BLOCKED [rad] de sa consigne pendant BLOCKED_STEPS décisions de suite : le bras
# force contre quelque chose, on arrête l'essai (dans la simulation l'écart ne dépasse pas la moitié de ce seuil)
BLOCKED, BLOCKED_STEPS = 0.35, 8
# Pince du vrai bras sur le cube de 30 mm, mesuré à la main en fermant degré par degré (consigne du servo 6) : 136°
# les embouts touchent le cube, 137° il est tenu tout juste, 138° assez fort pour être soulevé. Quand la pince se
# bloque sur le cube, son servo ne reçoit plus que CUBE_GRIP ; lue entre CUBE_WINDOW, elle est sur le cube (en
# forçant, elle a été relue jusqu'à 145°). Pour un autre objet : --cube-grip 0, et seule la règle générale s'applique
CUBE_GRIP, CUBE_WINDOW = 140.0, (132.0, 150.0)
# Plafond de ce qui est envoyé au servo 6 [deg] : jamais plus, pour qu'il ne force pas sur le cube (relu 135 à 139°).
# Il porte sur la consigne ENVOYÉE, pas sur celle de la politique ni sur LIMITS : la politique continue de demander
# "fermée à fond", et c'est l'écart entre sa demande et la pince arrêtée qui dit au script qu'elle tient quelque
# chose. Avec LIMITS à 140°, cet écart disparaît et le script, croyant la pince vide, rouvre : le cube est lâché.
# Avec ce plafond, une pince fermée sur du vide s'arrête au même angle qu'une pince sur le cube : c'est la caméra
# qui tranche, en revoyant le cube à plus de LOST m de la pince. 0 = pas de plafond (autre objet)
GRIP_CAP, LOST = 140.0, 0.05
LOG_IMAGES = 5        # une image gardée toutes les LOG_IMAGES décisions dans le journal
MAX_REPROJECTION = 4.0  # erreur [px] au-delà de laquelle une pose du cube est rejetée
MIN_MARKER = 14       # côté minimal [px] d'un marqueur pour qu'on s'y fie


def to_rad(deg):
    return SERVOS[:, 1] * (np.asarray(deg, dtype=float) - SERVOS[:, 0]) * DEG


def to_deg(rad):
    return SERVOS[:, 0] + np.asarray(rad, dtype=float) / (SERVOS[:, 1] * DEG)


def rigid(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def inverse(T):
    R = T[:3, :3].T
    return rigid(R, -R @ T[:3, 3])


class Policy:
    """L'acteur de SAC en numpy : deux couches ReLU puis tanh de la moyenne (action déterministe)."""

    def __init__(self, f):
        self.layers = [(f["w1"], f["b1"]), (f["w2"], f["b2"])]
        self.out = (f["w3"], f["b3"])

    def __call__(self, obs):
        x = np.asarray(obs, dtype=np.float32)
        for w, b in self.layers:
            x = np.maximum(w @ x + b, 0)
        return np.tanh(self.out[0] @ x + self.out[1])


class Kinematics:
    """Où sont la caméra et le bout de la pince pour des angles d'articulations donnés (chaîne du modèle MuJoCo)."""

    def __init__(self, f):
        self.pos, self.rot, self.axis, self.grip = f["chain_pos"], f["chain_rot"], f["chain_axis"], f["grip"]
        self.mount = f["camera"]  # pose du repère image dans Arm4_Link (CAMERA_POSE de env.py)

    def frames(self, q):
        """Poses (4x4) de la caméra et de Arm5_Link (le corps de la pince) dans le repère du socle, et bout de la pince."""
        R, t = np.eye(3), np.zeros(3)
        for i in range(5):
            t = t + R @ self.pos[i]
            R = R @ self.rot[i] @ cv2.Rodrigues(self.axis[i] * q[i])[0]
            if i == 3:
                camera = rigid(R, t) @ self.mount
        return camera, rigid(R, t), t + R @ self.grip


def detect(image):
    """{numéro: 4 coins [px]} des marqueurs du cube visibles dans l'image."""
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(cm.DICTIONARY)
    if hasattr(aruco, "ArucoDetector"):
        parameters = aruco.DetectorParameters()
        parameters.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
        corners, ids, _ = aruco.ArucoDetector(dictionary, parameters).detectMarkers(image)
    else:  # OpenCV antérieur à 4.7
        parameters = aruco.DetectorParameters_create()
        parameters.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
        corners, ids, _ = aruco.detectMarkers(image, dictionary, parameters=parameters)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners) if int(i) in cm.FACES.values()}


class Cube:
    """Position et orientation du cube dans le repère du socle, tenues à jour d'une image à l'autre.

    - Marqueurs visibles : la pose vient de l'image (solvePnP) et de la pose de la caméra.
    - Cube caché et pince qui le serre : il suit la pince, à la place qu'il y avait quand on l'a perdu de vue.
    - Cube caché et pince qui ne le serre pas : il reste où on l'a vu la dernière fois.
    """

    def __init__(self, K, D, side):
        self.K, self.D = np.asarray(K, dtype=float).reshape(3, 3), np.asarray(D, dtype=float)
        self.corners = cm.cube_corners(side)
        self.half = side / 2
        self.pose = None       # pose (4x4) du cube dans le repère du socle
        self.in_hand = None    # pose du cube dans Arm5_Link pendant qu'il est serré
        self.seen = False      # le cube était visible dans la dernière image
        self.held = False

    def _candidates(self, marks):
        """Poses possibles du cube dans le repère de la caméra, avec leur erreur de reprojection [px]."""
        ids = [i for i in marks if i in self.corners
               and min(np.linalg.norm(marks[i] - np.roll(marks[i], 1, axis=0), axis=1)) >= MIN_MARKER]
        if not ids:
            return []
        obj = np.concatenate([self.corners[i] for i in ids]).astype(np.float64)
        img = np.concatenate([marks[i] for i in ids]).astype(np.float64)
        # Un seul marqueur est plat : deux poses l'expliquent presque aussi bien, IPPE renvoie les deux
        flags = cv2.SOLVEPNP_IPPE if len(ids) == 1 else cv2.SOLVEPNP_ITERATIVE
        try:
            _, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, img, self.K, self.D, flags=flags)
        except cv2.error:
            return []
        out = []
        for rvec, tvec in zip(rvecs, tvecs):
            projected = cv2.projectPoints(obj, rvec, tvec, self.K, self.D)[0].reshape(-1, 2)
            error = float(np.sqrt(np.mean(np.sum((projected - img) ** 2, axis=1))))
            if error <= MAX_REPROJECTION and tvec[2] > 0:
                out.append((error, rigid(cv2.Rodrigues(rvec)[0], np.ravel(tvec))))
        return out

    def _measure(self, marks, camera, expected):
        candidates = [(error, camera @ T) for error, T in self._candidates(marks)]
        if not candidates:
            return None
        best = min(error for error, _ in candidates)
        candidates = [T for error, T in candidates if error <= 2 * best + 0.3]

        def cost(T):
            if expected is not None:  # la pose la plus proche de celle qu'on attend
                return -np.trace(expected[:3, :3].T @ T[:3, :3])
            return -np.abs(T[2, :3]).max()  # première image : un cube posé à plat
        return min(candidates, key=cost)

    def update(self, marks, camera, arm5, holding, table_z=None, grip_point=None):
        expected = arm5 @ self.in_hand if (holding and self.in_hand is not None) else self.pose
        measured = self._measure(marks, camera, expected)
        self.seen = measured is not None
        if self.seen:
            self.pose = measured
        elif self.pose is not None:
            if holding and self.in_hand is not None:
                self.pose = arm5 @ self.in_hand
            elif self.held and not holding and table_z is not None:
                self.pose[2, 3] = table_z + self.half  # lâché sans être vu : il est retombé sur la table
        if holding and self.pose is not None and (self.seen or self.in_hand is None):
            if not self.seen:
                # Saisi sans être vu : la dernière position vue date d'avant que les doigts le poussent. Il est
                # maintenant entre les doigts, au bout de la pince et aligné avec elle
                self.pose = arm5 @ rigid(np.eye(3), grip_point)
            self.in_hand = inverse(arm5) @ self.pose
        if not holding:
            self.in_hand = None
        self.held = holding

    @property
    def position(self):
        return self.pose[:3, 3]

    def yaw(self):
        """[cos(4a), sin(4a)] comme env._cube_yaw : a = angle de l'axe le plus horizontal du cube."""
        R = self.pose[:3, :3]
        axis = R[:, np.argmin(np.abs(R[2]))]
        angle = np.arctan2(axis[1], axis[0])
        return [np.cos(4 * angle), np.sin(4 * angle)]


class RealRobot:
    """Le vrai bras (Arm_Lib) et sa caméra (ROS)."""

    def __init__(self, topic):
        self.camera = cr.RosCamera(topic)
        image = self.camera.frame()  # s'arrête ici, avant tout mouvement, s'il n'y a pas d'image
        print("camera: %dx%d image" % image.shape[1::-1])
        info = self.camera.intrinsics() or INTRINSICS
        self.K, self.D = info["K"], info["D"]
        self.arm = rr.Arm()
        rr.check_bus(self.arm)
        self.fine = cr.fine_works(self.arm)
        print("fine readings: %s" % ("on" if self.fine else "OFF (whole degrees)"))
        self.last, self.image, self.move_ms = None, image, MOVE_MS
        self.cube_grip, self.grip_cap = CUBE_GRIP, GRIP_CAP  # [deg], 0 pour ne pas les utiliser

    def read(self):
        """Angles des six servos [deg]. Une lecture ratée est remplacée par la précédente."""
        rr.check_stop()
        degs = [(cr.fine_read(self.arm, sid) if self.fine else None) or self.arm.read(sid) for sid in range(1, 7)]
        if self.last is not None:
            degs = [d if d is not None else last for d, last in zip(degs, self.last)]
        if None in degs:
            sys.exit("A servo does not answer: check the power supply, and that the factory app is stopped (arm-stop).")
        self.last = degs
        return np.array(degs, dtype=float)

    def write(self, degs):
        rr.check_stop()
        self.arm.write_all([float(d) for d in degs], self.move_ms)

    def goto(self, degs):
        """Grand déplacement, lent."""
        rr.goto(self.arm, [float(d) for d in degs])

    def markers(self):
        self.image = self.camera.frame(skip=0)  # gardée pour le journal
        return detect(self.image)

    def wait(self, until):
        time.sleep(max(0.0, until - time.perf_counter()))


class SimRobot:
    """--dry-run : le bras et le cube de env.py à la place du vrai bras, et une caméra qui calcule où les
    marqueurs du cube apparaîtraient dans l'image (faces tournées vers la caméra, dans le champ, non cachées).

    Défauts du vrai bras qu'on peut ajouter : bruit sur les coins des marqueurs, décalage constant des
    articulations que les servos ne voient pas, table plus haute que le sol du modèle."""

    def __init__(self, pixel_noise=0.0, joint_error=0.0, table_shift=0.0, seed=0, always_seen=False):
        self.always_seen = always_seen
        import mujoco
        sys.path.insert(0, os.path.join(HERE, "..", "src", "PickPlace"))
        from env import PickPlaceEnv
        self.mujoco, self.env = mujoco, PickPlaceEnv(camera=False)  # la simulation seule : les défauts sont ajoutés ici
        self.model, self.data = self.env.model, self.env.data
        import env
        self.K, self.D = env.CAMERA_K, [0.0] * 5
        self.delay = env.REAL_DELAY
        self.pixel_noise, self.joint_error = pixel_noise, joint_error
        self.rng = np.random.default_rng(seed)
        # Les marqueurs de la feuille imprimée, avec leurs numéros, à la place de ceux de env.py
        self.env._marker_corners = cm.cube_corners(2 * float(self.model.geom_size[self.env._cube_geom][0]))
        self.env.stepModel = env.REAL_STEPS  # le rythme du vrai bras : décisions de 200 ms, servos en retard
        self.env._floor_z += table_shift  # table et cube plus hauts, comme sur le vrai bras
        self.env.cubeRestZ += table_shift
        self.env.reset(seed=seed)

    def reset(self, start):
        """Nouvel épisode : cube et cible de env.reset(), bras dans la pose de départ."""
        env = self.env
        env.reset()
        q = to_rad(start)
        self.offset = np.append(self.rng.normal(0, self.joint_error * DEG, 4), [0, 0])
        self.data.qpos[:6] = q + self.offset
        self.data.ctrl[:6] = q + self.offset
        self.mujoco.mj_forward(self.model, self.data)
        env._reset_command()
        env._delay = self.rng.uniform(*self.delay)
        self.lifted = self.success = self.collision = False
        self.count = 0

    def read(self):
        degs = to_deg(self.data.qpos[:6] - self.offset)
        return np.round(degs * 12) / 12  # un pas de servo vaut 1/12 de degré

    def write(self, degs, steps=None):
        env = self.env
        normal, env.stepModel = env.stepModel, steps or env.stepModel
        env._advance(to_rad(degs) + self.offset)
        env.stepModel = normal
        # La vérité de la simulation, avec les règles de env.step()
        info = env._get_info()
        if info["grasped"] and info["lifted"]:
            self.lifted = True
        self.count = self.count + 1 if (self.lifted and info["on_target"] and info["released"]) else 0
        self.success = self.success or self.count >= env.successSteps
        self.collision = self.collision or env._arm_collision()

    def goto(self, degs):
        self.write(degs, steps=1000)

    def placed(self):
        """Le cube a été soulevé par la pince, puis laissé sur la cible sans qu'un doigt le touche."""
        info = self.env._get_info()
        return bool(self.lifted and info["on_target"] and info["released"])

    def markers(self):
        if not self.always_seen:
            marks = self.env._visible_markers()
        else:  # tous les marqueurs, même cachés ou hors de l'image
            import env
            camera = self.env._frames(self.data)[0]
            cube = self.env._pose(self.data, "cube")
            marks = {}
            for number, corners in self.env._marker_corners.items():
                local = (corners @ cube[:3, :3].T + cube[:3, 3] - camera[:3, 3]) @ camera[:3, :3]
                if local[:, 2].min() > 0.03:
                    marks[number] = (local @ env.CAMERA_K.T)[:, :2] / local[:, 2:]
        return {number: pixels + self.rng.normal(0, self.pixel_noise, pixels.shape) for number, pixels in marks.items()}

    def wait(self, until):
        pass


def sample_target(f, cube_xy, rng):
    """Point de dépôt tiré au hasard dans la zone de l'entraînement, à plus de MIN_TARGET du cube."""
    while True:
        xy = np.array([rng.uniform(*f["spawn_x"]), rng.uniform(*f["spawn_y"])])
        if np.hypot(*xy) <= f["spawn_radius"] and np.linalg.norm(xy - cube_xy) >= MIN_TARGET:
            return xy


def raised(kin, command, height):
    """Consignes [rad] qui montent le bout de la pince de `height` à la verticale, avec les servos 2 à 4."""
    q = np.array(command, dtype=float)
    steps = int(np.ceil(height / 0.01))  # par pas d'un centimètre au plus : le calcul n'est juste que pour un petit mouvement
    for _ in range(steps):
        here = kin.frames(q)[2]
        J = np.zeros((3, 3))  # déplacement du bout de la pince par radian de chaque servo
        for k in range(3):
            moved = q.copy()
            moved[1 + k] += 1e-4
            J[:, k] = (kin.frames(moved)[2] - here) / 1e-4
        step = np.linalg.solve(J.T @ J + 1e-4 * np.eye(3), J.T @ np.array([0, 0, height / steps]))
        q[1:4] += np.clip(step, -0.1, 0.1)
    return q


def look_poses(f):
    """Poses [deg] d'où la caméra regarde la table (LOOK_POSES de env.py), pince ouverte. Les trois premières voient
    le cube dans 83 % des départs de l'entraînement ; les trois suivantes, caméra presque à la verticale, couvrent
    la bande juste devant le socle (y < 0,17 m), ce qui monte à plus de 99 %."""
    return [np.round(to_deg(np.concatenate([q, [0, 0]]))).tolist() for q in f["look"]]


def find_cube(robot, kin, cube, poses, show=True):
    """Passe par les poses jusqu'à voir le cube. Renvoie la consigne de la pose où il a été vu, ou None."""
    for pose in poses:
        robot.goto(pose)
        for _ in range(5):
            camera, arm5, _ = kin.frames(to_rad(robot.read()))
            marks = robot.markers()
            cube.update(marks, camera, arm5, False)
            if cube.seen:
                if show:
                    print("cube seen from %s: markers %s, at x %+.3f y %+.3f z %+.3f m"
                          % (pose[:4], sorted(marks), *cube.position))
                return pose
    return None


def episode(robot, f, policy, kin, target_xy=None, rng=None, show=True):
    """Un pick & place. Renvoie un bilan (dict), ou None si le cube n'a pas été trouvé."""
    side = 2 * float(f["cube_half"])
    cube = Cube(robot.K, robot.D, side)
    start = find_cube(robot, kin, cube, look_poses(f), show)
    if start is None:
        print("cube not found: put it in front of the arm, markers clean and flat")
        return None

    # La table du vrai bras n'est pas à la hauteur du sol du modèle : on mesure la sienne sous le cube, et la
    # politique reçoit des hauteurs décalées, où le cube au repos est à la même hauteur que dans la simulation
    table_z = cube.position[2] - side / 2
    shift = np.array([0, 0, table_z - float(f["floor_z"])])
    if target_xy is None:
        target_xy = sample_target(f, cube.position[:2], rng)
    target = np.append(target_xy, float(f["cube_rest_z"]))
    radius = np.hypot(*cube.position[:2])
    if show:
        print("table %.0f mm above the model's floor; target at x %+.3f y %+.3f m (%.0f cm from the cube)"
              % (shift[2] * 1000, target[0], target[1], 100 * np.linalg.norm(target[:2] - cube.position[:2])))
        if not (f["spawn_y"][0] - 0.01 <= cube.position[1] <= f["spawn_y"][1] + 0.01 and abs(cube.position[0]) <= f["spawn_x"][1] + 0.01
                and radius <= f["spawn_radius"] + 0.01):
            print("warning: the cube is outside the zone used for training (x within %.2f, y from %.2f to %.2f, "
                  "at most %.2f m from the base)" % (f["spawn_x"][1], f["spawn_y"][0], f["spawn_y"][1], f["spawn_radius"]))

    low, high = f["joint_range"][:, 0], f["joint_range"][:, 1]
    low, high = np.maximum(low, np.minimum(to_rad(LIMITS[:, 0]), to_rad(LIMITS[:, 1]))), \
        np.minimum(high, np.maximum(to_rad(LIMITS[:, 0]), to_rad(LIMITS[:, 1])))
    command = to_rad(start)  # consignes des six servos [rad], que chaque action augmente (data.ctrl dans env.py)
    period = float(f["step_seconds"])
    lifted, count, done, holding, seen, periods = False, 0, False, False, 0, []
    grasp_angle = 0.0
    grip_limit, grip_still, grip_last = None, 0, None  # protection du servo de la pince (env._grip_governor)
    empty = False  # la pince s'est refermée sans le cube (vu ailleurs par la caméra)
    unseen, missed, applied = 0, False, np.zeros(6)
    stuck, trace, images = 0, [], {}
    if getattr(robot, "image", None) is not None:
        images["start"] = robot.image  # l'image où le cube a été trouvé
    tick = time.perf_counter()

    for decision in range(int(f["max_decisions"])):
        q = to_rad(robot.read())
        marks = robot.markers()
        camera, arm5, grip = kin.frames(q)
        cap = getattr(robot, "grip_cap", 0)
        # La pince serre-t-elle le cube ? Mêmes règles que env._update_estimate : bloquée (voir plus bas) avec le cube
        # près de son bout ; lâché quand elle s'est rouverte de release
        if not holding:
            if grip_limit is not None and not empty and np.linalg.norm(cube.position - grip) < float(f["near"]):
                holding, grasp_angle = True, q[5]
        elif q[5] > grasp_angle + float(f["release"]):
            holding = False
        cube.update(marks, camera, arm5, holding, table_z, kin.grip)
        seen += cube.seen
        # Plafond : la pince s'est arrêtée comme sur le cube, mais la caméra le voit ailleurs. Elle est vide, et le
        # reste tant que la politique ne l'a pas rouverte
        if cap and holding and cube.seen and np.linalg.norm(cube.position - grip) > LOST:
            holding, empty = False, True
            cube.update(marks, camera, arm5, holding, table_z, kin.grip)
        if grip_limit is None:
            empty = False
        # Depuis quand le cube n'a plus été vu, et la pince s'est-elle refermée à vide là où on le croyait ?
        unseen = 0 if cube.seen else unseen + 1
        if cube.seen or holding:
            missed = False
        elif (q[5] < float(f["empty_angle"]) or empty) and np.linalg.norm(cube.position - grip) < float(f["near"]):
            missed = True

        cube_pos, grip_pos = cube.position - shift, grip - shift  # hauteurs de la simulation
        if holding and cube_pos[2] >= float(f["cube_rest_z"]) + float(f["lift_height"]):
            lifted = True
        on_target = np.linalg.norm(target - cube_pos) <= float(f["success_dist"])
        count = count + 1 if (lifted and on_target and not holding) else 0
        if count >= int(f["success_steps"]):
            done = True
            break

        # Garde-fou : le bras n'arrive pas à suivre ses consignes, il force contre la table, le cube ou lui-même
        stuck = stuck + 1 if np.abs(q[:5] - command[:5]).max() > BLOCKED else 0
        if stuck >= BLOCKED_STEPS:
            print("arm blocked: servo %d is %.0f deg away from its command, attempt stopped"
                  % (1 + np.abs(q[:5] - command[:5]).argmax(), np.abs(q[:5] - command[:5]).max() / DEG))
            break

        # La même observation que env._get_camera_obs()
        obs = np.concatenate([q[:5], [q[5], command[5]], target, cube_pos, cube.yaw(),
                              10 * (cube_pos - grip_pos), 10 * (target - cube_pos), [float(lifted), float(cube.seen),
                               min(unseen, float(f["unseen_scale"])) / float(f["unseen_scale"]), float(missed)], applied])  # action exécutée avant
        action = policy(obs)

        # La même commande que env.step() : le bras exécute la moyenne de l'action et de ce qu'il exécutait déjà
        applied = np.append(float(f["smooth"]) * applied[:5] + (1 - float(f["smooth"])) * action[:5], action[5])
        new = command.copy()
        new[:5] = command[:5] + applied[:5] * float(f["max_angle"])
        new[5] = command[5] + applied[5] * float(f["max_gripper"])
        new = np.clip(new, low, high)
        # Garde-fou : une consigne qui enverrait le bout de la pince sous la table est remontée à la verticale
        depth = table_z + FLOOR_MARGIN - kin.frames(new)[2][2]
        if depth > 0:
            new = np.clip(raised(kin, new, depth), low, high)
        # Protection du servo de la pince, comme env._grip_governor : la politique pousse sa consigne jusqu'à "fermée à
        # fond" et le vrai servo forcerait en continu sur le cube. Quand la pince n'a pas avancé pendant trois décisions
        # alors que sa consigne la devance, le servo ne reçoit plus que "l'angle où elle est + un peu de serrage",
        # jusqu'à ce que la politique la rouvre. La politique, elle, garde sa propre consigne
        if grip_limit is None:
            stuck_grip = grip_last is not None and abs(q[5] - grip_last) < float(f["grip_still"])
            grip_still = grip_still + 1 if (q[5] - new[5] > float(f["grip_lead"]) and stuck_grip) else 0
            # Vrai bras : une pince arrêtée à l'angle du cube est sur le cube. Deux décisions suffisent alors (le
            # retard des servos ne peut la retenir qu'à l'angle d'où elle part), et on connaît le serrage qu'il faut
            on_cube = bool(getattr(robot, "cube_grip", 0)) and CUBE_WINDOW[0] <= to_deg(q)[5] <= CUBE_WINDOW[1]
            if grip_still >= (2 if on_cube else 3):
                grip_limit = q[5] - float(f["grip_margin"])
                if on_cube:
                    grip_limit = SERVOS[5, 1] * (robot.cube_grip - SERVOS[5, 0]) * DEG
        elif new[5] >= q[5]:
            grip_limit, grip_still = None, 0
        grip_last = q[5]
        sent = new.copy()
        if grip_limit is not None:
            sent[5] = max(sent[5], grip_limit)
        if cap:
            sent[5] = max(sent[5], SERVOS[5, 1] * (cap - SERVOS[5, 0]) * DEG)
        # Journal : tout ce qu'il faut pour rejouer la décision (temps, angles lus, consignes de la politique avant
        # l'action, consignes envoyées aux servos, action, cube estimé, marqueurs vus, états)
        trace.append(np.concatenate([[time.perf_counter()], q, command, sent, action, cube.position, cube.yaw(),
                                     [len(marks), cube.seen, holding, lifted, unseen, missed, depth > 0]]))
        if decision % LOG_IMAGES == 0 and getattr(robot, "image", None) is not None:
            images["%03d" % decision] = robot.image
        command = new
        robot.write(np.clip(to_deg(sent), LIMITS[:, 0], LIMITS[:, 1]))

        tick += period
        robot.wait(tick)
        now = time.perf_counter()
        periods.append(now)
        tick = max(tick, now - period)  # si un tour a débordé, on ne cherche pas à rattraper le retard
        if show and decision % 10 == 0:
            print("  decision %3d: cube %s at %+.3f %+.3f %+.3f, %4.1f cm from the gripper, %4.1f cm from the target%s%s"
                  % (decision, "seen  " if cube.seen else "hidden", *cube.position, 100 * np.linalg.norm(cube_pos - grip_pos),
                     100 * np.linalg.norm(target - cube_pos), ", held" if holding else "", ", lifted" if lifted else ""))

    result = {"done": done, "lifted": lifted, "decisions": decision + 1, "seen": seen / (decision + 1),
              "target": target + shift, "blocked": bool(stuck >= BLOCKED_STEPS), "table_z": table_z, "start": np.array(start),
              "trace": np.array(trace), "images": images,
              "period": float(np.mean(np.diff(periods))) if len(periods) > 1 and not hasattr(robot, "env") else period}
    if hasattr(robot, "placed"):
        result["placed"] = robot.placed()  # --dry-run : la vérité de la simulation à cet instant
    # On remonte regarder où est vraiment le cube : la pince s'ouvre en grand sur place si elle a lâché le cube,
    # monte à la verticale pour que les doigts ne l'emportent pas, puis le bras retourne d'où il l'avait vu
    if not holding:
        command[5] = high[5]
        robot.goto(np.clip(to_deg(command), LIMITS[:, 0], LIMITS[:, 1]))
    command = np.clip(raised(kin, command, RETREAT), low, high)
    robot.goto(np.clip(to_deg(command), LIMITS[:, 0], LIMITS[:, 1]))
    robot.goto(np.append(start[:5], to_deg(command)[5]))
    check = Cube(robot.K, robot.D, side)
    if find_cube(robot, kin, check, look_poses(f), show=False) is not None:
        result["final"] = float(np.linalg.norm(check.position[:2] - target[:2]))
        result["final_position"] = check.position.copy()
        if getattr(robot, "image", None) is not None:
            images["final"] = robot.image
        result["final_height"] = float(check.position[2] - side / 2 - table_z)
    if show:
        print("%s after %d decisions (%.0f ms each); cube lifted: %s; cube visible in %.0f %% of the images"
              % ("policy finished" if done else "time out", result["decisions"], 1000 * result["period"],
                 "yes" if lifted else "no", 100 * result["seen"]))
        if "final" in result:
            print("seen from above afterwards: the cube is %.1f cm from the target" % (100 * result["final"]))
        else:
            print("the cube was not found afterwards")
    return result


TRACE = ("time", "read1", "read2", "read3", "read4", "read5", "read6", "command1", "command2", "command3", "command4",
         "command5", "command6", "sent1", "sent2", "sent3", "sent4", "sent5", "sent6", "action1", "action2", "action3",
         "action4", "action5", "action6", "cube_x", "cube_y", "cube_z", "cube_cos4", "cube_sin4", "markers", "seen",
         "holding", "lifted", "unseen", "missed", "table_guard")


def save_log(folder, name, result):
    """Journal d'un essai : name.csv (une ligne par décision, angles en radians du modèle), name.json (le bilan) et
    les images gardées dans name/. À me renvoyer si le bras ne fait pas ce qu'on attend."""
    os.makedirs(os.path.join(folder, name), exist_ok=True)
    np.savetxt(os.path.join(folder, name + ".csv"), result["trace"].reshape(-1, len(TRACE)), delimiter=",",
               header=",".join(TRACE), comments="", fmt="%.5f")
    summary = {key: (value.tolist() if isinstance(value, np.ndarray) else value) for key, value in result.items()
               if key not in ("trace", "images")}
    with open(os.path.join(folder, name + ".json"), "w") as out:
        json.dump(summary, out, indent=1, default=lambda value: value.item())  # nombres et booléens de numpy
    for key, image in result["images"].items():
        cv2.imwrite(os.path.join(folder, name, key + ".jpg"), image)
    print("log written in %s" % os.path.join(folder, name + ".csv"))


def attempts(robot, f, policy, kin, target_xy=None, rng=None, show=True, tries=2, log=None):
    """Jusqu'à `tries` pick & place vers le même point : après chacun, le bras est remonté regarder où est le cube,
    et recommence s'il ne le voit pas sur la cible. Renvoie les bilans des essais faits."""
    results = []
    for attempt in range(tries):
        result = episode(robot, f, policy, kin, target_xy, rng, show)
        if result is None:
            break
        results.append(result)
        if log:
            save_log(log, "%s_try%d" % (time.strftime("%Y%m%d_%H%M%S"), attempt + 1), result)
        if result["blocked"]:
            break
        target_xy = result["target"][:2]
        # 3 mm de plus que dans la simulation : la précision de la caméra
        if result.get("final", np.inf) <= float(f["success_dist"]) + 0.003:
            break
        if show and attempt + 1 < tries:
            print("the cube is not on the target: attempt %d" % (attempt + 2))
    return results


def coverage(f, kin):
    """--dry-run --coverage : part de la zone d'entraînement d'où le dessus du cube est visible, pour chaque pose."""
    xs, ys = np.meshgrid(np.linspace(f["spawn_x"][0], f["spawn_x"][1], 41), np.linspace(f["spawn_y"][0], f["spawn_y"][1], 14))
    points = np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, float(f["cube_rest_z"]) + float(f["cube_half"]))])
    points = points[np.hypot(points[:, 0], points[:, 1]) <= f["spawn_radius"]]
    K, total = np.asarray(INTRINSICS["K"]).reshape(3, 3), np.zeros(len(points), dtype=bool)
    for pose in look_poses(f):
        camera, _, grip = kin.frames(to_rad(pose))
        local = (points - camera[:3, 3]) @ camera[:3, :3]
        pixels = local @ K.T
        pixels = pixels[:, :2] / pixels[:, 2:]
        tilt = np.degrees(np.arccos((camera[2, 3] - points[:, 2]) / np.linalg.norm(points - camera[:3, 3], axis=1)))
        seen = (local[:, 2] > 0) & (pixels[:, 0] > 40) & (pixels[:, 0] < IMAGE[0] - 40) & (pixels[:, 1] > 40) \
            & (pixels[:, 1] < IMAGE[1] - 40) & (tilt < 60)
        total |= seen
        print("pose %s: gripper tip at %s, sees %.0f %% of the zone (%.0f %% with the poses before)"
              % (pose[:4], np.round(grip, 3), 100 * seen.mean(), 100 * total.mean()))


def main():
    global FLOOR_MARGIN
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", default=os.path.join(HERE, "pickplace_policy.npz"), help="file written by export_robot.py")
    parser.add_argument("--target", type=float, nargs=2, metavar=("X", "Y"),
                        help="where to put the cube, in the base frame [m]: x to the right, y to the front. Default: random")
    parser.add_argument("--seed", type=int, default=None, help="seed of the random target")
    parser.add_argument("--topic", default=cr.TOPIC, help="ROS image topic (default: %s)" % cr.TOPIC)
    parser.add_argument("--tries", type=int, default=2,
                        help="attempts per pick & place: the arm starts again when it does not see the cube on the target")
    parser.add_argument("--log", default=os.path.join(HERE, "runs"),
                        help="folder for the log of each attempt on the real arm (default: runs/ next to this script)")
    parser.add_argument("--cube-grip", type=float, default=CUBE_GRIP,
                        help="command of servo 6 that holds the cube without forcing [deg]; 0 for another object")
    parser.add_argument("--grip-cap", type=float, default=GRIP_CAP,
                        help="highest command ever sent to servo 6 [deg]; 0 for no cap (another object)")
    parser.add_argument("--move-ms", type=int, default=MOVE_MS,
                        help="time given to the servos to reach each command [ms]; 0 = full speed (jerky)")
    parser.add_argument("--floor-margin", type=float, default=FLOOR_MARGIN,
                        help="lowest height of the gripper tip above the table [m]")
    parser.add_argument("--look", action="store_true", help="only go to the start pose, report where the cube is, and come back")
    parser.add_argument("--dry-run", action="store_true", help="on the PC: arm, cube and camera simulated with MuJoCo")
    parser.add_argument("--episodes", type=int, default=20, help="--dry-run: number of episodes")
    parser.add_argument("--pixel-noise", type=float, default=0.5, help="--dry-run: noise on the marker corners [px]")
    parser.add_argument("--joint-error", type=float, default=1.0, help="--dry-run: hidden offset of joints 1 to 4 [deg], std")
    parser.add_argument("--table-shift", type=float, default=0.018, help="--dry-run: table height above the model's floor [m]")
    parser.add_argument("--always-seen", action="store_true",
                        help="--dry-run: the camera sees the cube all the time, to tell what is lost when it does not")
    parser.add_argument("--coverage", action="store_true", help="--dry-run: print what each LOOK pose sees and exit")
    args = parser.parse_args()

    FLOOR_MARGIN = args.floor_margin
    f = dict(np.load(args.policy))
    policy, kin = Policy(f), Kinematics(f)
    rng = np.random.default_rng(args.seed)

    if args.dry_run:
        if args.coverage:
            return coverage(f, kin)
        robot = SimRobot(args.pixel_noise, args.joint_error, args.table_shift, seed=args.seed or 0, always_seen=args.always_seen)
        rows, first = [], 0
        for _ in range(args.episodes):
            robot.reset(look_poses(f)[0])
            results = attempts(robot, f, policy, kin, robot.env._target_location[:2].astype(float), rng,
                               show=args.episodes == 1, tries=args.tries)
            if not results:
                continue
            result = results[-1]
            first += results[0]["placed"]
            truth = robot.env._get_info()["distance_cube_target"]
            rows.append((result["placed"], robot.placed(), result["done"], robot.lifted, truth, result.get("final", np.nan), result["seen"]))
        n, rows = len(rows), np.array(rows, dtype=float)
        print("%d episodes | pixel noise %.1f px, joint error %.1f deg, table %+.0f mm above the model's floor"
              % (args.episodes, args.pixel_noise, args.joint_error, 1000 * args.table_shift))
        print("  cube found at the start: %d" % n)
        print("  cube lifted by the gripper: %d" % rows[:, 3].sum())
        print("  cube left on the target at the end of the first attempt: %d" % first)
        print("  cube left on the target when the policy stopped: %d (%.0f %% of all episodes)"
              % (rows[:, 0].sum(), 100 * rows[:, 0].sum() / args.episodes))
        print("  still there once the arm has moved away: %d | the script said it had finished: %d" % (rows[:, 1].sum(), rows[:, 2].sum()))
        error = np.abs(rows[:, 5] - rows[:, 4])
        print("  final distance cube - target: median %.1f cm; the camera measures it within %.1f cm (cube seen again in %d episodes)"
              % (100 * np.median(rows[:, 4]), 100 * np.nanmedian(error), np.isfinite(error).sum()))
        print("  cube visible in %.0f %% of the images of an episode" % (100 * rows[:, 6].mean()))
        return

    robot = RealRobot(args.topic)
    robot.move_ms, robot.cube_grip, robot.grip_cap = args.move_ms, args.cube_grip, args.grip_cap
    input("The arm is going to move over the table in front of it: clear its workspace and hold its base down.\n"
          "The factory app must be stopped first (arm-stop), it uses the same bus.\n"
          "Press Enter to start, Ctrl+C at any time to stop. ")
    signal.signal(signal.SIGINT, rr.on_sigint)
    try:
        rr.goto(robot.arm, rr.HOME)
        if args.look:
            cube = Cube(robot.K, robot.D, 2 * float(f["cube_half"]))
            if find_cube(robot, kin, cube, look_poses(f)) is None:
                print("cube not found")
            else:
                print("table %.0f mm above the model's floor" % (1000 * (cube.position[2] - float(f["cube_half"]) - float(f["floor_z"]))))
        else:
            attempts(robot, f, policy, kin, args.target, rng, tries=args.tries, log=args.log)
    except KeyboardInterrupt:
        del rr.STOP[:]  # pour que le retour en HOME ci-dessous aille au bout
        print("\nstopped")
    finally:
        rr.goto(robot.arm, rr.HOME)


if __name__ == "__main__":
    main()
