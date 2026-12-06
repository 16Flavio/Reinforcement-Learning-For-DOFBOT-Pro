from typing import Optional
import numpy as np
import gymnasium as gym
import mujoco, mujoco.viewer
import numpy as np
import os
from pathlib import Path
from scipy.spatial.transform import Rotation

# Caméra du bras, fixée sur Arm4_Link : pose du repère image (x à droite, y vers le bas, z vers l'avant) dans Arm4_Link
# et calibration, mesurées sur le vrai bras (calib/fit_offsets.py et calib/data/intrinsics.json)
CAMERA_POSE = np.array([[0.999823, -0.014614, -0.011841, -0.010319],
                        [0.011967, 0.008553, 0.999892, 0.076280],
                        [-0.014511, -0.999857, 0.008726, 0.050435],
                        [0.0, 0.0, 0.0, 1.0]])
CAMERA_K = np.array([[482.08, 0.0, 322.53], [0.0, 482.28, 240.07], [0.0, 0.0, 1.0]])
CAMERA_IMAGE = (640, 480)
MARKER = 0.8  # côté d'un marqueur / côté du cube (calib/cube_markers.py)
# Le rythme du vrai bras, mesuré sur les journaux de robot/runs (rejoués dans MuJoCo) :
REAL_STEPS = 100                # une décision y dure 200 ms (lecture des six servos + image), soit 100 pas de 2 ms
# Ses six servos suivent leur consigne avec ce retard [s] : 0,20 à 0,25 mesuré quand chaque consigne était étalée sur
# 100 ms ; elle l'est maintenant sur les 200 ms de la décision, ce qui devrait en ajouter environ 0,05 (non mesuré)
# Au-delà de 0,35 s (presque deux décisions) la politique ne sait plus saisir : 51 % de succès contre 91 % en dessous
REAL_DELAY = (0.15, 0.35)
# Poses des servos 1 à 4 [rad] d'où la caméra regarde la table : le vrai bras y cherche le cube avant chaque épisode
LOOK_POSES = np.array([[0.0, 0.085, -1.359, -1.444], [-0.683, 0.085, -1.359, -1.444], [0.683, 0.085, -1.359, -1.444],
                       # caméra presque à la verticale, pour la bande juste devant le socle que les trois premières ne voient pas
                       [0.0, 0.173, -1.531, -1.514], [-0.341, 0.173, -1.531, -1.514], [0.341, 0.173, -1.531, -1.514]])

class PickPlaceEnv(gym.Env):

    def __init__(self, start_states=None, start_prob=0.5, camera=True):
        """
        camera : True = l'agent ne connaît le cube que par la caméra du bras, comme sur le vrai robot (voir _update_estimate)
                 False = l'agent reçoit la position exacte du cube à chaque décision
        start_states : fichier d'états de départ écrit par expert.py (None = tous les épisodes partent du début)
        start_prob : part des épisodes qui démarrent d'un de ces états, les autres partent du début
        """

        # Constante
        self.maxDecision = 150 # à 10 décisions à la seconde, ca fait 15 secondes de manipulation
        self.stepModel = 50 # 50 pas de 2ms dans MuJoCo = 100 ms entre chaque décision de l'agent
        self.maximumAngle = 5*(np.pi/180) # 5 degrés maximum par décision
        self.maximumGripper = 0.2 #radian par décision (total : 1.6 rad)
        self.successDist = 0.02 #Le cube est à moins de 0.02 m de la cible
        self.successSteps = 5 #Décisions de suite où le cube doit rester déposé sur la cible (0.5 s)
        self.liftHeight = 0.02 #Le cube est soulevé de 0.02 m par rapport à sa position de repos
        self.cubeRestZ = 0.0 #Le sol est à z = -0.015 + demi-côté du cube (0.015)
        self.spawnX = (-0.20, 0.20)
        self.spawnY = (0.12, 0.25)
        self.spawnMaxRadius = 0.26        # rayon max autour de la base (m)
        self.minCubeTargetDist = 0.05     # distance minimale cube <-> cible (m)

        # Compteur
        self.decision = 0

        # Importation du modèle
        spec = mujoco.MjSpec.from_file(os.path.join(Path(os.path.dirname(__file__)).parent.parent / "3DModels", "dofbot_pro.xml"))

        # Cube pour visualiser la cible, ajoutée ici plutôt que dans le XML (3DModels n'est pas versionné)
        # Corps mocap : placé directement depuis Python avec physique 
        # Un cube a une physique derrière, impliquant l'utilisation de freejoint (7 valeurs dans qpos et 6 dans qvel)
        cube = spec.worldbody.add_body(name="cube", pos=[0, 0.2, self.cubeRestZ])
        cube.add_freejoint()#freejoint permet d'avoir un corps avec de la physique
        # solref : raideur du contact. Avec la valeur par défaut (0.02), les doigts s'enfoncent de 6 mm dans un cube de 10 g
        # 0.004 est le plus raide possible avec un pas de 2 ms (il reste 0.6 mm) ; priority impose ce réglage face aux doigts et au sol
        cube.add_geom(name="cube_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.015]*3, mass=0.01, rgba=[1,0,0,1], friction=[1, 0.005, 0.0001],
                      solref=[0.004, 1], priority=1)

        # Sphère verte pour visualiser la cible, ajoutée ici plutôt que dans le XML (3DModels n'est pas versionné)
        # Corps mocap : placé directement depuis Python, sans physique
        # Un site n'a ni masse ni collision, il ne change donc ni la simulation ni data.ncon
        target = spec.worldbody.add_body(name="target", mocap=True)
        target.add_site(name="target_site", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0], rgba=[0, 1, 0, 0.5]) #cible de dépôt

        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)

        #Récupération des indices
        cube_jnt = int(self.model.body("cube").jntadr[0])
        self._cube_qpos = int(self.model.jnt_qposadr[cube_jnt])   #début des 7 valeurs du cube dans qpos
        self._cube_qvel = int(self.model.jnt_dofadr[cube_jnt])    #début des 6 valeurs dans qvel
        self._cube_geom = self.model.geom("cube_geom").id
        self._grip_qpos = int(self.model.joint("grip_joint").qposadr[0])   # = 5
        self._grip_ctrl = self.model.actuator("grip").id                   # = 5
        self._grip_range = self.model.actuator_ctrlrange[self._grip_ctrl].copy()  # [-1.6, 0]

        # Geoms de la pince (ceux du cube-pince servent à détecter la saisie), on les retrouve via leur body
        gripper_bodies = ["rlink1", "rlink2", "rlink3", "llink1", "llink2", "llink3", "Gripping_point_Link"]
        body_ids = [self.model.body(n).id for n in gripper_bodies]
        self._gripper_geoms = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] in body_ids}

        right_ids = [self.model.body(n).id for n in ["rlink2", "rlink3"]]
        left_ids  = [self.model.body(n).id for n in ["llink2", "llink3"]]
        self._right_finger_geoms = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] in right_ids}
        self._left_finger_geoms  = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] in left_ids}

        self._floor_geom = self.model.geom("floor").id
        self._floor_z = float(self.model.geom_pos[self._floor_geom][2])

        # Ce que le vrai bras ne sait pas faire aussi bien que la simulation (utilisé seulement si camera=True)
        self.camera = camera
        self.jointError = 1*(np.pi/180) #Décalage caché des articulations 1 à 4, tiré à chaque épisode (écart-type) : jeu et zéros du vrai bras
        self.cubeNoise = 0.0015 #Bruit sur la position du cube vue par la caméra (m)
        self.cubeAngleNoise = 1*(np.pi/180) #Bruit sur son orientation
        self.tableShiftMax = 0.02 #La table est entre 0 et 2 cm plus haute que le sol du modèle, tiré à chaque épisode (18 mm mesurés)
        self.pushWeight = 200 #Poids, dans le score, du déplacement (m) du cube avant sa saisie : 1 cm coûte 2 points
        self.estimateWeight = 50 #Poids, dans le score, de l'écart (m) entre le cube estimé et le vrai cube
        self.lookStartProb = 0.3 #Part des épisodes qui démarrent d'une pose de LOOK_POSES, comme sur le vrai bras
        # Protection du servo de la pince (le vrai chauffait à forcer sur le cube). Quand la pince n'a pas avancé de
        # gripStill rad pendant trois décisions de suite alors que sa consigne la devance de plus de gripLead rad, elle
        # est bloquée (deux ne suffisent pas : avec 0,4 s de retard, elle n'a pas encore commencé à bouger) : le servo ne reçoit plus que "l'angle où elle est + gripMargin de serrage", jusqu'à ce que
        # l'agent la rouvre. L'agent garde sa propre consigne, c'est ce qui part vers le servo qui est limité
        # Être en retard sur sa consigne ne suffit pas : la vraie pince l'est pendant toute sa fermeture
        self.gripStill, self.gripLead, self.gripMargin = 0.06, 0.1, 0.03
        # La pince "tient" le cube quand elle est bloquée avec le cube à moins de near m de son bout ; elle l'a lâché
        # quand elle s'est rouverte de release rad
        self.release, self.near = 0.15, 0.035
        self._grip_limit, self._grip_still, self._grip_last = None, 0, None
        # Mouvements sans à-coups : le bras n'exécute pas l'action telle quelle mais sa moyenne avec ce qu'il exécutait
        # déjà (smooth = part de l'ancien). Sans effet si camera=False
        self.smooth = 0.5
        # Rythme du vrai bras : décisions de 200 ms, retard des servos tiré à chaque épisode
        if camera:
            self.stepModel = REAL_STEPS
        self._delay = 0.0
        self._command = np.zeros(6) #Consignes demandées par l'agent [servos 1 à 5, pince], avant le retard
        self._target = np.zeros(6) #Consignes arrivées aux servos
        self._queue = [] #Consignes en route : (instant d'arrivée, consigne)
        # Ce qui dit au robot que son estimation du cube ne vaut peut-être plus rien
        self.unseenScale = 50 #Nombre de décisions sans voir le cube au bout duquel l'entrée "pas vu depuis" vaut 1
        self.emptyAngle = -1.3 #Pince fermée au-delà (rad) : plus serrée qu'un cube ne le permet (il la bloque vers -1.15)
        # Gestes que le vrai bras supporte (vus au premier essai : mouvements saccadés, doigts écrasés sur la table)
        self.smoothWeight = 0.1 #Coût, par décision, du changement d'action : poids x moyenne des (action - exécutée avant)²
        self.floorWeight = 0.2 #Coût, par décision, de l'appui des doigts sur la table : nul sous floorFree newtons,
        self.floorFree, self.floorFull = 1.0, 10.0 # puis croissant jusqu'à floorWeight à floorFull newtons
        self._prev_action = np.zeros(6) #Action exécutée à la décision précédente (après lissage)

        self._scratch = mujoco.MjData(self.model) #Copie de la simulation, pour calculer où le robot croit être
        self._camera_body = self.model.body("DaBai_DCW2_Link").id
        self._table_shift = 0.0 #Hauteur de la table de l'épisode au-dessus du sol du modèle
        self._rest_z = self.cubeRestZ #Hauteur du centre du cube posé sur cette table
        self._joint_offset = np.zeros(4) #Angle réel - angle relu, pour les articulations 1 à 4

        # Coins des six marqueurs dans le repère du cube : un carré de MARKER fois le côté, au centre de chaque face
        half = 0.015
        self._marker_corners = {}
        for axis in range(3):
            for sign in (1, -1):
                normal, u, v = np.eye(3)[axis] * sign, np.eye(3)[(axis + 1) % 3], np.eye(3)[(axis + 2) % 3]
                self._marker_corners[len(self._marker_corners)] = half * np.array(
                    [normal + MARKER * (a * u + b * v) for a, b in ((-1, 1), (1, 1), (1, -1), (-1, -1))])

        # Départs en cours de route (entraînement seulement) : des états pris dans des pick & place réussis de expert.py
        # L'agent rencontre ainsi la saisie, le transport et le dépôt avant de savoir les atteindre seul
        self._start_prob = start_prob
        self._start_states = None
        if start_states is not None:
            if not os.path.exists(start_states):
                raise FileNotFoundError(f"{start_states} n'existe pas : lancer d'abord  uv run python src/PickPlace/expert.py")
            self._start_states = np.load(start_states)

        # Positions initialisées seront défini de manière aléatoire dans reset()
        # On utilise -1,-1 en tant que "non-initialisé"
        self._target_location = np.array([-1, -1, -1], dtype=np.float32) # [x, y, z]
        self._prev_score = 0 #score de l'état à la décision précédente
        self._init_dist_grip_cube = 1 #distance initiale pince - cube
        self._init_dist_cube_target = 1#distance initiale cube - cible
        self._was_grasped = False #Booléen qui garde en mémoire si l'objet a été saisi ou non
        self._cube_start = np.zeros(2) #Position (x, y) du cube au début de l'épisode
        self._push = 0.0 #Plus grand déplacement du cube avant sa première saisie (m)
        self._was_lifted = False #Booléen qui garde en mémoire si l'objet a été soulevé par la pince ou non
        self._success_count = 0 #Nombre de décisions de suite où le cube est déposé sur la cible

        # Définition de ce que l'agent observe
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(31 if camera else 22,), dtype=np.float32)
        # [servos_1, servos_2, servos_3, servos_4, servos_5, pince] en radians
        # Consigne de la pince en radians : si elle se ferme plus que la pince, c'est que le cube bloque les doigts
        # [x, y, z] coordonnées de la cible (boule)
        # [x, y, z] coordonnées du cube
        # [cos, sin] orientation du cube autour de la verticale, à un quart de tour près
        # Vecteur entre la position du cube et la position du bout du bras [x, y, z]
        # Vecteur entre la position du cube et la position de la cible (boule) [x, y, z]
        # 1 si la pince a déjà soulevé le cube dans l'épisode, 0 sinon : le dépôt ne compte qu'après
        # Au total, 6 + 1 + 3 + 3 + 2 + 3 + 3 + 1 = 22 entrées
        # Avec camera=True, tout ce qui concerne le cube est l'estimation de _update_estimate, les hauteurs sont comptées
        # depuis la table, et neuf entrées s'ajoutent (31 au total) :
        # - 1 si la caméra voit le cube à cet instant, 0 si l'estimation est ancienne
        # - depuis combien de décisions elle ne l'a plus vu, de 0 à 1 (1 = unseenScale décisions ou plus)
        # - 1 si la pince s'est refermée à vide là où le robot croyait le cube, jusqu'à ce qu'il le revoie
        # - les 6 valeurs de l'action exécutée à la décision précédente : la suivante en dépend (lissage) et l'agent
        #   paie les changements d'action

        # Définition des actions disponibles
        self.action_space = gym.spaces.Box(-1, 1, shape=(6,), dtype=np.float32)   # [servos_1, servos_2, servos_3, servos_4, servos_5, pince]

    def _get_obs(self):
        """Convert internal state to observation format.

        Returns:
            Numpy Array: Observation with servos, target and vector from itself to target
        
        (Repris de la documentation officiel https://gymnasium.farama.org/introduction/create_custom_env/)
        """

        if self.camera:
            return self._get_camera_obs()
        return self._get_exact_obs()

    def _get_exact_obs(self):
        """
        L'observation avec la vraie position du cube, lue dans la simulation
        """
        grip_angle = self.data.qpos[self._grip_qpos]                              # angle de la pince
        grip_pos = self.data.site("grip_site").xpos                               # bout du bras (monde)
        cube_pos = self.data.qpos[self._cube_qpos : self._cube_qpos + 3]          # cube (monde)

        obs = []
        obs.extend(self.data.qpos[:5])                    # 5 servos
        obs.append(grip_angle)                            # pince
        obs.append(self._command[5])                      # consigne de la pince
        obs.extend(self._target_location)                 # cible
        obs.extend(cube_pos)                              # cube
        obs.extend(self._cube_yaw())                      # orientation du cube
        obs.extend(10 * (cube_pos - grip_pos))            # vecteur bras -> cube
        obs.extend(10 * (self._target_location - cube_pos))  # vecteur cube -> cible
        obs.append(float(self._was_lifted))               # cube déjà soulevé

        return np.array(obs, dtype=np.float32)

    def _get_camera_obs(self):
        """
        La même observation, telle que le vrai robot peut la construire : angles relus sur les servos, cube estimé
        d'après la caméra, bout de la pince calculé d'après les angles relus, hauteurs comptées depuis la table
        """
        shift = np.array([0, 0, self._table_shift])
        angles = self.data.qpos[:5].copy()
        angles[:4] -= self._joint_offset
        cube_pos = self._est[:3, 3] - shift
        grip_pos = self._believed_grip - shift
        target = self._target_location - shift

        obs = []
        obs.extend(angles)                                # 5 servos
        obs.append(self.data.qpos[self._grip_qpos])       # pince
        obs.append(self._command[5])                      # consigne de la pince
        obs.extend(target)                                # cible
        obs.extend(cube_pos)                              # cube estimé
        obs.extend(self._cube_yaw(self._est[:3, :3]))     # orientation du cube estimé
        obs.extend(10 * (cube_pos - grip_pos))            # vecteur bras -> cube
        obs.extend(10 * (target - cube_pos))              # vecteur cube -> cible
        obs.append(float(self._est_lifted))               # cube déjà soulevé, d'après l'estimation
        obs.append(float(self._seen))                     # la caméra voit le cube
        obs.append(min(self._unseen, self.unseenScale) / self.unseenScale)  # pas vu depuis
        obs.append(float(self._missed))                   # pince refermée à vide sur le cube estimé
        obs.extend(self._prev_action)                     # action précédente

        return np.array(obs, dtype=np.float32)

    def _pose(self, data, body):
        """Pose (4x4) d'un corps dans le repère du socle."""
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = data.body(body).xmat.reshape(3, 3), data.body(body).xpos
        return T

    def _frames(self, data):
        """Poses de la caméra et de Arm5_Link (le corps de la pince), et position du bout de la pince."""
        return self._pose(data, "Arm4_Link") @ CAMERA_POSE, self._pose(data, "Arm5_Link"), data.site("grip_site").xpos.copy()

    def _believed_frames(self):
        """
        Les mêmes, là où le robot croit qu'elles sont : il les calcule d'après les angles relus sur les servos,
        qui diffèrent des vrais angles de _joint_offset
        """
        self._scratch.qpos[:] = self.data.qpos
        self._scratch.qpos[:4] -= self._joint_offset
        mujoco.mj_kinematics(self.model, self._scratch)
        return self._frames(self._scratch)

    def _visible_markers(self):
        """
        {marqueur: ses 4 coins dans l'image [px]} pour les marqueurs du cube que la caméra du bras voit vraiment :
        face tournée vers elle, entière dans l'image, et que ni un doigt ni le bras ne cache
        """
        camera = self._frames(self.data)[0]
        cube = self._pose(self.data, "cube")
        eye = camera[:3, 3]
        hit = np.zeros(1, dtype=np.int32)
        marks = {}
        for number, corners in self._marker_corners.items():
            world = corners @ cube[:3, :3].T + cube[:3, 3]
            centre = world.mean(axis=0)
            normal = centre - cube[:3, 3]
            view = eye - centre
            # Face de dos, ou vue à plus de 70 degrés : illisible
            if np.dot(normal, view) < np.cos(70 * np.pi / 180) * np.linalg.norm(normal) * np.linalg.norm(view):
                continue
            local = (world - eye) @ camera[:3, :3]
            if local[:, 2].min() < 0.03:
                continue
            pixels = local @ CAMERA_K.T
            pixels = pixels[:, :2] / pixels[:, 2:]
            if (pixels < 6).any() or (pixels[:, 0] > CAMERA_IMAGE[0] - 6).any() or (pixels[:, 1] > CAMERA_IMAGE[1] - 6).any():
                continue
            # Un rayon de la caméra vers chaque coin et vers le centre : il doit toucher le cube en premier
            hidden = False
            for point in list(world) + [centre]:
                ray = point - eye
                distance = mujoco.mj_ray(self.model, self.data, eye, ray / np.linalg.norm(ray), None, 1, self._camera_body, hit)
                if hit[0] != self._cube_geom and 0 <= distance < np.linalg.norm(ray) - 1e-3:
                    hidden = True
                    break
            if not hidden:
                marks[number] = pixels
        return marks

    def _measure_cube(self, believed_camera):
        """
        Pose du cube que le robot déduit d'une image où il le voit : la pose vue par la caméra (avec un peu de bruit),
        placée là où le robot croit que sa caméra se trouve
        """
        in_camera = np.linalg.inv(self._frames(self.data)[0]) @ self._pose(self.data, "cube")
        in_camera[:3, 3] += self.np_random.normal(0, self.cubeNoise, 3)
        in_camera[:3, :3] = in_camera[:3, :3] @ Rotation.from_rotvec(self.np_random.normal(0, self.cubeAngleNoise, 3)).as_matrix()
        return believed_camera @ in_camera

    def _init_estimate(self):
        """
        Début d'épisode : le robot vient de voir le cube (il le cherche avant de commencer)
        """
        camera, arm5, grip = self._believed_frames()
        self._est = self._measure_cube(camera)
        self._seen = bool(self._visible_markers())
        self._believed_grip = grip
        self._holding = self._is_grasped()
        self._grasp_angle = self.data.qpos[self._grip_qpos]
        self._in_hand = np.linalg.inv(arm5) @ self._est if self._holding else None
        self._est_lifted = self._was_lifted
        self._unseen = 0
        self._missed = False
        self._prev_action = np.zeros(6)

    def _update_estimate(self):
        """
        Met à jour ce que le robot sait du cube, avec les règles de robot/pickplace_robot.py :
        - la caméra voit un marqueur : la pose du cube vient de l'image ;
        - cube caché et pince qui le serre : il suit la pince, à la place qu'il y avait ;
        - cube caché et pince qui ne le serre pas : il reste où on l'a vu la dernière fois.
        La caméra regarde le long de la pince, 5 cm au-dessus : elle perd le cube quand la pince s'en approche à
        moins de 4 cm environ, et ne le voit jamais entre les doigts
        """
        camera, arm5, grip = self._believed_frames()
        self._believed_grip = grip

        # La pince serre-t-elle le cube ? Le robot ne le sait que par ses servos
        angle = self.data.qpos[self._grip_qpos]
        was_holding = self._holding
        if not self._holding:
            if self._grip_limit is not None and np.linalg.norm(self._est[:3, 3] - grip) < self.near:
                self._holding = True
                self._grasp_angle = angle
        elif angle > self._grasp_angle + self.release:
            self._holding = False

        self._seen = bool(self._visible_markers())
        if self._seen:
            self._est = self._measure_cube(camera)
        elif self._holding and self._in_hand is not None:
            self._est = arm5 @ self._in_hand
        elif was_holding and not self._holding:
            self._est[2, 3] = self._rest_z   # lâché sans être vu : il est retombé sur la table

        if self._holding and (self._seen or self._in_hand is None):
            if not self._seen:
                # Saisi sans être vu : il est maintenant entre les doigts, au bout de la pince et aligné avec elle
                self._est = arm5.copy()
                self._est[:3, 3] = grip
            self._in_hand = np.linalg.inv(arm5) @ self._est
        if not self._holding:
            self._in_hand = None

        if self._holding and self._est[2, 3] >= self._rest_z + self.liftHeight:
            self._est_lifted = True

        # Depuis quand le cube n'a plus été vu, et la pince s'est-elle refermée à vide là où le robot le croyait ?
        self._unseen = 0 if self._seen else self._unseen + 1
        if self._seen or self._holding:
            self._missed = False
        elif angle < self.emptyAngle and np.linalg.norm(self._est[:3, 3] - grip) < self.near:
            self._missed = True

    def _cube_yaw(self, axes=None):
        """
        Renvoie [cos(4a), sin(4a)], où a est l'angle du cube autour de la verticale
        Le facteur 4 rend l'observation identique pour deux cubes tournés d'un quart de tour : la pince les saisit pareil
        """
        if axes is None:
            axes = self.data.body("cube").xmat.reshape(3, 3)
        # On prend l'axe du cube le plus horizontal, pour que l'angle reste défini quelle que soit la face posée au sol
        axis = axes[:, np.argmin(np.abs(axes[2]))]
        angle = np.arctan2(axis[1], axis[0])
        return [np.cos(4 * angle), np.sin(4 * angle)]

    def _get_info(self):
        """Compute auxiliary information for debugging.

        Returns:
            dict: Info with distance between agent and target

        (Repris de la documentation officiel https://gymnasium.farama.org/introduction/create_custom_env/)
        """
        grip_pos = self.data.site("grip_site").xpos 
        cube_pos = self.data.qpos[self._cube_qpos : self._cube_qpos + 3]

        dist_grip_cube = np.linalg.norm(cube_pos - grip_pos)
        dist_cube_target = np.linalg.norm(self._target_location - cube_pos)
        
        right, left = self._finger_contacts()

        return {
            "distance_grip_cube": float(dist_grip_cube),
            "distance_cube_target": float(dist_cube_target),
            "lifted": bool(cube_pos[2] >= self._rest_z + self.liftHeight),
            "grasped": self._is_grasped(),
            "released": right is None and left is None,
            "on_target": bool(float(dist_cube_target) <= self.successDist),
            "success": self._success_count >= self.successSteps
        }

    def _finger_contacts(self):
        """
        Renvoie la force avec laquelle chaque doigt appuie sur le cube, en newtons : (doigt droit, doigt gauche)
        None pour un doigt qui ne touche pas le cube
        """
        right = []
        left = []
        force = np.zeros(6)

        for i, c in enumerate(self.data.contact[:self.data.ncon]):
            #On ne garde que les contacts qui impliquent le cube, et on retient le autre geom; celui qui touche le cube
            # La normale d'un contact (c.frame[:3]) va de geom1 vers geom2 : on l'oriente du doigt vers le cube
            if c.geom1 == self._cube_geom :
                other = c.geom2
                push = -c.frame[:3]
            elif c.geom2 == self._cube_geom:
                other = c.geom1
                push = c.frame[:3].copy()
            else :
                continue

            # force[0] est la force d'appui du contact : un doigt qui effleure le cube pèse peu dans la somme
            mujoco.mj_contactForce(self.model, self.data, i, force)
            if other in self._right_finger_geoms:
                right.append(force[0] * push)
            elif other in self._left_finger_geoms:
                left.append(force[0] * push)

        return (np.sum(right, axis=0) if right else None), (np.sum(left, axis=0) if left else None)

    def _floor_force(self):
        """
        Force totale avec laquelle la pince appuie sur la table, en newtons
        """
        total, force = 0.0, np.zeros(6)
        for i, c in enumerate(self.data.contact[:self.data.ncon]):
            if (c.geom1 == self._floor_geom and c.geom2 in self._gripper_geoms) or \
               (c.geom2 == self._floor_geom and c.geom1 in self._gripper_geoms):
                mujoco.mj_contactForce(self.model, self.data, i, force)
                total += force[0]
        return total

    def _is_grasped(self):
        """
        Le cube est saisi quand les deux doigts le serrent, c'est-à-dire appuient dessus en sens opposés
        Deux doigts posés sur la même face (le dessus du cube, par exemple) appuient dans le même sens : ça ne compte pas
        """
        right, left = self._finger_contacts()
        if right is None or left is None:
            return False

        # Les deux forces doivent être à plus de 120 degrés l'une de l'autre
        cos = np.dot(right, left) / (np.linalg.norm(right) * np.linalg.norm(left) + 1e-9)
        return bool(cos < -0.5)

    def _arm_collision(self):
        """
        Renvoie True si le bras touche autre chose que le cube
        """
        for c in self.data.contact[:self.data.ncon]:
            g1, g2 = c.geom1, c.geom2

            # Contact avec le cube : ignoré
            if g1 == self._cube_geom or g2 == self._cube_geom:
                continue

            # Sol <-> pince : toléré (dans un sens ou dans l'autre)
            if (g1 == self._floor_geom and g2 in self._gripper_geoms) or \
            (g2 == self._floor_geom and g1 in self._gripper_geoms):
                continue

            # Tout le reste est une vraie collision
            return True

        return False

    def _sample_xy(self):
        """
        Tire un point (x, y) dans la zone atteignable (tirage par rejet)
        """
        while True:
            x = self.np_random.uniform(*self.spawnX)
            y = self.np_random.uniform(*self.spawnY)
            if  (np.hypot(x, y) <= self.spawnMaxRadius):
                return np.array([x, y])

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        """Commence un nouvel épisode.

        Args:
            seed: Random seed for reproducible episodes
            options: Additional configuration (unused in this example)

        Returns:
            tuple: (observation, info) for the initial state

        (Repris de la documentation officiel https://gymnasium.farama.org/introduction/create_custom_env/)
        """

        # IMPORTANT: Must call this first to seed the random number generator
        super().reset(seed=seed)

        # Remise à zéro des compteur
        self.decision = 0
        self._was_grasped = False
        self._was_lifted = False
        self._success_count = 0
        mujoco.mj_resetData(self.model, self.data)

        #Table et décalage des articulations de l'épisode
        self._table_shift = self.np_random.uniform(0, self.tableShiftMax) if self.camera else 0.0
        if self.camera:
            self._delay = self.np_random.uniform(*REAL_DELAY)
        self._joint_offset = self.np_random.normal(0, self.jointError, 4) if self.camera else np.zeros(4)
        self._set_table(self._table_shift)

        #Cube : tirage (x,y), z = hauteur de repos
        cube_xy = self._sample_xy()
        cube_pos = np.append(cube_xy, self._rest_z)
        self._cube_start = cube_xy.copy()
        self._push = 0.0

        #Cible : Tirage jusqu'à être assez loin du cube
        while True :
            target_xy = self._sample_xy()
            if np.linalg.norm(cube_xy - target_xy) >= self.minCubeTargetDist: 
                break
        self._target_location = np.append(target_xy, self._rest_z).astype(np.float32)

        #Ecriture du cube et de la cible dans la simulation
        self.data.qpos[self._cube_qpos : self._cube_qpos + 3] = cube_pos
        #Cube tourné au hasard autour de la verticale (quaternion [w, x, y, z])
        cube_angle = self.np_random.uniform(-np.pi, np.pi)
        self.data.qpos[self._cube_qpos + 3 : self._cube_qpos + 7] = [np.cos(cube_angle / 2), 0, 0, np.sin(cube_angle / 2)]
        self.data.mocap_pos[0] = self._target_location

        #Pose de départ du bras : parfois une des poses d'où le vrai bras cherche le cube, la première qui le voit
        look = False
        if self.camera and self.np_random.random() < self.lookStartProb:
            for pose in LOOK_POSES:
                self.data.qpos[:4] = pose + self._joint_offset
                self.data.ctrl[:4] = pose + self._joint_offset
                mujoco.mj_forward(self.model, self.data)
                if not self._arm_collision() and self._visible_markers():
                    look = True
                    break

        while not look:
            # Place de manière aléatoire la cible à partir des angles
            angles_target_random = self.np_random.uniform(low=self.model.jnt_range[:4, 0], high=self.model.jnt_range[:4, 1], size=4)
            # On simule la position
            self.data.qpos[:4] = angles_target_random
            self.data.ctrl[:4] = angles_target_random
            mujoco.mj_forward(self.model, self.data)

            grip_pos = self.data.site("grip_site").xpos
            if (not self._arm_collision() and grip_pos[2] >= self._rest_z and grip_pos[1] >= 0.1 and np.linalg.norm(grip_pos - cube_pos) > 0.05):
                break

        # Retour standard de la bibliothèque
        self._reset_command()
        if self.camera:
            self._init_estimate()
        observation = self._get_obs()
        info = self._get_info()
        
        self._init_dist_grip_cube = max(info["distance_grip_cube"], 0.05)
        self._init_dist_cube_target = max(info["distance_cube_target"], 0.05)
        self._prev_score = self._score(info)

        # Départ en cours de route : on remplace l'état tiré ci-dessus par un état d'un pick & place réussi
        if self._start_states is not None and self.np_random.random() < self._start_prob:
            self._set_state(self._start_states[self.np_random.integers(len(self._start_states))])
            observation = self._get_obs()
            info = self._get_info()
            self._prev_score = self._score(info)

        return observation, info

    def _get_state(self):
        """
        Tout ce qu'il faut pour reprendre l'épisode plus tard à l'état courant, dans un seul vecteur
        """
        return np.concatenate([self.data.qpos, self.data.qvel, self.data.ctrl, self._target_location,
                               [self._init_dist_grip_cube, self._init_dist_cube_target, self._was_grasped, self._was_lifted,
                                self._table_shift, self._cube_start[0], self._cube_start[1], self._push]])

    def _set_state(self, state):
        """
        Remet la simulation et les mémoires de l'épisode dans un état renvoyé par _get_state()
        """
        nq, nv, nu = self.model.nq, self.model.nv, self.model.nu
        qpos, qvel, ctrl, target, memory = np.split(state, [nq, nq + nv, nq + nv + nu, nq + nv + nu + 3])

        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        self.data.ctrl[:] = ctrl
        self._target_location = target.astype(np.float32)
        self.data.mocap_pos[0] = self._target_location
        self._init_dist_grip_cube, self._init_dist_cube_target = memory[0], memory[1]
        self._was_grasped, self._was_lifted = bool(memory[2]), bool(memory[3])
        self._table_shift = float(memory[4])
        self._cube_start, self._push = memory[5:7].copy(), float(memory[7])
        self._set_table(self._table_shift)
        mujoco.mj_forward(self.model, self.data)
        self._reset_command()
        if self.camera:
            self._init_estimate()

    def _reset_command(self):
        """
        Début d'épisode : les consignes de l'agent sont celles que les servos ont déjà, rien n'est en route
        """
        self._command = np.append(self.data.ctrl[:5], self.data.ctrl[self._grip_ctrl])
        self._target = self._command.copy()
        self._queue = []
        self._grip_limit, self._grip_still, self._grip_last = None, 0, None

    def _grip_governor(self):
        """
        Consigne de pince à envoyer au servo : celle de l'agent, sauf quand la pince est bloquée (voir gripStill)
        """
        angle, command = self.data.qpos[self._grip_qpos], self._command[5]
        if self._grip_limit is None:
            still = self._grip_last is not None and abs(angle - self._grip_last) < self.gripStill
            self._grip_still = self._grip_still + 1 if (angle - command > self.gripLead and still) else 0
            if self._grip_still >= 3:
                self._grip_limit = angle - self.gripMargin
        elif command >= angle:  # l'agent rouvre la pince
            self._grip_limit, self._grip_still = None, 0
        self._grip_last = angle
        return command if self._grip_limit is None else max(command, self._grip_limit)

    def _advance(self, command):
        """
        Simule une décision : la consigne part vers les servos et y arrive _delay secondes plus tard
        """
        self._queue.append((self.data.time + self._delay, np.array(command, dtype=float)))
        for _ in range(self.stepModel):
            while self._queue and self._queue[0][0] <= self.data.time + 1e-9:
                self._target = self._queue.pop(0)[1]
            self.data.ctrl[:5] = self._target[:5]
            self.data.ctrl[self._grip_ctrl] = self._target[5]
            mujoco.mj_step(self.model, self.data)

    def _set_table(self, shift):
        """
        Place la table `shift` mètres plus haut que le sol du modèle
        """
        self.model.geom_pos[self._floor_geom][2] = self._floor_z + shift
        self._rest_z = self.cubeRestZ + shift

    def _score(self, info):
        """
        Score de l'état courant, de -5 au départ à 15 quand le cube est sur la cible
        La récompense d'une décision est la variation de ce score
        """
        #Approche : la pince se rapproche du cube (5 au total)
        score = -5 * info["distance_grip_cube"] / self._init_dist_grip_cube

        #Saisie : 2 dès que la pince a serré le cube une fois
        if self._was_grasped:
            score += 2

        #Levée : 3 dès que la pince a soulevé le cube une fois
        #Transport : le cube se rapproche de la cible (10 au total), compté seulement après la levée
        # Pousser le cube sans jamais le soulever ne rapporte donc rien
        # La cible est au sol : poser le cube le rapproche encore, la descente finale est payée aussi
        if self._was_lifted:
            score += 3 + 10 * (1 - info["distance_cube_target"] / self._init_dist_cube_target)

        #Approche propre : le score baisse de 2 par centimètre dont le cube a été déplacé avant d'être saisi (10 au plus)
        # Le robot ne voit pas le cube de près : il doit venir le prendre sans le bousculer, là où il l'a vu
        score -= self.pushWeight * min(self._push, 0.05)

        #Estimation : le score baisse de 1 par 2 cm d'écart entre le cube estimé et le vrai cube (5 au plus)
        # Pousser le cube sans le voir coûte donc, et le retrouver avec la caméra rend ce qui a été perdu
        if self.camera:
            error = np.linalg.norm(self._est[:3, 3] - self.data.qpos[self._cube_qpos : self._cube_qpos + 3])
            score -= self.estimateWeight * min(error, 0.1)

        return score

    def step(self, action):
        """Execute one timestep within the environment.

        Args:
            action: The action to take

        Returns:
            tuple: (observation, reward, terminated, truncated, info)

        (Repris de la documentation officiel https://gymnasium.farama.org/introduction/create_custom_env/)
        """

        # On ramène l'action entre -1 et 1 (rien n'oblige l'agent de respecter ça)
        action = np.clip(action, -1, 1)

        #Bras : incrément en radians, borné aux limites des articulations
        #Le servo 5 fait tourner la pince sur elle-même, pour l'aligner avec les faces du cube
        applied = action.copy()
        if self.camera:
            applied[:5] = self.smooth * self._prev_action[:5] + (1 - self.smooth) * action[:5]
        arm_ctrl = self._command[:5] + applied[:5] * self.maximumAngle
        self._command[:5] = np.clip(arm_ctrl, self.model.jnt_range[:5, 0], self.model.jnt_range[:5, 1])

        #Pince
        grip_ctrl = self._command[5] + action[5] * self.maximumGripper
        self._command[5] = np.clip(grip_ctrl, self._grip_range[0], self._grip_range[1])

        sent = self._command.copy()
        if self.camera:
            sent[5] = self._grip_governor()
        self._advance(sent)

        info = self._get_info()
        cube_pos = self.data.qpos[self._cube_qpos : self._cube_qpos + 3]

        #Dépôt : le cube doit avoir été soulevé par la pince, puis rester sur la cible sans qu'un doigt le touche
        #Sans la première condition, pousser le cube jusqu'à la cible suffirait
        if info["grasped"] and info["lifted"]:
            self._was_lifted = True
        if self._was_lifted and info["on_target"] and info["released"]:
            self._success_count += 1
        else:
            self._success_count = 0
        info["success"] = self._success_count >= self.successSteps

        # L'observation contient "cube déjà soulevé" : on la construit après la mise à jour de cette mémoire
        if self.camera:
            self._update_estimate()
            info["seen"] = self._seen
            info["action_change"] = float(np.mean((action - self._prev_action) ** 2))
            info["floor_force"] = self._floor_force()
            self._prev_action = applied
        observation = self._get_obs()

        #Récompense : la variation du score d'une décision à la suivante
        # S'approcher rapporte, s'éloigner coûte autant : un aller-retour rapporte zéro, aucune boucle n'est rentable
        if info["grasped"]:
            self._was_grasped = True
        if not self._was_grasped:
            self._push = max(self._push, float(np.linalg.norm(cube_pos[:2] - self._cube_start)))
        score = self._score(info)
        reward = score - self._prev_score
        self._prev_score = score

        #Gestes doux : chaque décision paie son changement d'action et l'appui des doigts sur la table
        # Ce ne sont pas des termes du score : rien ne les rembourse
        if self.camera:
            reward -= self.smoothWeight * info["action_change"]
            reward -= self.floorWeight * np.clip((info["floor_force"] - self.floorFree) / (self.floorFull - self.floorFree), 0, 1)

        #Fin de l'épisode
        terminated = False
        if self._arm_collision():
            reward = -5.0
            terminated = True
        elif info["success"]:
            reward += 20.0
            terminated = True
        elif np.hypot(cube_pos[0], cube_pos[1]) > self.spawnMaxRadius + 0.05:
            reward = -5.0
            terminated = True

        self.decision += 1
        truncated = self.decision >= self.maxDecision

        return observation, float(reward), terminated, truncated, info
    