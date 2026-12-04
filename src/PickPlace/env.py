from typing import Optional
import numpy as np
import gymnasium as gym
import mujoco, mujoco.viewer
import numpy as np
import os
from pathlib import Path

class PickPlaceEnv(gym.Env):

    def __init__(self, start_states=None, start_prob=0.5):
        """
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
        self._was_lifted = False #Booléen qui garde en mémoire si l'objet a été soulevé par la pince ou non
        self._success_count = 0 #Nombre de décisions de suite où le cube est déposé sur la cible

        # Définition de ce que l'agent observe
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(22,), dtype=np.float32)
        # [servos_1, servos_2, servos_3, servos_4, servos_5, pince] en radians
        # Consigne de la pince en radians : si elle se ferme plus que la pince, c'est que le cube bloque les doigts
        # [x, y, z] coordonnées de la cible (boule)
        # [x, y, z] coordonnées du cube
        # [cos, sin] orientation du cube autour de la verticale, à un quart de tour près
        # Vecteur entre la position du cube et la position du bout du bras [x, y, z]
        # Vecteur entre la position du cube et la position de la cible (boule) [x, y, z]
        # 1 si la pince a déjà soulevé le cube dans l'épisode, 0 sinon : le dépôt ne compte qu'après
        # Au total, 6 + 1 + 3 + 3 + 2 + 3 + 3 + 1 = 22 entrées

        # Définition des actions disponibles
        self.action_space = gym.spaces.Box(-1, 1, shape=(6,), dtype=np.float32)   # [servos_1, servos_2, servos_3, servos_4, servos_5, pince]

    def _get_obs(self):
        """Convert internal state to observation format.

        Returns:
            Numpy Array: Observation with servos, target and vector from itself to target
        
        (Repris de la documentation officiel https://gymnasium.farama.org/introduction/create_custom_env/)
        """

        grip_angle = self.data.qpos[self._grip_qpos]                              # angle de la pince
        grip_pos = self.data.site("grip_site").xpos                               # bout du bras (monde)
        cube_pos = self.data.qpos[self._cube_qpos : self._cube_qpos + 3]          # cube (monde)

        obs = []
        obs.extend(self.data.qpos[:5])                    # 5 servos
        obs.append(grip_angle)                            # pince
        obs.append(self.data.ctrl[self._grip_ctrl])       # consigne de la pince
        obs.extend(self._target_location)                 # cible
        obs.extend(cube_pos)                              # cube
        obs.extend(self._cube_yaw())                      # orientation du cube
        obs.extend(10 * (cube_pos - grip_pos))            # vecteur bras -> cube
        obs.extend(10 * (self._target_location - cube_pos))  # vecteur cube -> cible
        obs.append(float(self._was_lifted))               # cube déjà soulevé

        return np.array(obs, dtype=np.float32)

    def _cube_yaw(self):
        """
        Renvoie [cos(4a), sin(4a)], où a est l'angle du cube autour de la verticale
        Le facteur 4 rend l'observation identique pour deux cubes tournés d'un quart de tour : la pince les saisit pareil
        """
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
            "lifted": bool(cube_pos[2] >= self.cubeRestZ + self.liftHeight),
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

        #Cube : tirage (x,y), z = hauteur de repos
        cube_xy = self._sample_xy()
        cube_pos = np.append(cube_xy, self.cubeRestZ)

        #Cible : Tirage jusqu'à être assez loin du cube
        while True :
            target_xy = self._sample_xy()
            if np.linalg.norm(cube_xy - target_xy) >= self.minCubeTargetDist: 
                break
        self._target_location = np.append(target_xy, self.cubeRestZ).astype(np.float32)

        #Ecriture du cube et de la cible dans la simulation
        self.data.qpos[self._cube_qpos : self._cube_qpos + 3] = cube_pos
        #Cube tourné au hasard autour de la verticale (quaternion [w, x, y, z])
        cube_angle = self.np_random.uniform(-np.pi, np.pi)
        self.data.qpos[self._cube_qpos + 3 : self._cube_qpos + 7] = [np.cos(cube_angle / 2), 0, 0, np.sin(cube_angle / 2)]
        self.data.mocap_pos[0] = self._target_location

        #Pose de départ du bras
        while True:
            # Place de manière aléatoire la cible à partir des angles
            angles_target_random = self.np_random.uniform(low=self.model.jnt_range[:4, 0], high=self.model.jnt_range[:4, 1], size=4)
            # On simule la position
            self.data.qpos[:4] = angles_target_random
            self.data.ctrl[:4] = angles_target_random
            mujoco.mj_forward(self.model, self.data)

            grip_pos = self.data.site("grip_site").xpos
            if (not self._arm_collision() and grip_pos[2] >= 0 and grip_pos[1] >= 0.1 and np.linalg.norm(grip_pos - cube_pos) > 0.05):
                break

        # Retour standard de la bibliothèque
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
                               [self._init_dist_grip_cube, self._init_dist_cube_target, self._was_grasped, self._was_lifted]])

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
        mujoco.mj_forward(self.model, self.data)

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
        arm_ctrl = self.data.ctrl[:5] + action[:5] * self.maximumAngle
        self.data.ctrl[:5] = np.clip(arm_ctrl, self.model.jnt_range[:5, 0], self.model.jnt_range[:5, 1])

        #Pince
        grip_ctrl = self.data.ctrl[self._grip_ctrl] + action[5] * self.maximumGripper
        self.data.ctrl[self._grip_ctrl] = np.clip(grip_ctrl, self._grip_range[0], self._grip_range[1])

        for _ in range(self.stepModel):
            mujoco.mj_step(self.model, self.data)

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
        observation = self._get_obs()

        #Récompense : la variation du score d'une décision à la suivante
        # S'approcher rapporte, s'éloigner coûte autant : un aller-retour rapporte zéro, aucune boucle n'est rentable
        if info["grasped"]:
            self._was_grasped = True
        score = self._score(info)
        reward = score - self._prev_score
        self._prev_score = score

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
    