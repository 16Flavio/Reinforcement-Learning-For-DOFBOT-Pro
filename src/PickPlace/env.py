from typing import Optional
import numpy as np
import gymnasium as gym
import mujoco, mujoco.viewer
import numpy as np
import os
from pathlib import Path

class PickPlaceEnv(gym.Env):

    def __init__(self):
        
        # Constante
        self.maxDecision = 150 # à 10 décisions à la seconde, ca fait 15 secondes de manipulation
        self.stepModel = 50 # 50 pas de 2ms dans MuJoCo = 100 ms entre chaque décision de l'agent
        self.maximumAngle = 5*(np.pi/180) # 5 degrés maximum par décision
        self.maximumGripper = 0.2 #radian par décision (total : 1.6 rad)
        self.successDist = 0.02 #Le cube est à moins de 0.02 m de la cible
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
        cube.add_geom(name="cube_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.015]*3, mass=0.02, rgba=[1,0,0,1], friction=[1, 0.005, 0.0001])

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


        # Positions initialisées seront défini de manière aléatoire dans reset()
        # On utilise -1,-1 en tant que "non-initialisé"
        self._target_location = np.array([-1, -1, -1], dtype=np.float32) # [x, y, z]
        self._prev_dist_grip_cube = 1 #distance entre la pince et le cube
        self._prev_dist_cube_target = 1 #distance entre le cube et la cible
        self._init_dist_grip_cube = 1 #distance initiale pince - cube
        self._init_dist_cube_target = 1#distance initiale cube - cible
        self._was_grasped = False #Booléen qui garde en mémoire si l'objet a été saisi ou non

        # Définition de ce que l'agent observe
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(17,), dtype=np.float32)
        # [servos_1, servos_2, servos_3, servos_4, pince] en radians
        # [x, y, z] coordonnées de la cible (boule)
        # [x, y, z] coordonnées du cube
        # Vecteur entre la position du cube et la position du bout du bras [x, y, z]
        # Vecteur entre la position du cube et la position de la cible (boule) [x, y, z]
        # Au total, 5 + 3 + 3 + 3 + 3 = 17 entrées

        # Définition des actions disponibles
        self.action_space = gym.spaces.Box(-1, 1, shape=(5,), dtype=np.float32)   # [servos_1, servos_2, servos_3, servos_4, pince]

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
        obs.extend(self.data.qpos[:4])                    # 4 servos
        obs.append(grip_angle)                            # pince
        obs.extend(self._target_location)                 # cible
        obs.extend(cube_pos)                              # cube
        obs.extend(10 * (cube_pos - grip_pos))            # vecteur bras -> cube
        obs.extend(10 * (self._target_location - cube_pos))  # vecteur cube -> cible

        return np.array(obs, dtype=np.float32)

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
        
        return {
            "distance_grip_cube": float(dist_grip_cube),
            "distance_cube_target": float(dist_cube_target),
            "lifted": bool(cube_pos[2] >= self.cubeRestZ + self.liftHeight),
            "grasped": self._is_grasped(),
            "success": bool(float(dist_cube_target) <= self.successDist)
        }

    def _is_grasped(self):
        right = False
        left = False

        for c in self.data.contact[:self.data.ncon]:
            #On ne garde que les contacts qui impliquent le cube, et on retient le autre geom; celui qui touche le cube
            if c.geom1 == self._cube_geom :
                other = c.geom2
            elif c.geom2 == self._cube_geom:
                other = c.geom1
            else :
                continue

            if other in self._right_finger_geoms:
                right = True
            elif other in self._left_finger_geoms:
                left = True

        return (right and left)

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
        self.data.qpos[self._cube_qpos + 3 : self._cube_qpos + 7] = [1, 0, 0, 0]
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
        self._prev_dist_grip_cube   = info["distance_grip_cube"]
        self._prev_dist_cube_target = info["distance_cube_target"]

        return observation, info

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
        arm_ctrl = self.data.ctrl[:4] + action[:4] * self.maximumAngle
        self.data.ctrl[:4] = np.clip(arm_ctrl, self.model.jnt_range[:4, 0], self.model.jnt_range[:4, 1])

        #Pince
        grip_ctrl = self.data.ctrl[self._grip_ctrl] + action[4] * self.maximumGripper
        self.data.ctrl[self._grip_ctrl] = np.clip(grip_ctrl, self._grip_range[0], self._grip_range[1])

        for _ in range(self.stepModel):
            mujoco.mj_step(self.model, self.data)

        # Retour standard de la bibliothèque
        observation = self._get_obs()
        info = self._get_info()
        cube_pos = self.data.qpos[self._cube_qpos : self._cube_qpos + 3]

        #Récompense
        # Progrès sur chaque distance, normalisé par la distance initiale
        # Calculés à chaque pas pour que les _prev_dist restent toujours à jour
        progress_approach = (self._prev_dist_grip_cube - info["distance_grip_cube"]) / self._init_dist_grip_cube
        progress_transport = (self._prev_dist_cube_target - info["distance_cube_target"]) / self._init_dist_cube_target
        
        reward = 0.0

        #On rapproche le bras du cube tant qu'il n'est pas saisi
        if not info["grasped"]:
            reward += 5*progress_approach

        #Première saisie de l'épisode donne un bonus
        if info["grasped"] and not self._was_grasped : 
            reward += 2
            self._was_grasped = True

        # Mise à jour des distances précédentes
        self._prev_dist_grip_cube = info["distance_grip_cube"]
        self._prev_dist_cube_target = info["distance_cube_target"]

        #Le cube est saisi et soulevé, on le rapproche de la cible
        if info["grasped"] and info["lifted"]:
            reward += 10*progress_transport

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
    