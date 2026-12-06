"""Pick & place écrit à la main (sans apprentissage), qui sert à fabriquer les états de départ de l'entraînement.

    uv run python src/PickPlace/expert.py                 # écrit src/PickPlace/starts.npy
    uv run python src/PickPlace/expert.py --render        # montre un épisode dans le viewer, sans rien écrire

Le script calcule les angles des servos qui amènent la pince au-dessus du cube, descend, ferme, lève, transporte,
pose et ouvre. Il triche : il lit la position exacte du cube et utilise le modèle du bras, ce que l'agent n'a pas.
On garde les états traversés par les épisodes réussis : pendant l'entraînement, env.py fait démarrer une partie
des épisodes depuis l'un d'eux (curriculum inverse). L'agent n'imite pas le script, il n'en voit aucune action.
"""
import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

from env import PickPlaceEnv


class EpisodeOver(Exception):
    pass


class Expert:

    def __init__(self, on_step=None):
        self.env = PickPlaceEnv()
        self.env.smooth = 0.0                      # l'expert calcule déjà des gestes continus : pas de lissage de ses actions
        self.model = self.env.model
        self.scratch = mujoco.MjData(self.model)   # copie de la simulation pour essayer des poses sans bouger le bras
        self.low, self.high = self.model.jnt_range[:4, 0], self.model.jnt_range[:4, 1]
        self.rng = np.random.default_rng(0)
        self.on_step = on_step                     # appelée après chaque décision (enregistrement, affichage)

    def _pose(self, angles, wrist=None):
        """Place la copie de la simulation dans la pose demandée (servos 1 à 4, et le servo 5 s'il est donné)."""
        self.scratch.qpos[:] = self.env.data.qpos
        self.scratch.qpos[:4] = angles
        if wrist is not None:
            self.scratch.qpos[4] = wrist
        mujoco.mj_kinematics(self.model, self.scratch)

    def _arm_angles(self, point, start):
        """Angles des servos 1 à 4 qui amènent le bout de la pince sur le point, pince vers le bas."""
        def error(angles):
            self._pose(angles)
            axis = self.scratch.body("Arm5_Link").xmat.reshape(3, 3)[:, 1]   # axe de la pince
            # l'écart de position compte beaucoup plus que la verticalité de la pince
            return np.r_[(self.scratch.site("grip_site").xpos - point) * 50, 0.05 * (axis[2] + 1)]

        # Plusieurs départs : la recherche peut s'arrêter sur une mauvaise pose
        starts = [np.clip(start, self.low, self.high)] + [self.rng.uniform(self.low, self.high) for _ in range(12)]
        solutions = [least_squares(error, s, bounds=(self.low, self.high)) for s in starts]
        solutions = [s for s in solutions if np.linalg.norm(s.fun[:3]) < 0.25] or solutions   # à moins de 5 mm du point
        # Parmi les bonnes poses, la plus proche de la pose actuelle
        return min(solutions, key=lambda s: s.cost + 0.002 * np.sum((s.x - start) ** 2)).x

    def _wrist_angle(self, angles, cube_angle):
        """Angle du servo 5 qui met les doigts parallèles à deux faces du cube (à un quart de tour près)."""
        best_cost, best_wrist = None, 0.0
        for wrist in np.linspace(-np.pi / 2, np.pi / 2, 181):
            self._pose(angles, wrist)
            jaw = self.scratch.body("Arm5_Link").xmat.reshape(3, 3)[:, 0]    # direction d'ouverture des doigts
            cost = 1 - np.cos(4 * (np.arctan2(jaw[1], jaw[0]) - cube_angle)) + 0.02 * abs(wrist)
            if best_cost is None or cost < best_cost:
                best_cost, best_wrist = cost, wrist
        return best_wrist

    def _step(self, action):
        _, reward, terminated, truncated, self.info = self.env.step(action)
        self.episode_return += reward
        if self.on_step is not None:
            self.on_step(self.env)
        if terminated or truncated:
            raise EpisodeOver

    def _hold(self, gripper, decisions):
        """Bras immobile ; gripper = 1 ouvre la pince, -1 la ferme, 0 la laisse."""
        for _ in range(decisions):
            self._step(np.r_[np.zeros(5), gripper])

    def _go_to(self, point, gripper, align=False):
        """Amène le bout de la pince sur le point ; align tourne aussi le poignet face au cube."""
        ctrl = self.env._command  # les consignes demandées (data.ctrl les reçoit avec retard)
        angles = self._arm_angles(np.asarray(point, float), ctrl[:4].copy())
        goal = np.r_[angles, self._wrist_angle(angles, self.cube_angle) if align else ctrl[4]]
        for _ in range(45):
            self._step(np.r_[np.clip((goal - ctrl[:5]) / self.env.maximumAngle, -1, 1), gripper])
            if np.abs(goal - ctrl[:5]).max() < 1e-4:
                break
        self._hold(gripper, 2)   # le bras finit d'arriver

    def run(self, seed):
        """Joue un épisode complet. Renvoie (succès, retour de l'épisode)."""
        env = self.env
        env.reset(seed=seed)
        self.episode_return, self.info = 0.0, None

        cube = env.data.qpos[env._cube_qpos:env._cube_qpos + 3].copy()
        target = env._target_location.astype(float)
        axis = env.data.body("cube").xmat.reshape(3, 3)[:, 0]
        self.cube_angle = np.arctan2(axis[1], axis[0])

        try:
            self._go_to(cube + [0, 0, 0.08], 1, align=True)     # au-dessus du cube, pince ouverte
            self._go_to(cube + [0, 0, 0.005], 1, align=True)    # descente
            self._hold(-1, 10)                                  # fermeture
            self._go_to(cube + [0, 0, 0.07], -1)                # levée
            self._go_to(target + [0, 0, 0.07], -1)              # transport
            self._go_to(target + [0, 0, 0.006], -1)             # pose
            self._hold(1, 8)                                    # ouverture
            self._hold(0, 10)                                   # attente : le cube doit rester 5 décisions sur la cible
        except EpisodeOver:
            pass
        return bool(self.info["success"]), self.episode_return


def collect(seeds):
    """États traversés par les épisodes réussis de ces graines (lancé dans un processus par paquet de graines)."""
    episode = []
    expert = Expert(on_step=lambda env: episode.append(env._get_state()))
    states, successes = [], 0
    for seed in seeds:
        episode.clear()
        success, _ = expert.run(seed)
        if success:
            successes += 1
            states += episode[:-6]   # on retire la fin, où le cube est déjà déposé : il n'y a plus rien à apprendre
    return states, successes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pick & place écrit à la main : états de départ pour l'entraînement")
    parser.add_argument("--episodes", type=int, default=400)
    parser.add_argument("--seed", type=int, default=70_000, help="graine du premier épisode")
    parser.add_argument("--out", type=str, default=str(Path(__file__).parent / "starts.npy"))
    parser.add_argument("--render", action="store_true", help="montre un épisode dans le viewer au lieu d'écrire le fichier")
    args = parser.parse_args()

    if args.render:
        import mujoco.viewer

        def show(env):
            viewer.sync()
            time.sleep(env.stepModel * env.model.opt.timestep)

        expert = Expert(on_step=show)
        with mujoco.viewer.launch_passive(expert.model, expert.env.data) as viewer:
            success, episode_return = expert.run(args.seed)
            print(f"succès {success} | retour {episode_return:.2f}")
            time.sleep(2)
    else:
        workers = os.cpu_count()
        seeds = np.arange(args.seed, args.seed + args.episodes)
        with Pool(workers) as pool:
            results = pool.map(collect, [chunk.tolist() for chunk in np.array_split(seeds, workers)])

        states = np.array([state for chunk_states, _ in results for state in chunk_states])
        np.save(args.out, states)
        print(f"{sum(n for _, n in results)}/{args.episodes} épisodes réussis | {len(states)} états écrits dans {args.out}")
