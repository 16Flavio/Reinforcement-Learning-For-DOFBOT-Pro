import time
import numpy as np
import mujoco, mujoco.viewer
from env import PickPlaceEnv

def deg_to_rad(deg):
    return deg*(np.pi/180)
def rad_to_deg(rad):
    return rad*(180/np.pi)

env = PickPlaceEnv()
print(f"environnement créé")
env.reset(seed=0)
model, data = env.model, env.data

# Pose du bras où la pince est devant le robot, au-dessus du sol (en radians)
ARM = [0, 0.5, 0.5, 0.4]

def hold_cube_on_grip():
    """Impose la position du cube sur grip_site (comme dans le test de la pince)."""
    data.qpos[env._cube_qpos:env._cube_qpos + 3] = data.site("grip_site").xpos
    data.qpos[env._cube_qpos + 3:env._cube_qpos + 7] = [1, 0, 0, 0]
    data.qvel[env._cube_qvel:env._cube_qvel + 6] = 0

def show(label):
    angles = " ".join(f"{rad_to_deg(a):.1f}" for a in data.qpos[:6])   # 4 servos, poignet, pince
    cube = data.qpos[env._cube_qpos:env._cube_qpos + 3]
    print(f"[{label}]")
    print(f"   angles (deg) : {angles}")
    print(f"   grip_site = {np.round(data.site('grip_site').xpos, 3)}   cube = {np.round(cube, 3)}")
    print(f"   grasped = {env._is_grasped()}   collision_bras = {env._arm_collision()}")

with mujoco.viewer.launch_passive(model, data) as v:

    step = 0
    while v.is_running():

        if step < 500:
            # Phase 1 : le bras prend la pose, pince ouverte
            data.ctrl[:4] = ARM
            data.ctrl[env._grip_ctrl] = 0.0
            mujoco.mj_step(model, data)
            if step % 100 == 0:
                show("phase 1 : pose, pince ouverte")

        elif step < 1500:
            # Phase 2 : cube tenu sur grip_site, la pince s'ouvre puis se ferme (à partir de 1000)
            hold_cube_on_grip()
            data.ctrl[env._grip_ctrl] = 0.0 if step < 1000 else -1.6
            mujoco.mj_step(model, data)
            if step % 100 == 0:
                show("phase 2 : cube tenu, " + ("pince ouverte" if step < 1000 else "pince qui se ferme"))

        elif step < 2500:
            # Phase 3 : on lâche le cube, la pince reste fermée : le cube est-il retenu ?
            data.ctrl[env._grip_ctrl] = -1.6
            mujoco.mj_step(model, data)
            if step % 100 == 0:
                show("phase 3 : cube relâché, pince fermée")

        else:
            # Phase 4 : on teste env.step() avec des actions nulles (le bras ne bouge pas)
            if step == 2500:
                env.reset(seed=1)
                print("\n--- phase 4 : env.step(), actions nulles ---")
            obs, r, term, trunc, info = env.step(np.zeros(6, dtype=np.float32))
            print(f"decision {env.decision:3d}  reward = {r:+.3f}  terminated = {term}  truncated = {trunc}")
            print(f"   {info}")
            if term or trunc or env.decision >= 30:
                step = -1                      # on recommence tout le cycle
                env.reset(seed=0)
            time.sleep(0.1)

        v.sync()
        if step < 2500:
            time.sleep(model.opt.timestep)     # temps réel pour les phases 1 à 3
        step += 1