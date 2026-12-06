"""Écrit robot/pickplace_policy.npz : tout ce dont robot/pickplace_robot.py a besoin pour tourner sur le vrai bras.

    uv run python src/PickPlace/export_robot.py
    uv run python src/PickPlace/export_robot.py --model src/PickPlace/checkpoints/sac_pickplace.pt

Le robot n'a ni PyTorch ni MuJoCo. Le fichier contient donc, en tableaux numpy :
    - les poids de l'acteur (le critique ne sert qu'à l'entraînement) ;
    - la géométrie du bras, pour calculer où sont la pince et la caméra d'après les angles des servos ;
    - les constantes de env.py qui définissent les actions et le succès.
À refaire après chaque nouvel entraînement.
"""
import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch

import env as env_module
from env import PickPlaceEnv

JOINTS = ["Arm1_Joint", "Arm2_Joint", "Arm3_Joint", "Arm4_Joint", "Arm5_Joint"]


def rotation(quat):
    matrix = np.zeros(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def chain_points(pos, rot, axis, grip, q):
    """Position du bout de la pince, calculée comme le fera le robot (même formule que dans pickplace_robot.py)."""
    R, t = np.eye(3), np.zeros(3)
    for i in range(5):
        t = t + R @ pos[i]
        rotvec = np.zeros(9)
        quat = np.zeros(4)
        mujoco.mju_axisAngle2Quat(quat, axis[i], q[i])
        mujoco.mju_quat2Mat(rotvec, quat)
        R = R @ rot[i] @ rotvec.reshape(3, 3)
    return t + R @ grip


if __name__ == "__main__":
    root = Path(__file__).parent.parent.parent
    parser = argparse.ArgumentParser(description="Exporte la politique du pick & place pour le vrai bras")
    parser.add_argument("--model", type=str, default=str(Path(__file__).parent / "checkpoints" / "sac_pickplace.pt"))
    parser.add_argument("--out", type=str, default=str(root / "robot" / "pickplace_policy.npz"))
    args = parser.parse_args()

    environment = PickPlaceEnv()
    model, data = environment.model, environment.data

    # Chaîne socle -> Arm5_Link : place de chaque corps dans le précédent et axe de son articulation
    bodies = [model.jnt_bodyid[model.joint(j).id] for j in JOINTS]
    pos = model.body_pos[bodies].copy()
    rot = np.array([rotation(model.body_quat[b]) for b in bodies])
    axis = np.array([model.jnt_axis[model.joint(j).id] for j in JOINTS])
    # Le bout de la pince (grip_site) est fixe dans Arm5_Link
    grip_body = model.body("Gripping_point_Link")
    grip = grip_body.pos + rotation(grip_body.quat) @ model.site("grip_site").pos

    # Contrôle : la chaîne exportée doit donner le même bout de pince que MuJoCo
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.uniform(model.jnt_range[:5, 0], model.jnt_range[:5, 1])
        data.qpos[:5] = q
        mujoco.mj_kinematics(model, data)
        assert np.allclose(chain_points(pos, rot, axis, grip, q), data.site("grip_site").xpos, atol=1e-6), \
            "le bras n'est pas la chaîne simple socle -> Arm5_Link attendue"

    actor = torch.load(args.model, map_location="cpu")["actor"]
    if actor["hidden1.weight"].shape[1] != environment.observation_space.shape[0]:
        raise SystemExit(f"{args.model} n'a pas été entraîné avec la caméra du bras (observation de "
                         f"{actor['hidden1.weight'].shape[1]} valeurs au lieu de {environment.observation_space.shape[0]})")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        # acteur : deux couches cachées ReLU, puis les moyennes des actions (on ne garde pas les écarts-types)
        w1=actor["hidden1.weight"].numpy(), b1=actor["hidden1.bias"].numpy(),
        w2=actor["hidden2.weight"].numpy(), b2=actor["hidden2.bias"].numpy(),
        w3=actor["out.weight"].numpy()[:6], b3=actor["out.bias"].numpy()[:6],
        # géométrie du bras
        chain_pos=pos, chain_rot=rot, chain_axis=axis, grip=grip,
        camera=env_module.CAMERA_POSE, look=env_module.LOOK_POSES,
        release=environment.release, near=environment.near, smooth=environment.smooth,
        grip_still=environment.gripStill, grip_lead=environment.gripLead, grip_margin=environment.gripMargin,
        unseen_scale=environment.unseenScale, empty_angle=environment.emptyAngle,
        joint_range=np.vstack([model.jnt_range[:5], environment._grip_range]),
        # constantes de l'environnement
        max_angle=environment.maximumAngle, max_gripper=environment.maximumGripper,
        step_seconds=environment.stepModel * model.opt.timestep, max_decisions=environment.maxDecision,
        success_dist=environment.successDist, success_steps=environment.successSteps,
        lift_height=environment.liftHeight, cube_rest_z=environment.cubeRestZ,
        floor_z=model.geom("floor").pos[2], cube_half=model.geom_size[environment._cube_geom][0],
        spawn_x=environment.spawnX, spawn_y=environment.spawnY, spawn_radius=environment.spawnMaxRadius,
    )
    print(f"{args.model} -> {out} ({out.stat().st_size / 1000:.0f} ko)")
