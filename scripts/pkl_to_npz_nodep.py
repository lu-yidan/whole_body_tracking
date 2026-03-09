"""Convert retargeted PKL files to Isaac Lab NPZ format WITHOUT Isaac Lab.

Only numpy + scipy are required.

BeyondMimic.py only reads three fields from the NPZ:
  joint_pos    [T, 29]     Isaac Lab joint order
  joint_vel    [T, 29]     Isaac Lab joint order
  body_quat_w  [T, 30, 4]  wxyz  — only index 9 (torso_link) is actually used

So we compute:
  joint_pos  = dof_pos reordered from MuJoCo → Isaac Lab (MUJOCO_TO_ISAAC)
  joint_vel  = finite-difference of joint_pos
  body_quat_w[:, 9] = torso orientation via pelvis + waist FK
  body_quat_w[:, others] = identity quaternion [1,0,0,0]

Usage
-----
  python scripts/pkl_to_npz_nodep.py \\
      --input_dir /home/ydlu/workspace/Switch4EAI/outputs/gvhmr_retargeted \\
      --output_dir /home/ydlu/workspace/Switch4EAI/outputs/gvhmr_retargeted
"""

import argparse
import pickle
from pathlib import Path

from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation as R

# ── Joint order mapping ────────────────────────────────────────────────────
# MuJoCo XML order  (limb-by-limb, 0-28):
#   0  left_hip_pitch     1  left_hip_roll     2  left_hip_yaw
#   3  left_knee          4  left_ankle_pitch  5  left_ankle_roll
#   6  right_hip_pitch    7  right_hip_roll    8  right_hip_yaw
#   9  right_knee        10  right_ankle_pitch 11  right_ankle_roll
#  12  waist_yaw         13  waist_roll        14  waist_pitch
#  15  left_shoulder_pitch … 21 left_wrist_yaw
#  22  right_shoulder_pitch … 28 right_wrist_yaw
#
# MUJOCO_TO_ISAAC[mj_i] = il_i  maps MuJoCo index → Isaac Lab index
MUJOCO_TO_ISAAC = np.array([
    0,  3,  6,  9, 13, 17,   # left leg
    1,  4,  7, 10, 14, 18,   # right leg
    2,  5,  8,               # waist
   11, 15, 19, 21, 23, 25, 27,  # left arm
   12, 16, 20, 22, 24, 26, 28,  # right arm
], dtype=np.int64)

# ISAAC_TO_MUJOCO[il_i] = mj_i  (used to reorder mujoco → isaac)
ISAAC_TO_MUJOCO = np.argsort(MUJOCO_TO_ISAAC).astype(np.int64)

# Index of torso_link in the 30-body list (PhysX order matches joint order:
# base=0, waist_yaw child=1, waist_roll child=…, waist_pitch child=torso=9)
NPZ_ANCHOR_IDX = 9

# MuJoCo joint indices for the three waist joints
MJ_WAIST_YAW   = 12
MJ_WAIST_ROLL  = 13
MJ_WAIST_PITCH = 14


def torso_quat_from_frame(pelvis_quat_wxyz: np.ndarray, dof_pos_mj: np.ndarray) -> np.ndarray:
    """Compute torso quaternion (wxyz) from pelvis orientation + waist joints.

    Kinematic chain (from g1 URDF):
        pelvis → waist_yaw (Z) → waist_roll (X) → waist_pitch (Y) → torso_link
    """
    waist_yaw   = float(dof_pos_mj[MJ_WAIST_YAW])
    waist_roll  = float(dof_pos_mj[MJ_WAIST_ROLL])
    waist_pitch = float(dof_pos_mj[MJ_WAIST_PITCH])

    q_wxyz = pelvis_quat_wxyz  # [w, x, y, z]
    R_pelvis      = R.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])  # xyzw
    R_waist_yaw   = R.from_euler("z", waist_yaw)
    R_waist_roll  = R.from_euler("x", waist_roll)
    R_waist_pitch = R.from_euler("y", waist_pitch)

    R_torso = R_pelvis * R_waist_yaw * R_waist_roll * R_waist_pitch
    xyzw = R_torso.as_quat()  # scipy returns xyzw
    return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float32)  # wxyz


def convert_pkl(pkl_path: Path, output_dir: Path, fps_override: Optional[int] = None) -> Path:
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    root_rot = np.array(data["root_rot"], dtype=np.float32)   # [T, 4] xyzw
    dof_pos  = np.array(data["dof_pos"],  dtype=np.float32)   # [T, 29] MuJoCo order
    fps      = fps_override or int(data.get("fps", 30))
    dt       = 1.0 / fps
    T        = dof_pos.shape[0]

    # ── joint_pos: reorder MuJoCo → Isaac Lab ─────────────────────────────
    # dof_pos columns are in MuJoCo order; Isaac Lab uses left-right interleaved
    # joint_pos_il[t, MUJOCO_TO_ISAAC[mj_i]] = dof_pos[t, mj_i]
    joint_pos = np.zeros((T, 29), dtype=np.float32)
    for mj_i in range(29):
        joint_pos[:, MUJOCO_TO_ISAAC[mj_i]] = dof_pos[:, mj_i]

    # ── joint_vel: central finite difference ──────────────────────────────
    joint_vel = np.gradient(joint_pos, dt, axis=0).astype(np.float32)

    # ── body_quat_w: only torso (index 9) matters ─────────────────────────
    # pelvis_quat from root_rot is in xyzw; convert to wxyz
    pelvis_quat_wxyz = np.column_stack([
        root_rot[:, 3],  # w
        root_rot[:, 0],  # x
        root_rot[:, 1],  # y
        root_rot[:, 2],  # z
    ]).astype(np.float32)

    body_quat_w = np.zeros((T, 30, 4), dtype=np.float32)
    body_quat_w[:, :, 0] = 1.0  # identity [1,0,0,0] for unused bodies

    for t in range(T):
        body_quat_w[t, NPZ_ANCHOR_IDX] = torso_quat_from_frame(
            pelvis_quat_wxyz[t], dof_pos[t]
        )

    # ── Save ──────────────────────────────────────────────────────────────
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / (pkl_path.stem + ".npz")
    np.savez(
        out_path,
        fps=np.array([fps]),
        joint_pos=joint_pos,
        joint_vel=joint_vel,
        body_pos_w=np.zeros((T, 30, 3), dtype=np.float32),
        body_quat_w=body_quat_w,
        body_lin_vel_w=np.zeros((T, 30, 3), dtype=np.float32),
        body_ang_vel_w=np.zeros((T, 30, 3), dtype=np.float32),
    )
    print(f"[pkl→npz]  {pkl_path.name}  →  {out_path}  ({T} frames @ {fps} fps)")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Batch convert retargeted PKL → Isaac Lab NPZ (no Isaac Lab needed).")
    parser.add_argument(
        "--input_dir", type=str,
        default="/home/ydlu/workspace/Switch4EAI/outputs/gvhmr_retargeted",
    )
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--fps", type=int, default=None, help="Override FPS (default: from PKL)")
    args = parser.parse_args()

    input_dir  = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    pkl_files = sorted(input_dir.rglob("*.pkl"))
    if not pkl_files:
        print(f"No PKL files found under {input_dir}")
        return

    print(f"Found {len(pkl_files)} PKL file(s)\n")
    for pkl_path in pkl_files:
        rel       = pkl_path.relative_to(input_dir)
        out_subdir = output_dir / rel.parent
        convert_pkl(pkl_path, out_subdir, fps_override=args.fps)

    print("\nDone.")


if __name__ == "__main__":
    main()
