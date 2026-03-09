# Scripts

## Motion Preprocessing Pipeline

Converting raw MoCap/retargeted data into the Isaac Lab NPZ format used for training and deployment.

### Two paths to NPZ

```
PKL (gvhmr_retargeted)
  │
  ├─ pkl_to_npz_nodep.py ──────────────────────────▶ Isaac Lab NPZ   (no Isaac Lab needed)
  │    pure numpy + scipy, FK for torso via waist joints              fast, for deployment use
  │
  └─ pkl_to_npz.py ──▶ CSV ──▶ csv_to_npz.py ──▶ Isaac Lab NPZ ──▶ WandB registry
       pure numpy          requires Isaac Lab                         full body states, for training
```

Use `pkl_to_npz_nodep.py` for deployment (BeyondMimic only reads `joint_pos`, `joint_vel`,
and `body_quat_w[:, 9]`).  Use the CSV path when you need the full 30-body state for training.

---

## Motion Data Formats

### PKL — raw retargeted data

Output of the GVHMR retargeting pipeline.

| Field | Shape | Notes |
|---|---|---|
| `fps` | scalar | Frame rate (typically 30) |
| `root_pos` | [T, 3] | Pelvis world position (xyz) |
| `root_rot` | [T, 4] | Pelvis quaternion **xyzw** |
| `dof_pos` | [T, 29] | Joint angles, **MuJoCo order** |
| `local_body_pos` | [T, 38, 3] | Local-frame body positions (unused downstream) |
| `link_body_list` | [38] | Body name list (unused downstream) |

### CSV — intermediate format for csv_to_npz.py

36 columns, no header:

```
root_pos(3)  |  root_rot_xyzw(4)  |  dof_pos(29)
```

Joint order: **MuJoCo order** (passed through from PKL unchanged).

### NPZ — Isaac Lab format (training & deployment)

| Field | Shape | Notes |
|---|---|---|
| `fps` | [1] | Frame rate (50 after resampling, or 30 from nodep path) |
| `joint_pos` | [T, 29] | Joint angles, **Isaac Lab order** |
| `joint_vel` | [T, 29] | Joint velocities, **Isaac Lab order** |
| `body_pos_w` | [T, 30, 3] | World-frame body positions |
| `body_quat_w` | [T, 30, 4] | World-frame body quaternions **wxyz**; index 9 = torso_link |
| `body_lin_vel_w` | [T, 30, 3] | World-frame body linear velocities |
| `body_ang_vel_w` | [T, 30, 3] | World-frame body angular velocities |

---

## Joint Ordering

### MuJoCo order (XML / real robot motor_state)

Joints are grouped by limb, 0–28:

```
 0  left_hip_pitch      1  left_hip_roll      2  left_hip_yaw
 3  left_knee           4  left_ankle_pitch   5  left_ankle_roll
 6  right_hip_pitch     7  right_hip_roll     8  right_hip_yaw
 9  right_knee         10  right_ankle_pitch  11  right_ankle_roll
12  waist_yaw          13  waist_roll         14  waist_pitch
15  left_shoulder_pitch  16  left_shoulder_roll  17  left_shoulder_yaw
18  left_elbow           19  left_wrist_roll     20  left_wrist_pitch   21  left_wrist_yaw
22  right_shoulder_pitch 23  right_shoulder_roll 24  right_shoulder_yaw
25  right_elbow          26  right_wrist_roll    27  right_wrist_pitch  28  right_wrist_yaw
```

### Isaac Lab order (PhysX / NPZ joint_pos)

Left-right interleaved, following PhysX joint index order:

```
 0  left_hip_pitch      1  right_hip_pitch
 2  left_hip_yaw        3  right_hip_yaw
 4  left_hip_roll       5  right_hip_roll
 6  left_knee           7  right_knee
 8  waist_yaw           9  left_ankle_pitch   10  right_ankle_pitch
11  left_ankle_roll    12  right_ankle_roll
13  waist_roll         14  waist_pitch
15  left_shoulder_pitch  16  right_shoulder_pitch
17  left_shoulder_roll   18  right_shoulder_roll
19  left_shoulder_yaw    20  right_shoulder_yaw
21  left_elbow           22  right_elbow
23  left_wrist_roll      24  right_wrist_roll
25  left_wrist_pitch     26  right_wrist_pitch
27  left_wrist_yaw       28  right_wrist_yaw
```

### Mapping

```python
# MUJOCO_TO_ISAAC[mj_i] = il_i
MUJOCO_TO_ISAAC = [0,3,6,9,13,17, 1,4,7,10,14,18, 2,5,8, 11,15,19,21,23,25,27, 12,16,20,22,24,26,28]
ISAAC_TO_MUJOCO = argsort(MUJOCO_TO_ISAAC)

isaac_array  = mujoco_array[ISAAC_TO_MUJOCO]  # MuJoCo → Isaac Lab
mujoco_array = isaac_array[MUJOCO_TO_ISAAC]   # Isaac Lab → MuJoCo
```

### Where each order appears

```
PKL.dof_pos       (MuJoCo order)
CSV               (MuJoCo order)
NPZ.joint_pos     (Isaac Lab order)  ← training obs + BeyondMimic input
real robot / MuJoCo motor commands   (MuJoCo order)
```

---

## Scripts Reference

### `pkl_to_npz_nodep.py` — PKL → Isaac Lab NPZ (no Isaac Lab)

Converts PKL files directly to deployment-ready NPZ using pure numpy + scipy.
Computes `joint_pos`/`joint_vel` by reordering + finite-difference, and derives
`body_quat_w[:, 9]` (torso orientation) via waist-joint FK.

```bash
# Convert all PKL files under gvhmr_retargeted, output alongside originals
python scripts/pkl_to_npz_nodep.py \
    --input_dir /home/ydlu/workspace/Switch4EAI/outputs/gvhmr_retargeted \
    --output_dir /home/ydlu/workspace/Switch4EAI/outputs/gvhmr_retargeted

# Output to a separate directory
python scripts/pkl_to_npz_nodep.py \
    --input_dir /home/ydlu/workspace/Switch4EAI/outputs/gvhmr_retargeted \
    --output_dir /tmp/motions

# Override FPS (default: read from PKL)
python scripts/pkl_to_npz_nodep.py \
    --input_dir /home/ydlu/workspace/Switch4EAI/outputs/gvhmr_retargeted \
    --output_dir /tmp/motions \
    --fps 30
```

---

### `pkl_to_npz.py` — Batch PKL → CSV (step 1 of training pipeline)

Converts PKL files to CSV format compatible with `csv_to_npz.py`.
Does **not** require Isaac Lab.

```bash
# PKL → CSV only
python scripts/pkl_to_npz.py \
    --input_dir /home/ydlu/workspace/Switch4EAI/outputs/gvhmr_retargeted \
    --output_dir /tmp/motions

# PKL → CSV → NPZ in one command (requires Isaac Lab environment)
python scripts/pkl_to_npz.py \
    --input_dir /home/ydlu/workspace/Switch4EAI/outputs/gvhmr_retargeted \
    --output_dir /tmp/motions \
    --to_npz --headless
```

Subdirectory structure under `--input_dir` is preserved in `--output_dir`.

---

### `csv_to_npz.py` — CSV → Isaac Lab NPZ + WandB upload (step 2 of training pipeline)

Loads a CSV into Isaac Sim, drives the robot through the motion, records full
30-body state, saves as NPZ, and uploads to the WandB motion registry.
**Requires Isaac Lab environment.**

```bash
python scripts/csv_to_npz.py \
    --input_file /tmp/motions/lay_up/lay_up_poses.csv \
    --input_fps 30 \
    --output_name lay_up_poses \
    --headless
```

The artifact is registered as `wandb-registry-motions/<output_name>` and can be
referenced in training via `--registry_name <org>-org/wandb-registry-motions/lay_up_poses`.

---

### `replay_npz.py` — Visualise an NPZ motion in Isaac Sim

```bash
python scripts/replay_npz.py \
    --registry_name <org>-org/wandb-registry-motions/<motion_name>
```

---

### `upload_npz.py` — Manually upload an NPZ to WandB

One-off helper to upload an existing `.npz` to the registry without re-running
Isaac Sim. Edit `COLLECTION_NAME` and the file path inside the script before running.

```bash
python scripts/upload_npz.py
```

---

### `check_wandb_permissions.py` — Diagnose WandB access

```bash
python scripts/check_wandb_permissions.py
```

---

### `rsl_rl/train.py` and `rsl_rl/play.py`

See the top-level `CLAUDE.md` for training and evaluation commands.

---

### `pkl_to_csv.py` *(deprecated)*

Legacy one-off script hardcoded to a single PKL path. Use `pkl_to_npz.py` instead.
