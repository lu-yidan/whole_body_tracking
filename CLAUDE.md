# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

BeyondMimic is a humanoid motion tracking RL framework built on **Isaac Lab v2.1.0** (Isaac Sim 4.5.0). It trains policies for the Unitree G1 robot to track reference motions from datasets like LAFAN1 using PPO via `rsl_rl`. Motions are stored and fetched from a **WandB artifact registry**.

## Common Commands

All scripts must be run from the repo root with a Python interpreter that has Isaac Lab installed.

### Motion Preprocessing
```bash
# Convert a retargeted CSV motion to .npz and upload to WandB registry
python scripts/csv_to_npz.py --input_file {motion_name}.csv --input_fps 30 --output_name {motion_name} --headless
```

### Training
```bash
export WANDB_ENTITY=<your-org>
python scripts/rsl_rl/train.py --task=Tracking-Flat-G1-v0 \
  --registry_name <org>-org/wandb-registry-motions/<motion_name> \
  --headless --logger wandb \
  --log_project_name <project_name> --run_name <run_name>
```

### Evaluation / Play
```bash
# Load checkpoint from WandB run path
python scripts/rsl_rl/play.py --task=Tracking-Flat-G1-v0 --num_envs=2 \
  --wandb_path=<org>/<project>/<run_id> --device cuda:0 --headless

# Override the motion file at play time
python scripts/rsl_rl/play.py --task=Tracking-Flat-G1-v0 --num_envs=2 \
  --wandb_path=<org>/<project>/<run_id> --motion_file /path/to/motion.npz
```

`play.py` automatically exports the policy to ONNX at `logs/rsl_rl/<experiment>/exported/policy.onnx` with robot metadata embedded.

### Replay a motion
```bash
python scripts/replay_npz.py --registry_name=<org>-org/wandb-registry-motions/<motion_name>
```

## Registered Gym Environments

| Task ID | Config class | PPO config |
|---|---|---|
| `Tracking-Flat-G1-v0` | `G1FlatEnvCfg` | `G1FlatPPORunnerCfg` |
| `Tracking-Flat-G1-Wo-State-Estimation-v0` | `G1FlatWoStateEstimationEnvCfg` | `G1FlatPPORunnerCfg` |
| `Tracking-Flat-G1-Low-Freq-v0` | `G1FlatLowFreqEnvCfg` | `G1FlatLowFreqPPORunnerCfg` |

## Architecture

### MDP Structure (Isaac Lab Manager-Based)

The environment is a `ManagerBasedRLEnv` configured entirely through dataclass configs in `tracking_env_cfg.py`. Each MDP component delegates to functions in `source/.../tasks/tracking/mdp/`:

- **`commands.py`** — Core `MotionCommand(CommandTerm)` class. Loads the `.npz` motion file via `MotionLoader`, advances `time_steps` per env each step, computes reference body poses in world/base frame, and implements **adaptive sampling** (resampling episode start time proportionally to per-bin tracking error).
- **`rewards.py`** — DeepMimic-style exponential rewards comparing robot body positions, orientations, and velocities against the reference motion. Both global (anchor) and relative (body-to-body) terms.
- **`observations.py`** — Policy obs: motion command (reference joint pos/vel, phase), anchor pos/ori in base frame, base lin/ang vel, joint pos/vel, last action. Critic additionally receives privileged body pose information.
- **`events.py`** — Domain randomization: friction, joint default pos offsets, CoM randomization, push perturbations.
- **`terminations.py`** — Terminates on anchor position Z error > 0.25m, anchor orientation error > 0.8 rad, or end-effector body Z error > 0.25m.

### Config Inheritance Chain

```
TrackingEnvCfg (tracking_env_cfg.py)
  └── G1FlatEnvCfg (config/g1/flat_env_cfg.py)
        ├── G1FlatWoStateEstimationEnvCfg  (removes anchor_pos + base_lin_vel obs)
        └── G1FlatLowFreqEnvCfg            (halves decimation, adjusts reward/PPO)
```

`G1FlatEnvCfg` sets the robot (`G1_CYLINDER_CFG`), action scale (`G1_ACTION_SCALE`), and the 14 tracked body names (pelvis, hips, knees, ankles, torso, shoulders, elbows, wrists).

### Robot Config (`robots/g1.py`)

Actuator PD gains are derived from motor armature constants using a 10 Hz natural frequency / damping ratio of 2.0. Action scale for each joint is `0.25 * effort_limit / stiffness`. This keeps action units physically meaningful and roughly ±1 maps to ±25% of max torque.

### Motion File Format (`.npz`)

Keys: `fps`, `joint_pos`, `joint_vel`, `body_pos_w`, `body_quat_w`, `body_lin_vel_w`, `body_ang_vel_w`. Body data is indexed using `body_indexes` derived from the 14 tracked body names at load time.

### Training Runner (`utils/my_on_policy_runner.py`)

`MotionOnPolicyRunner` extends `rsl_rl`'s `OnPolicyRunner`. On each checkpoint save (when using WandB logger), it exports an ONNX policy with embedded metadata (joint names, stiffness/damping, action scale, body names) and uploads it to WandB.

### ONNX Export (`utils/exporter.py`)

`_OnnxMotionPolicyExporter` bakes the entire motion trajectory into the ONNX graph as constant tensors. The model takes `(obs, time_step)` as inputs and outputs `(actions, joint_pos, joint_vel, body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w)` — enabling the deployment controller to run entirely without Python.

## WandB Setup Notes

- Set `WANDB_ENTITY` to your **organization name** (not personal username).
- The registry collection must be named `"Motions"` with artifact type `"All Types"`.
- Motion artifact path format: `<org>-org/wandb-registry-motions/<motion_name>`.
- WandB run path format for `--wandb_path`: `<org>/<project>/<8-char-id>`.
