"""Batch convert retargeted PKL files to CSV and/or Isaac Lab NPZ.

PKL format (from gvhmr_retargeted):
  fps:           scalar int
  root_pos:      [T, 3]   world position (xyz)
  root_rot:      [T, 4]   world quaternion (xyzw)
  dof_pos:       [T, 29]  joint positions (MuJoCo order)
  local_body_pos:[T, 38, 3]
  link_body_list:[38]

CSV format produced (compatible with csv_to_npz.py):
  36 columns: root_pos(3) + root_rot_xyzw(4) + dof_pos(29)

Isaac Lab NPZ format (produced by csv_to_npz.py, requires Isaac Lab):
  fps, joint_pos, joint_vel, body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w

Usage
-----
# Step 1: PKL → CSV only (no Isaac Lab required)
python scripts/pkl_to_npz.py \\
    --input_dir /home/ydlu/workspace/Switch4EAI/outputs/gvhmr_retargeted \\
    --output_dir /tmp/motions

# Step 2: CSV → Isaac Lab NPZ (requires Isaac Lab, run separately per file)
python scripts/csv_to_npz.py \\
    --input_file /tmp/motions/lay_up/lay_up_poses.csv \\
    --input_fps 30 \\
    --output_name lay_up_poses \\
    --headless

# Or do both steps in one command (--to_npz flag, requires Isaac Lab environment):
python scripts/pkl_to_npz.py \\
    --input_dir /home/ydlu/workspace/Switch4EAI/outputs/gvhmr_retargeted \\
    --output_dir /tmp/motions \\
    --to_npz --headless
"""

import argparse
import pickle
import subprocess
import sys
from pathlib import Path

from typing import Optional

import numpy as np
import pandas as pd


def load_pkl(pkl_path: Path) -> dict:
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


def pkl_to_csv(pkl_path: Path, output_dir: Path, fps_override: Optional[int] = None) -> "tuple[Path, int]":
    """Convert a single PKL file to CSV. Returns (csv_path, fps)."""
    data = load_pkl(pkl_path)

    root_pos = np.array(data["root_pos"], dtype=np.float32)   # [T, 3]
    root_rot = np.array(data["root_rot"], dtype=np.float32)   # [T, 4] xyzw
    dof_pos  = np.array(data["dof_pos"],  dtype=np.float32)   # [T, 29]
    fps      = fps_override or int(data.get("fps", 30))

    T = root_pos.shape[0]
    assert root_pos.shape == (T, 3),  f"Unexpected root_pos shape: {root_pos.shape}"
    assert root_rot.shape == (T, 4),  f"Unexpected root_rot shape: {root_rot.shape}"
    assert dof_pos.shape  == (T, 29), f"Unexpected dof_pos shape: {dof_pos.shape}"

    # csv_to_npz.py expects: root_pos(3) + root_rot_xyzw(4) + dof_pos(29) = 36 cols
    motion = np.concatenate([root_pos, root_rot, dof_pos], axis=1)

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / (pkl_path.stem + ".csv")
    pd.DataFrame(motion).to_csv(csv_path, index=False, header=False)

    print(f"[pkl→csv]  {pkl_path}  →  {csv_path}  ({T} frames @ {fps} fps)")
    return csv_path, fps


def run_csv_to_npz(csv_path: Path, fps: int, output_name: str, extra_args: "list[str]") -> None:
    """Run csv_to_npz.py via subprocess (requires Isaac Lab environment)."""
    script = Path(__file__).parent / "csv_to_npz.py"
    cmd = [
        sys.executable, str(script),
        "--input_file",  str(csv_path),
        "--input_fps",   str(fps),
        "--output_name", output_name,
    ] + extra_args
    print(f"[csv→npz]  Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(
        description="Batch convert retargeted PKL files to CSV (and optionally Isaac Lab NPZ).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--input_dir", type=str,
        default="/home/ydlu/workspace/Switch4EAI/outputs/gvhmr_retargeted",
        help="Root directory containing PKL files (searched recursively). Default: gvhmr_retargeted",
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Output directory for CSV files (subdirectory structure preserved).",
    )
    parser.add_argument(
        "--fps", type=int, default=None,
        help="Override input FPS for all files (default: read from PKL, fallback 30).",
    )
    parser.add_argument(
        "--to_npz", action="store_true",
        help="Also run csv_to_npz.py for each CSV to produce Isaac Lab NPZ (requires Isaac Lab).",
    )
    # Forward any remaining args to csv_to_npz.py (e.g. --headless --device cuda:0)
    args, extra_args = parser.parse_known_args()

    input_dir  = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    pkl_files = sorted(input_dir.rglob("*.pkl"))
    if not pkl_files:
        print(f"No PKL files found under {input_dir}")
        return

    print(f"Found {len(pkl_files)} PKL file(s) under {input_dir}\n")

    for pkl_path in pkl_files:
        # Preserve subdirectory structure relative to input_dir
        rel       = pkl_path.relative_to(input_dir)
        out_subdir = output_dir / rel.parent

        csv_path, fps = pkl_to_csv(pkl_path, out_subdir, fps_override=args.fps)

        if args.to_npz:
            run_csv_to_npz(csv_path, fps, pkl_path.stem, extra_args)

    print(f"\nDone. Output written to {output_dir}")

    if not args.to_npz:
        print("\nTo produce Isaac Lab NPZ files, re-run with --to_npz --headless,")
        print("or manually run for each CSV:")
        print("  python scripts/csv_to_npz.py \\")
        print(f"    --input_file {output_dir}/<motion>.csv \\")
        print("    --input_fps <fps> \\")
        print("    --output_name <motion_name> \\")
        print("    --headless")


if __name__ == "__main__":
    main()
