# Quickstart Cheatsheet

## CSV 预处理与上传

通用命令（替换 `{motion_name}.csv` 与输出名）：
```bash
python scripts/csv_to_npz.py --input_file {motion_name}.csv --input_fps 30 --output_name {motion_name} --headless
```

示例（`fallAndGetUp2_subject2`）：
```bash
python scripts/csv_to_npz.py --input_file fallAndGetUp2_subject2.csv --input_fps 30 --output_name fallAndGetUp2_subject2 --headless
```

## 训练

通用模板（请先设置组织 team 为 `pndbotics`）：
```bash
export WANDB_ENTITY=pndbotics
python scripts/rsl_rl/train.py --task=Tracking-Flat-G1-v0 \
  --registry_name pndbotics-org/wandb-registry-motions/fallAndGetUp2_subject2 \
  --headless --logger wandb \
  --log_project_name <你的项目名> \
  --run_name <本次训练的run名>
```

示例（项目 `isaaclab`、run 名 `g1_fall_getup2_test`，跑在 `cuda:1`）：
```bash
export WANDB_ENTITY=pndbotics
python scripts/rsl_rl/train.py --task=Tracking-Flat-G1-v0 \
  --registry_name pndbotics-org/wandb-registry-motions/fallAndGetUp2_subject2 \
  --headless --logger wandb \
  --log_project_name isaaclab \
  --run_name g1_fall_getup2_test \
  --device cuda:1
```

## 回放

直接开可视化窗口（有显示/虚拟显示时，去掉 `--headless` 可渲染）：
```bash
python scripts/rsl_rl/play.py --task=Tracking-Flat-G1-v0 --num_envs=2 \
  --wandb_path=pndbotics/isaaclab/wi8svemr \
  --device cuda:0 \
  --disable_fabric \
  --headless
```

不开窗口但录视频（长视频示例，`video_length=4000` 步）：
```bash
python scripts/rsl_rl/play.py --task=Tracking-Flat-G1-v0 --num_envs=2 \
  --wandb_path=pndbotics/isaaclab/wi8svemr \
  --device cuda:0 \
  --video --video_length 4000 \
  --disable_fabric \
  --headless
```

