# CCoL+

CCoL+ is a multimodal diffusion-policy codebase for autonomous carotid ultrasound scanning. It extends a DP3-style 3D diffusion policy with language, ultrasound image, force/wrench, point-cloud, and robot-state inputs, plus cross-modal fusion, temporal smoothing, and a discontinuity penalty used by the final CCoL+ model.

This repository contains source code, configuration files, data-conversion utilities, training launchers, and evaluation/visualization scripts. Datasets, checkpoints, experiment logs, generated figures, and local calibration outputs are intentionally not included.

## 🖼 Figures

<p align="center">
  <img src="fig/models3_compressed2.png" alt="CCoL+ model overview" width="92%">
</p>

<p align="center"><sub>CCoL+ multimodal policy overview.</sub></p>

<p align="center">
  <img src="fig/phantom_us_comparison_compressed.png" alt="Carotid phantom ultrasound comparison" width="92%">
</p>

<p align="center"><sub>Carotid phantom and ultrasound observation comparison.</sub></p>

<p align="center">
  <img src="fig/carotid_traj_perframe.png" alt="Per-frame trajectory quality curves" width="92%">
</p>

<p align="center"><sub>Per-frame trajectory quality curves.</sub></p>

## 🗂 Repository Layout

```text
CCoL_plus/
├── carotid_3da/
│   ├── train.py
│   └── diffusion_policy_3d/
│       ├── config/
│       │   ├── dp3.yaml
│       │   └── task/carotid.yaml
│       ├── dataset/carotid_dataset.py
│       ├── model/
│       │   ├── common/
│       │   ├── vision/
│       │   └── Vim/
│       └── policy/dp3.py
├── scripts/
│   ├── convert_carotid_data.py
│   ├── eval_task_aligned_metrics.py
│   ├── eval_extended_metrics.py
│   ├── eval_per_phase.py
│   ├── eval_corruption.py
│   ├── eval_imagemetrics.py
│   └── viz/
├── fig/
├── third_party/
├── visualizer/
├── INSTALL.md
├── LICENSE
└── README.md
```

## ⚙️ Environment

Create a Python environment following `INSTALL.md`, then install the local package:

```bash
cd carotid_3da
pip install -e .
cd ..
```

The project was developed with PyTorch, Hydra/OmegaConf, zarr, Open3D, diffusers, transformers, and the DP3 third-party dependencies included under `third_party/`.

## 📦 Data Preparation

Raw demonstrations are converted to zarr format before training:

```bash
python scripts/convert_carotid_data.py \
  --data_dir /path/to/raw/carotid/demos \
  --save_path /path/to/output/carotid_demo.zarr \
  --calib_yaml /path/to/calibration.yaml \
  --us_img_h 224 \
  --us_img_w 224
```

Expected zarr keys include:

```text
data/point_cloud  (T, 1024, 6)
data/state        (T, 7)
data/action       (T, 13), using the first 7 pose dimensions for policy training
data/wrench       (T, 6)
data/us_img       (T, H, W, 3)
meta/episode_ends (N,)
```

## 🚀 Training

Run training from the package directory:

```bash
cd carotid_3da
```

DP3 baseline:

```bash
python train.py \
  --config-name=dp3 \
  task=carotid \
  task.dataset.zarr_path=/path/to/carotid_demo.zarr \
  policy.use_language=false \
  policy.use_us_img=false \
  policy.use_wrench=false \
  policy.use_cross_attn=false \
  policy.use_ode=false
```

DP3 with ultrasound:

```bash
python train.py \
  --config-name=dp3 \
  task=carotid \
  task.dataset.zarr_path=/path/to/carotid_demo.zarr \
  policy.use_us_img=true \
  policy.us_backbone=vim_tiny
```

CCoL+ without the discontinuity penalty:

```bash
python train.py \
  --config-name=dp3 \
  task=carotid \
  task.dataset.zarr_path=/path/to/carotid_demo.zarr \
  policy.use_language=true \
  policy.use_us_img=true \
  policy.use_wrench=true \
  policy.use_cross_attn=true \
  policy.use_ode=true \
  policy.use_discontinuity_penalty=false
```

Final CCoL+:

```bash
python train.py \
  --config-name=dp3 \
  task=carotid \
  task.dataset.zarr_path=/path/to/carotid_demo.zarr \
  policy.use_language=true \
  policy.use_us_img=true \
  policy.use_wrench=true \
  policy.use_cross_attn=true \
  policy.use_ode=true \
  policy.use_discontinuity_penalty=true \
  policy.discontinuity_loss_weight=0.01
```

Force-diagnostic variants can be launched by enabling wrench input and adjusting the force/ODE/CFG switches in `carotid_3da/diffusion_policy_3d/config/dp3.yaml`.

## 📊 Evaluation

The main evaluation scripts expect a trained checkpoint, a validation zarr, and the same task configuration used during training. Update script-level paths or pass command-line arguments where supported.

```bash
python scripts/eval_task_aligned_metrics.py
python scripts/eval_extended_metrics.py
python scripts/eval_per_phase.py
python scripts/eval_corruption.py
python scripts/eval_imagemetrics.py
```

Common reported metrics include position error, PTFR, jerk, velocity fluctuation, speed ratio, per-phase performance, image-quality proxies, and corruption robustness.

## 💾 Checkpoints and Data

This repository does not include:

- raw robot/ultrasound demonstrations
- zarr datasets
- model checkpoints
- pretrained backbone checkpoints
- generated figures, logs, or wandb outputs

Place local datasets and checkpoints outside the repository, then reference them through Hydra overrides or script arguments.

## 🧰 Hardware

| Device | Model |
| --- | --- |
| Robot | Franka Emika Panda (7-DoF) |
| Camera | Intel RealSense L515 (RGB-D) |
| End effector | Ultrasound probe |
| Training GPU | NVIDIA GeForce RTX 5090 |

## 🙏 Acknowledgements

This project builds on [3D Diffusion Policy (DP3)](https://github.com/YanjieZe/3D-Diffusion-Policy) and [Vision Mamba (Vim)](https://github.com/hustvl/Vim). See `LICENSE`, `INSTALL.md`, and the license files under `third_party/` for dependency-specific terms.
