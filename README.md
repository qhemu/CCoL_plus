# CCoL+

CCoL+ is a multimodal policy codebase for autonomous carotid ultrasound scanning. It combines language, ultrasound image, force/wrench, point-cloud, and robot-state inputs with cross-modal fusion, temporal smoothing, and a discontinuity penalty.

This repository contains source code, configuration files, data-conversion utilities, training launchers, and evaluation/visualization scripts. Datasets, checkpoints, experiment logs, generated figures, and local calibration outputs are intentionally not included.

## 🖼 Figures

<p align="center">
  <img src="fig/models3_compressed2.png" alt="CCoL+ model overview" width="92%">
</p>

<p align="center"><sub>CCoL+ multimodal policy overview.</sub></p>


## 🗂 Repository Layout

```text
CCoL-plus/
├── train.py
├── ccolplus/
│   ├── config/
│   │   ├── ccolplus.yaml
│   │   └── task/carotid.yaml
│   ├── dataset/carotid_dataset.py
│   ├── model/
│   │   ├── common/
│   │   ├── diffusion/
│   │   └── vision/
│   └── policy/ccolplus_policy.py
├── scripts/
│   ├── convert_carotid_data.py
│   ├── eval_task_aligned_metrics.py
│   ├── eval_extended_metrics.py
│   ├── eval_per_phase.py
│   ├── eval_corruption.py
│   ├── eval_imagemetrics.py
├── fig/
├── visualizer/
├── setup.py
├── INSTALL.md
├── LICENSE
└── README.md
```

## ⚙️ Environment

Create a Python environment following `INSTALL.md`, then install the local package:

```bash
pip install -e .
```

The project was developed with PyTorch, Hydra/OmegaConf, zarr, Open3D, diffusers, and transformers.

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

CCoL+ baseline:

```bash
python train.py \
  --config-name=ccolplus \
  task=carotid \
  task.dataset.zarr_path=/path/to/carotid_demo.zarr \
  policy.use_language=false \
  policy.use_us_img=false \
  policy.use_wrench=false \
  policy.use_cross_attn=false \
  policy.use_ode=false
```

CCoL+ with ultrasound:

```bash
python train.py \
  --config-name=ccolplus \
  task=carotid \
  task.dataset.zarr_path=/path/to/carotid_demo.zarr \
  policy.use_us_img=true \
  policy.us_backbone=vim_tiny
```

CCoL+ without the discontinuity penalty:

```bash
python train.py \
  --config-name=ccolplus \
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
  --config-name=ccolplus \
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

Force-diagnostic variants can be launched by enabling wrench input and adjusting the force/ODE/CFG switches in `ccolplus/config/ccolplus.yaml`.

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


## 🧰 Hardware

| Device | Model |
| --- | --- |
| Robot | Franka Emika Panda (7-DoF) |
| Camera | Intel RealSense L515 (RGB-D) |
| End effector | Ultrasound probe |

## 🙏 Acknowledgements

This project builds on ideas and components from [3D Diffusion Policy](https://github.com/YanjieZe/3D-Diffusion-Policy) and [Vision Mamba (Vim)](https://github.com/hustvl/Vim). See `LICENSE` and `INSTALL.md` for dependency and usage notes.


## 📝 Citation
If you find our work useful, please consider citing:
'''
@inproceedings{qi2026continuous,
  title={Continuous vision-language-action co-learning with semantic-physical alignment for behavioral cloning},
  author={Qi, Xiuxiu and Yang, Yu and Cao, Jiannong and Bai, Luyao and Fan, Chongshan and Cao, Chengtai and Wang, Hongpeng},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={40},
  number={29},
  pages={24900--24908},
  year={2026}
}
'''
📢 Note: The extended journal manuscript of this work, which introduces the complete multimodal framework for autonomous robotic ultrasound scanning (CCoL+), is currently under review. We will update this section with the new citation information once it is published!
