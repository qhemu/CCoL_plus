# Installation

This repository contains the CCoL+ training and evaluation code for real-world carotid ultrasound scanning.

## 1. Create Environment

```bash
conda create -n ccolplus python=3.8
conda activate ccolplus
```

## 2. Install PyTorch

Install the PyTorch build that matches your CUDA driver. For example:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

If your machine uses a different CUDA version, follow the official PyTorch installation selector.

## 3. Install CCoL+

From the repository root:

```bash
pip install -e .
```

## 4. Install Runtime Dependencies

```bash
pip install \
  zarr==2.12.0 \
  wandb \
  ipdb \
  omegaconf \
  hydra-core==1.2.0 \
  dill==0.3.5.1 \
  einops==0.4.1 \
  diffusers==0.11.1 \
  numba==0.56.4 \
  moviepy \
  imageio \
  av \
  matplotlib \
  termcolor \
  open3d \
  transformers
```

Some point-cloud utilities may require PyTorch3D or compatible point-cloud sampling operators. Install the version that matches your local PyTorch/CUDA stack if those operators are not already available.

## 5. Optional Visualizer

```bash
pip install kaleido plotly
cd visualizer
pip install -e .
cd ..
```

## 6. Local Assets

Datasets, checkpoints, pretrained backbones, calibration files, and generated logs are not included in this repository. Keep them outside the repository and pass their paths through Hydra overrides or script arguments.
