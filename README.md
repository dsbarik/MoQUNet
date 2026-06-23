# MoQUNet: Mobile Quantum U-Net for Medical Image Segmentation

[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PennyLane](https://img.shields.io/badge/PennyLane-000000?style=for-the-badge&logo=quantum&logoColor=white)](https://pennylane.ai/)
[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)

## Overview

> [!WARNING]
> **Hardware Compatibility:** The original development and testing of this repository was performed exclusively on an Apple Silicon (M3) Mac using `mps`. While the code is written in PyTorch and PennyLane, there may be unexpected device-sync or environment errors when running on other platforms (e.g., Linux/Windows with CUDA).

**MoQUNet** (Mobile Quantum U-Net) is a cutting-edge hybrid quantum-classical deep learning architecture designed specifically for robust medical image segmentation (e.g., BraTS-2021 Brain Tumor Segmentation).

By integrating **Quantum Machine Learning (QML)** directly into the bottleneck of a classical U-Net, MoQUNet drastically reduces parameter overhead while leveraging quantum entanglement for rich global context extraction. This makes it a highly parameter-efficient, "edge-ready" model capable of processing complex multimodal MRI scans (FLAIR, T1, T1CE, T2) with state-of-the-art accuracy.

## Architecture

MoQUNet fuses classical spatial processing with quantum representation learning:

1. **Classical Encoder:** A highly efficient feature extractor utilizing **Depthwise Separable Convolutions** to drastically reduce the classical parameter footprint.
2. **Quantum Bottleneck:** A purely quantum compression bridge. The high-dimensional spatial data is pooled, squeezed into a normalized state, and passed to a Quantum Processing Unit (QPU) simulated via **PennyLane**. It uses Amplitude Embedding and Strongly Entangling Layers to extract complex global relationships.
3. **Classical Decoder:** Expands the quantum features across the spatial grid. It utilizes skip connections from the encoder alongside **Depthwise Separable Convolutions** to reconstruct the high-resolution segmentation mask while maintaining the model's lightweight profile.

## Key Features

- **Hybrid Quantum-Classical Infrastructure:** Seamless bridging between PyTorch (MPS/CUDA) and PennyLane QNodes.
- **Multimodal Pipeline:** Native support for 4-channel multi-sequence MRIs (e.g., T1, T2, FLAIR, T1CE) with independent channel normalization.
- **Advanced Loss Functions:** Dedicated implementation of the robust `Focal-Tversky` loss function to effectively combat the severe class imbalances inherent in tumor segmentation.
- **YAML-Driven Automation:** Fully automated configuration system for hyperparameter tuning, model swapping, and dataset scaling.

## Dataset

This project is built and evaluated on the **BraTS-2021 (Brain Tumor Segmentation)** challenge dataset.

- **Input Modalities:** 4 distinct MRI sequences (FLAIR, T1, T1CE, T2) processed via a robust multi-channel pipeline.
- **Target Regions:** The model accurately isolates biological tumor sub-regions, primarily evaluating performance across the Whole Tumor (WT), Tumor Core (TC), and Enhancing Tumor (ET).

## Repository Structure

```text
├── configs/                  # YAML configurations (e.g., all.yaml, tc.yaml)
├── src/
│   ├── data/                 # Multimodal datasets and data loaders
│   ├── loss/                 # Advanced segmentation losses (Focal-Tversky)
│   ├── metrics/              # Evaluation metrics (Dice Score, IoU)
│   ├── models/
│   │   ├── hybrid/           # MoQUNet architectures (MoQUNetMulti, MoQUNetWide)
│   │   └── registry.py       # Dynamic model registry
│   ├── trainer/              # Core training and validation engine
│   └── utils/                # Checkpointing and logging utilities
├── main.py                   # Primary entry point for training
└── requirements.txt          # Python dependencies
```

## Installation

Ensure you have Python 3.9+ installed, then install the dependencies:

```bash
git clone https://github.com/dsbarik/MoQUNet.git
cd MoQUNet
pip install -r requirements.txt
```

*(Note: The `requirements.txt` includes all necessary standard libraries, `torch`, and `pennylane` for quantum simulations.)*

## Usage

Training is strictly controlled via the `.yaml` configuration files located in the `configs/` directory.

To start training the standard MoQUNet on all target regions:

```bash
python main.py -c all.yaml
```

To force a fresh training run (overwriting previous checkpoints):

```bash
python main.py -c all.yaml --reset
```

### Configuration Example

The hyperparameter configuration makes it easy to iterate on quantum architectures:

```yaml
data:
  name: multimodal
  img_dir: ./BraTS-2021
  gt_dir: ./BraTS-2021
  img_suffix:
    - _flair.nii.gz
    - _t1.nii.gz
    - _t1ce.nii.gz
    - _t2.nii.gz
  gt_suffix:
    - _seg.nii.gz
  target_region: ALL # Options: WT, TC, ET, ALL
  img_size: 256
  n_images: 1000

model:
  name: moqunet_wide
  family: hybrid
  num_classes: 3
  n_qubits: 8
  layers: 7

train:
  epochs: 50
  lr: 1e-3
  batch_size: 16
  test_size: 0.1
  loss:
    name: focal_tversky
```

### Key Parameters Explained

**Data Configuration:**

- `img_suffix`: Defines the 4 multimodal MRI sequences. The dataloader groups and concatenates these automatically.
- `gt_suffix`: The suffix for the ground truth segmentation mask.
- `target_region`: The biological tumor sub-region to isolate (`WT`, `TC`, `ET`, or `ALL`).
- `n_images`: Limits the dataset size by specifying the number of patient volumes to load.

**Model & Training Configuration:**

- `n_qubits`: The number of qubits in the quantum bottleneck.
- `layers`: The depth (number of Strongly Entangling Layers) of the quantum circuit.
- `num_classes`: The number of output channels (1 for a specific region, 3 for ALL).
- `test_size`: The proportion of the dataset to hold out for evaluation (e.g., `0.1` means 10%).

## License

All Rights Reserved. Currently withheld from open-source licensing.
