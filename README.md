# yolov11n_zlq

This repository contains the core code for our lightweight YOLO11n-based detector for mixed-scale safety monitoring in power-line aerial work scenes.

The public release focuses on the paper's final route:

- shallow wavelet detail preservation
- tiny-object-aware assignment (`TinyAssign`)
- GT-aligned multi-scale consistency regularization (`GT-MSCR`)

The private dataset used in the paper is not included in this repository.

## Repository Layout

```text
yolov11n_zlq/
├── README.md
├── .gitignore
├── environment.yml
├── requirements.txt
├── train.py
├── val.py
├── export.py
├── paper_code/
│   ├── __init__.py
│   └── runtime.py
├── configs/
│   ├── data/
│   │   └── data.example.yaml
│   ├── exp/
│   │   ├── ablation_tianchi_gtmscr_only.yaml
│   │   ├── ablation_tianchi_wavelet_shallow_only.yaml
│   │   ├── ablation_tianchi_yolo11n_baseline.yaml
│   │   └── formal_tianchi_wavelet_tinyassign_gtmscr_b64.yaml
│   └── model/
│       ├── yolo11-p2-smallobj.yaml
│       └── yolo11-wavelet-shallow.yaml
├── tools/
│   └── prepare_tianchi_power_dataset.py
└── ultralytics-yolo11/
```

## What Is Included

- the modified Ultralytics YOLO11 fork used by this work
- the model yaml for the shallow wavelet variant
- the experiment yaml for the final formal model
- minimal training / validation / export entrypoints
- a dataset conversion script for Tianchi-format source files

## What Is Not Included

- private images and annotations from the power-line work dataset
- training outputs under `runs/`
- model checkpoints such as `best.pt` or `last.pt`
- large cached artifacts

## Key Implementation Files

- `ultralytics-yolo11/ultralytics/utils/tal.py`
  - tiny-target-aware assignment logic
- `ultralytics-yolo11/ultralytics/utils/loss.py`
  - GT-MSCR integration and training loss logic
- `ultralytics-yolo11/ultralytics/nn/extra_modules/block.py`
  - `C3k2_WTConv` and related module definitions
- `ultralytics-yolo11/ultralytics/nn/extra_modules/wtconv2d.py`
  - wavelet convolution implementation
- `paper_code/runtime.py`
  - runtime registration of custom config keys and fork compatibility helpers

## Dataset Setup

Create your own dataset yaml from:

- `configs/data/data.example.yaml`

Then point the training config to that yaml file.

Example class mapping for the paper dataset:

- `ground`
- `safebelt`
- `offground`
- `red_armband`

## Quick Start

Install dependencies in your preferred Python environment, then run:

```bash
python train.py --config configs/exp/formal_tianchi_wavelet_tinyassign_gtmscr_b64.yaml
```

Validation:

```bash
python val.py --weights /path/to/best.pt --data configs/data/data.example.yaml
```

Export:

```bash
python export.py --weights /path/to/best.pt --format onnx
```

## Notes

- The configs in this repo have been sanitized for public release and do not contain private absolute dataset paths.
- If you want a lighter public package later, the modified fork can be replaced by a clean upstream fork plus a patch set.
