# Optimized Multi-Head Road Perception Model (Lanedet / A-YOLOM)

A real-time, single-pass **multi-task computer vision architecture** built in PyTorch on top of [A-YOLOM](https://ieeexplore.ieee.org/document/10509552) and [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics). Instead of running separate neural networks for object detection and lane detection, this model shares a single convolutional backbone and branches into two specialized necks and task heads to jointly predict:

1. **17-Class Road Object Detection** — bounding boxes for speed limit signs (`speed_10`–`speed_80`), traffic lights (`red`, `amber`, `green`), vehicles (`car`, `two_wheeler`, `bicycle`), pedestrians, and road hazards (`cone`, `cow`, `steel_barricade`, `speed_breaker`, `cardboard_box`).
2. **3-Class Lane Line Segmentation** — dense per-pixel classification distinguishing `background` (0), `lane_solid` (1), and `lane_dashed` (2), followed by geometric curve fitting into polynomial lane coordinates.

---

## Architecture Overview

The model (`ultralytics/models/v8/yolov8-lanedet-s.yaml`, scale `s`) uses a **Shared Encoder → Dual Task-Specific Necks → Multi-Head Decoder** design. Compared to the original 3-task A-YOLOM(s), the redundant drivable-area neck and head (12 layers) are pruned while keeping layers `0–33` structurally identical so pretrained backbone and neck weights transfer directly.

```mermaid
flowchart TD
    IN["Input Image (3 x H x W)"] --> B0

    subgraph BACKBONE ["Shared Backbone (Layers 0-9)"]
        B0["L0: Conv P1/2 (stride 2)"] --> B1["L1-2: Conv + C2f P2/4"]
        B1 --> B2["L3-4: Conv + C2f P3/8"]
        B2 --> B3["L5-6: Conv + C2f P4/16"]
        B3 --> B4["L7-8: Conv + C2f P5/32"]
        B4 --> B5["L9: SPPF (Multi-scale Context)"]
    end

    subgraph DET_NECK ["Detection Neck: FPN + PAN (Layers 10-21)"]
        D1["L10-12: Upsample + Concat(P4) + C2f"]
        D2["L13-15: Upsample + Concat(P3) + C2f (P3/8)"]
        D3["L16-18: Downsample + Concat(L12) + C2f (P4/16)"]
        D4["L19-21: Downsample + Concat(L9) + C2f (P5/32)"]
        D1 --> D2 --> D3 --> D4
    end

    subgraph LANE_NECK ["Lane Segmentation Neck: Adaptive FPN (Layers 22-33)"]
        L1["L22-24: Upsample + Concat_dropout(P4) + C2f"]
        L2["L25-27: Upsample + Concat_dropout(P3) + C2f"]
        L3["L28-30: Upsample + Concat_dropout(P2) + C2f"]
        L4["L31-33: Upsample + Concat_dropout(P1) + C2f"]
        L1 --> L2 --> L3 --> L4
    end

    B5 --> D1
    B3 -.-> D1
    B2 -.-> D2

    B5 --> L1
    B3 -.-> L1
    B2 -.-> L2
    B1 -.-> L3
    B0 -.-> L4

    D2 --> H_DET
    D3 --> H_DET
    D4 --> H_DET
    H_DET["L34: Detect Head (Anchor-Free, 17 Classes)"]

    L4 --> H_LANE["L35: Lightweight Segment Head (3 Channels: BG / Solid / Dashed)"]
    H_LANE --> POST["Row-Scan Lane Extraction + Quadratic Fit (x = ay^2 + by + c)"]
```

*(Reference illustration of the upstream A-YOLOM multi-task architecture:)*

![A-YOLOM Multi-Task Structure](pictures/constructure.jpg)

---

## Core Architectural Components

### 1. Shared Backbone (`Layers 0–9`)
A standard YOLOv8 CSPDarknet-style convolutional encoder using `Conv` (Conv2d + BatchNorm + SiLU), `C2f` (cross-stage partial bottleneck blocks with rich gradient flow), and `SPPF` (Spatial Pyramid Pooling - Fast).
- Progressively downsamples the input image across 5 spatial scales: **P1/2**, **P2/4**, **P3/8**, **P4/16**, and **P5/32**.
- Computing these features once and sharing them across both tasks is what enables real-time inference compared to running two independent models.

### 2. Detection Neck & Decoupled Head (`Layers 10–21` → `Layer 34`)
- **Neck (FPN + PAN):** Combines top-down upsampling (passing high-level semantics from `P5 → P4 → P3`) with bottom-up downsampling (passing localization detail from `P3 → P4 → P5`) using standard channel concatenation (`Concat`).
- **Head (`Detect` in `ultralytics/nn/modules/head.py`):** An anchor-free, decoupled detection head operating at three scales (`P3`, `P4`, `P5`) to detect small (distant signs/lights), medium, and large (nearby vehicles) objects. Each scale has two separate branches:
  - **Box regression branch (`cv2`):** predicts bounding box distributions using Distribution Focal Loss (`DFL`, `reg_max = 16`).
  - **Classification branch (`cv3`):** predicts per-class scores for the **17 detection classes**.

### 3. Lane Segmentation Neck & Adaptive Concatenation (`Layers 22–33`)
Unlike object detection (which stops at stride 8 / `P3`), thin lane markings require high spatial resolution.
- **Full-Resolution Recovery:** Starts from `L9 (SPPF)` and upsamples four times all the way back to **P1/2** (`P4 → P3 → P2 → P1`), fusing shallow, edge-rich backbone features at every stage.
- **Adaptive Concatenation (`Concat_dropout` in `ultralytics/nn/modules/conv.py`):** Instead of raw concatenation, each skip connection concatenates the upsampled tensor with the backbone feature map and compresses the channels back via a `1×1` convolution (`Conv2d(sum(ch), ch[0], kernel_size=1)`), keeping the segmentation neck lightweight. *(Note: the learnable gate `sigmoid(weight) > 0.5` is non-differentiable and stays active during training, effectively functioning as a channel-compressed fusion block.)*
- Layer 24 (`40×40` at 640 input) is also designated as the planned hook point for adding global self-attention in future iterations.

### 4. Lightweight 3-Class Lane Segmentation Head (`Layer 35`)
Defined in `Segment` (`ultralytics/nn/modules/head.py`):
- Replaces YOLOv8's heavy prototype-based instance segmentation head with a compact 4-layer convolutional decoder:
  `Conv(3×3, 32)` → `ConvTranspose2d(2× upsample, 16)` → `Conv(3×3, 8)` → `Conv(1×1, 3)`.
- Outputs a full-resolution `(B, 3, H, W)` logit tensor representing **background (0)**, **solid lane (1)**, and **dashed lane (2)**.
- **Warm-Start Initialization:** When transferring from pretrained binary A-YOLOM weights (2 channels: background, line), the final layer is initialized by copying the pretrained `line` weights into both the `solid` and `dashed` channels so the model starts with strong lane localization and only needs to specialize solid vs. dashed appearance.

### 5. Multi-Task Execution & Loss Function
- **Forward Pass (`MultiModel` in `ultralytics/nn/tasks.py`):** Executes the sequential layer list and collects outputs from every `Detect` and `Segment` module into a list `[det_out, lane_out]`.
- **Joint Training Objective (`ultralytics/yolo/v8/DecSeg/train.py`):**
  - **Detection Loss:** $\mathcal{L}_{\text{det}} = \lambda_{\text{box}}\mathcal{L}_{\text{CIoU}} + \lambda_{\text{cls}}\mathcal{L}_{\text{BCE}} + \lambda_{\text{dfl}}\mathcal{L}_{\text{DFL}}$ with Task-Aligned Assigner (`TAL`).
  - **Multi-Class Lane Loss (`SegLoss.multiclass`):** Combines class-weighted Cross-Entropy (up-weighting rare lane pixels by `seg_line_w = 5.0` vs. background) and multi-class Dice loss averaged over foreground lane classes (`solid`, `dashed`):
    $$\mathcal{L}_{\text{lane}} = \lambda_{\text{dice}}\mathcal{L}_{\text{Dice}} + \lambda_{\text{ce}}\mathcal{L}_{\text{WCE}}$$
  - **Total Loss:** $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{det}} + \lambda_{\text{lane}} \cdot \mathcal{L}_{\text{lane}}$
  - Horizontal flip augmentation (`fliplr`) is disabled (`0.0`) so speed-limit sign digits are never mirrored.

### 6. Lane Mask-to-Curve Post-Processing (`tools/run_lanedet.py`)
After inference produces the `(H, W)` lane class mask, `extract_lanes()` converts pixel masks into structured lane geometry:
- Scans image rows bottom-to-top every `step` pixels, finding horizontal runs of `solid` or `dashed` pixels.
- Chains run centers across rows by nearest-x continuity (bridging dash gaps up to `max_gap`).
- Fits a quadratic polynomial $x = a y^2 + b y + c$ to each lane track and optionally exports bounding boxes and lane coordinates as JSONL.

---

## Key Repository Files

| Path | Role in the Architecture |
|---|---|
| `ultralytics/models/v8/yolov8-lanedet-s.yaml` | Full 36-layer architecture definition (backbone, detection neck, lane neck, both heads) |
| `ultralytics/datasets/lanedet.yaml` | 2-task dataset schema (17 detection classes + 2 foreground lane classes with ID mapping) |
| `ultralytics/nn/tasks.py` | `MultiModel` & `parse_model` — builds the graph from YAML and returns multi-head outputs |
| `ultralytics/nn/modules/head.py` | `Detect` (anchor-free box + class head) and `Segment` (lightweight conv segmentation head) |
| `ultralytics/nn/modules/conv.py` | `Concat_dropout` adaptive concatenation module used in the lane neck |
| `ultralytics/yolo/v8/DecSeg/train.py` | `DetectionSegmentationTrainer`, detection `Loss`, and multi-class `SegLoss` |
| `ultralytics/yolo/v8/DecSeg/val.py` | Multi-task validation (mAP for detection; IoU, mIoU, per-class solid/dashed IoU for lanes) |
| `tools/run_lanedet.py` | End-to-end inference + row-scan lane curve extraction |
| `STEP6_CHANGES.md`, `STEP7_CHANGES.md` | Engineering notes documenting the pruning to 2 tasks and upgrade to 3-class lane segmentation |

---

## Upstream A-YOLOM Benchmarks (BDD100K Reference)

Baseline performance of the upstream A-YOLOM architecture on BDD100K (3-task configuration):

| Model | Parameters | FPS (bs=1) | FPS (bs=32) | Det mAP50 (%) | Drivable mIoU (%) | Lane IoU (%) |
|---|---:|---:|---:|---:|---:|---:|
| YOLOP | 7.90M | 26.0 | 134.8 | 76.5 | **91.6** | 26.5 |
| HybridNets | 12.83M | 11.7 | 26.9 | — | — | — |
| A-YOLOM(n) | 4.43M | **39.9** | **172.2** | 78.0 | 90.5 | 28.2 |
| A-YOLOM(s) | 13.61M | 39.7 | 96.2 | **81.1** | 91.0 | **28.8** |

![Real Road Visualization](pictures/real-road.png)

---

## Quick Start

For full environment setup, dataset conversion, and training instructions, see [`Lanedet (A-YOLOM) – Installation & Running Guide.pdf`](Lanedet%20(A-YOLOM)%20%E2%80%93%20Installation%20%26%20Running%20Guide.pdf).

```bash
# Install in editable mode
pip install -e .

# Run inference on an image, folder, video, or webcam (0)
python tools/run_lanedet.py --source test_images/ --json

# Trace tensor shapes through every layer of the architecture
python tools/step3_trace.py --weights weights/lanedet_s_init.pt
```

---

## Credits & Citation

This architecture is adapted from **A-YOLOM** (*You Only Look at Once for Real-Time and Generic Multi-Task*, IEEE TVT 2024) and built on **Ultralytics YOLOv8**.

```BibTeX
@ARTICLE{wang2024you,
  author={Wang, Jiayuan and Wu, Q. M. Jonathan and Zhang, Ning},
  journal={IEEE Transactions on Vehicular Technology}, 
  title={You Only Look at Once for Real-Time and Generic Multi-Task}, 
  year={2024},
  pages={1-13},
  keywords={Multi-task learning;panoptic driving perception;object detection;drivable area segmentation;lane line segmentation},
  doi={10.1109/TVT.2024.3394350}
}
```
