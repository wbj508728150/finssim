# UMI Aquatic

Underwater data collection, preprocessing, and real-time policy deployment for a QYSEA-based aquatic manipulation setup. This repository combines teleoperation utilities, depth estimation, object tracking, deployment clients, and dataset post-processing scripts for collecting demonstrations and running learned policies on the robot.

The codebase is centered around three workflows:

1. Collect teleoperated or self-supervised underwater data with the QYSEA ROV and Xbox controller.
2. Post-process datasets with Depth Anything V2 and Grounded SAM 2.
3. Deploy trained policies in real time, with optional affordance guidance.

## Why This Project Is Useful

- Built for real hardware: integrates the QYSEA SDK, Xbox teleoperation, external cameras, and deployment-time controller handoff.
- Supports richer observations: RGB, QYSEA camera feeds, relative depth, Grounded SAM 2 masks, ROV status, and affordance maps.
- Keeps deployment modular: policy inference, robot control, and affordance inference run in separate processes so each component can be restarted independently.
- Includes practical data tooling: depth post-processing, mask generation, episode filtering, and dataset visualization utilities.

## Repository Layout

```text
.
├── teleop_data/           # Data collection, teleop, self-supervision, dataset viewing
├── deployment/            # Real-time policy deployment scripts
├── data_processing/       # Offline preprocessing and dataset augmentation
├── qysea/                 # Vendored QYSEA SDK bindings used by the runtime scripts
├── Depth-Anything-V2/     # Vendored Depth Anything V2 code and checkpoints
├── Grounded-SAM-2/        # Vendored Grounded SAM 2 / Grounding DINO code and checkpoints
├── aquabot_environment.yml
└── xbox.py                # Xbox controller interface
```

## Prerequisites

- Ubuntu Linux
- NVIDIA GPU recommended for depth, mask, policy, and affordance inference
- Python via Conda or Mamba
- QYSEA hardware and SDK-compatible camera/ROV setup
- Xbox controller for teleoperation and takeover
- Access to trained policy checkpoints
- Optional sibling repositories used during deployment:
  - `../diffusion_policy`
  - `../affordance`

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/umi-under-water/UMI_underwater.git
cd UMI_underwater/umi_aquatic
```

### 2. Create the main environment

The main runtime in this repository uses the `aquabot` Conda environment.

```bash
mamba env create -f aquabot_environment.yml
conda activate aquabot
```

If you do not use `mamba`, `conda env create -f aquabot_environment.yml` also works.

### 3. Install vendored model dependencies

The teleop and preprocessing scripts import the vendored `Depth-Anything-V2` and `Grounded-SAM-2` directories directly, but installing their dependencies up front avoids most runtime import issues.

```bash
pip install -r Depth-Anything-V2/requirements.txt
pip install -e Grounded-SAM-2
pip install --no-build-isolation -e Grounded-SAM-2/grounding_dino
```

If the SAM 2 CUDA extension fails to compile, start with:

```bash
SAM2_BUILD_CUDA=0 pip install -e Grounded-SAM-2
```

More detail is available in [Grounded-SAM-2/INSTALL.md](Grounded-SAM-2/INSTALL.md), [Grounded-SAM-2/README.md](Grounded-SAM-2/README.md), and [Depth-Anything-V2/README.md](Depth-Anything-V2/README.md).

### 4. Download required checkpoints

Model weights are intentionally ignored by git. You need to populate the vendored checkpoint folders before running the main scripts.

#### Depth Anything V2

`teleop_data/self_supervise.py` and `data_processing/depth_cam0_postprocess.py` expect checkpoints in `Depth-Anything-V2/checkpoints/`.

No checkpoint files are committed by default.

If you want larger backbones, add them to the same directory using the naming convention below:

```text
Depth-Anything-V2/checkpoints/depth_anything_v2_vitb.pth
Depth-Anything-V2/checkpoints/depth_anything_v2_vitl.pth
```

#### Grounded SAM 2 and Grounding DINO

The mask pipeline expects SAM 2 checkpoints in `Grounded-SAM-2/checkpoints/` and Grounding DINO checkpoints in `Grounded-SAM-2/gdino_checkpoints/`.

From the repository root:

```bash
mkdir -p Grounded-SAM-2/checkpoints Grounded-SAM-2/gdino_checkpoints
# Then download the required checkpoints into those folders
# by following Grounded-SAM-2/INSTALL.md and Grounded-SAM-2/README.md.
```

The default tracking code uses `Grounded-SAM-2/checkpoints/sam2.1_hiera_tiny.pt`.

### 5. Create the external deployment environments

Real-time deployment is split across separate processes. In the lab setup documented here, those processes live in sibling repositories and use their own environments.

#### Policy server environment

The policy inference process is launched from `../diffusion_policy/deployment/detached_policy_inference.py`.

Create and activate that environment in the `diffusion_policy` repository:

```bash
cd ../diffusion_policy
# Create/activate your policy environment and install dependencies
# following ../diffusion_policy/README.md.
```

#### Affordance server environment

For affordance environment setup and launch flow, follow the documentation in `../affordance/README.md`.

Start in the affordance directory:

```bash
cd ../affordance
conda create -n umi_underwater python=3.9 -y
conda activate umi_underwater
pip install -U pip
# Install runtime dependencies as described in ../affordance/README.md.
```

## Teleoperation and Data Collection

The main collection workflow uses two terminals: one for robot control and one for the self-supervision / perception loop.

### Terminal 1: controller subprocess

From the repository root:

```bash
conda activate aquabot
python teleop_data/controller_subprocess.py
```

If you prefer to run from inside the folder:

```bash
cd teleop_data
python controller_subprocess.py
```

### Terminal 2: self-supervised collection

From the repository root:

```bash
conda activate aquabot
python teleop_data/self_supervise.py
```

Or from inside `teleop_data/`:

```bash
cd teleop_data
python self_supervise.py
```

Useful options:

```bash
python teleop_data/self_supervise.py --depth-model vits --object-text "object."
```

Notes:

- `controller_subprocess.py` listens on `localhost:8080`.
- `self_supervise.py` connects to that controller process and reuses the vendored depth and mask models.
- Replace `"object."` with the detection prompt you want Grounded SAM 2 to track. The prompt must end with a period.

## Policy Deployment

Deployment runs best when each process has its own terminal. Start all services before handing control to the policy.

### Standard deployment: 3 terminals

#### Terminal 1: controller

```bash
conda activate aquabot
python deployment/controller_subprocess_deploy.py
```

#### Terminal 2: detached policy inference

Run this from the `diffusion_policy` repository using the policy environment:

```bash
cd ../diffusion_policy
conda activate umi2
python deployment/detached_policy_inference.py \
  --input /home/bdml/Desktop/universal_manipulation_interface/data/outputs/2026.03.22/22.08.39_train_diffusion_unet_timm_umi_aquatic/checkpoints/latest.ckpt
```

#### Terminal 3: evaluation node

Run this from `umi_aquatic` using the main environment:

```bash
conda activate aquabot
python deployment/eval_node.py \
  --input /home/bdml/Desktop/universal_manipulation_interface/data/outputs/2026.03.22/22.08.39_train_diffusion_unet_timm_umi_aquatic/checkpoints/latest.ckpt
```

The checkpoint does not need to be that exact file. Any compatible trained policy checkpoint can be substituted.

### Affordance-enabled deployment: 4 terminals

If the policy expects affordance input, add the affordance server and pass a goal image to `eval_node.py`.

#### Terminal 1: controller

```bash
conda activate aquabot
python deployment/controller_subprocess_deploy.py
```

#### Terminal 2: detached policy inference

```bash
cd ../diffusion_policy
conda activate umi2
python deployment/detached_policy_inference.py \
  --input /home/bdml/Desktop/universal_manipulation_interface/data/outputs/2026.01.19/22.49.00_train_diffusion_unet_timm_umi_aquatic/checkpoints/latest.ckpt
```

#### Terminal 3: affordance inference server

```bash
cd ../affordance
# Follow affordance/README.md for the current server launch command and environment.
```

#### Terminal 4: evaluation node with affordance

```bash
conda activate aquabot
python deployment/eval_node.py \
  --input /home/bdml/Desktop/universal_manipulation_interface/data/outputs/2026.01.19/22.49.00_train_diffusion_unet_timm_umi_aquatic/checkpoints/latest.ckpt \
  --affordance_goal_image /home/bdml/Desktop/umi_day/goal_images/episode_0187_last_depth.png \
  --use_affordance
```

You can replace both the policy checkpoint and the affordance checkpoint with other compatible trained models.

### Choosing a goal image

When using affordance guidance, pick the goal image from your affordance project assets, for example:

```text
/path/to/goal_images
```

The example above uses a depth goal image, but RGB goal images are also supported by the evaluation node.

## Data Processing Utilities

Common post-processing scripts:

- `data_processing/depth_cam0_postprocess.py`: run Depth Anything V2 over raw `camera0` videos and write `data/depth_cam0` into a target Zarr dataset.
- `data_processing/video_mask_zarr_processor.py`: run Grounded SAM 2 tracking over raw videos and append boolean masks to a Zarr dataset.
- `data_processing/filter_successful_episodes.py`: filter datasets to successful episodes only.
- `data_processing/speed_ffmpeg.py`: generate sped-up preview videos.
- `teleop_data/ViewData.py`: inspect replay buffers, including affordance heatmaps when present.

Examples:

```bash
conda activate aquabot
python data_processing/depth_cam0_postprocess.py \
  --raw-dir data/raw_videos_new \
  --zarr-path data/policy_deploy_rgb.zarr \
  --encoder vits \
  --device cuda
```

```bash
conda activate aquabot
python data_processing/video_mask_zarr_processor.py \
  --input-dir data/raw_videos_new \
  --zarr-path data/policy_deploy_rgb.zarr \
  --object-text "object." \
  --device cuda
```

```bash
conda activate aquabot
python teleop_data/ViewData.py data/policy_deploy_rgb.zarr
```

## Configuration Notes

- `deployment/eval_node.py` talks to the detached policy server on port `8766` by default.
- `deployment/eval_node.py` talks to the affordance server on port `8765` by default.
- Both controller scripts listen on `localhost:8080`.
- Large artifacts such as `data/`, checkpoints, and videos are ignored by git via [.gitignore](.gitignore).

## Where To Get Help

- Start with the script entrypoints:
  - `python teleop_data/self_supervise.py --help`
  - `python data_processing/depth_cam0_postprocess.py --help`
  - `python data_processing/video_mask_zarr_processor.py --help`
  - `python deployment/eval_node.py --help`
- Review vendored dependency docs:
  - [Depth-Anything-V2/README.md](Depth-Anything-V2/README.md)
  - [Grounded-SAM-2/INSTALL.md](Grounded-SAM-2/INSTALL.md)
  - [Grounded-SAM-2/README.md](Grounded-SAM-2/README.md)
- For repository-specific issues, use the repository issue tracker: <https://github.com/umi-under-water/UMI_underwater/issues>

