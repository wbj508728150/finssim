# UMI Underwater

Clean-room repository for the methods used in the UMI underwater manipulation paper:
1. On-land preprocessing and depth-based affordance model training.
2. Underwater affordance-conditioned diffusion policy training.
3. Aquatic teleoperation, data collection, and deployment runtime integration.

## Repository Structure
```text
UMI_underwater/
  affordance/
  diffusion_policy/
  umi_aquatic/
  tests/
  README.md
  LICENSE
```

## Installation
From `<repo_root>`:

```bash
conda create -n umi_underwater python=3.9 -y
conda activate umi_underwater
pip install -U pip
```

Install runtime dependencies required by the migrated pipeline (for example PyTorch, Hydra, Accelerate, Zarr, OpenCV, Streamlit, and ZeroMQ).

## Affordance Pipeline (On-Land)
Detailed step-by-step instructions are in `affordance/README.md`.

Minimal command surface:

```bash
cd <repo_root>
python -m affordance.cli --help
python -m affordance.cli preprocess --help
python -m affordance.cli track-zarr --help
python -m affordance.cli inspect-filter --help
python -m affordance.cli depth-add --help
python -m affordance.cli build-dataset --help
python -m affordance.cli train --help
```

## Diffusion Pipeline (Underwater)
This repo exposes one canonical diffusion training config:
- `diffusion_policy/configs/train_diffusion_underwater.yaml`
- task config: `diffusion_policy/configs/task/underwater.yaml`

For underwater collection/deployment scripts and vendored runtime dependencies,
see `umi_aquatic/README.md`.

Dry-run validation:

```bash
cd <repo_root>
python -m diffusion_policy.cli train --dry-run
python -m diffusion_policy.cli train --config diffusion_policy/configs/train_diffusion_underwater.yaml --dry-run
```

Train against upstream UMI backend:

```bash
cd <repo_root>
python -m diffusion_policy.cli train \
  --config diffusion_policy/configs/train_diffusion_underwater.yaml \
  --local-overrides diffusion_policy/configs/local_paths.template.yaml \
  --upstream-root <upstream_umi_root>
```

Validate dataset schema:

```bash
cd <repo_root>
python -m diffusion_policy.cli inspect-zarr <dataset_zarr_path>
```

## Dataset Contract
Diffusion dataset must include:
- `data/camera`
- `data/qysea_camera`
- `data/depth`
- `data/depth_cam0`
- `data/affordance_final`
- `data/action`
- `data/status`
- `meta/episode_ends`

Recommended metadata:
- `meta/grasp_success`
- `meta/episode_type`

## Deployment and Data Collection Integration
This repository now includes in-repo underwater runtime scripts under `umi_aquatic/`
and can also be used with a separate deployment/data-collection repository.

Responsibility split:
- `UMI_underwater` (root): training pipelines, dataset tooling, detached diffusion launcher, affordance client package.
- `umi_aquatic`: camera/ROV control utilities, teleoperation and self-supervised collection scripts,
  deployment entrypoints (for example `umi_aquatic/deployment/eval_node.py`).
- Optional external deployment repo: runtime orchestration wrappers that call into the
  interfaces above.

Required runtime environment for deployment wrappers:

```bash
export UMI_UNDERWATER_DIR=<repo_root>
export DETACHED_UMI_POLICY_DIR=<detached_policy_dir>
```

Recommended launch sequence:
1. Start controller subprocess (`umi_aquatic/deployment/controller_subprocess_deploy.py`).
2. Start policy server from `UMI_underwater` on port `8766`.
3. Start affordance server/client flow on port `8765`.
4. Start deployment node (`umi_aquatic/deployment/eval_node.py` or equivalent external wrapper)
   with checkpoints and endpoint settings.

Policy server launcher:

```bash
cd <repo_root>
python -m diffusion_policy.deployment.detached_policy_inference \
  -i <diffusion_checkpoint_path> \
  --device cuda \
  --ip 0.0.0.0 \
  --port 8766
```

The affordance client contract expected by deployment nodes is provided at `affordance.deployment.affordance_client.AffordanceClient` and includes:
- `set_goal_depth(...)`
- `get_affordance_depth(...)`
- legacy RGB fallback methods for compatibility.

## Data Release Boundaries
This repository does not include private datasets, unreleased captures, training checkpoints, or experiment logs.
Public configs keep placeholder/local-override paths; users must provide their own compatible datasets.
