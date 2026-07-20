# Diffusion Policy

This directory contains the underwater diffusion-policy training and deployment launcher surface used by the paper pipeline.

## Canonical Training Config
Public release uses one canonical config stack:
- `configs/train_diffusion_underwater.yaml`
- `configs/task/underwater.yaml`
- optional machine-local overrides: `configs/local_paths.template.yaml`

The canonical config keeps the validated best hyperparameters and uses affordance-conditioned policy inputs.

## CLI
```bash
cd <repo_root>
python -m diffusion_policy.cli --help
python -m diffusion_policy.cli train --help
python -m diffusion_policy.cli inspect-zarr --help
```

## Dry-Run Validation
```bash
cd <repo_root>
python -m diffusion_policy.cli train --dry-run
python -m diffusion_policy.cli train --config diffusion_policy/configs/train_diffusion_underwater.yaml --dry-run
```

## Launch Training
```bash
cd <repo_root>
python -m diffusion_policy.cli train \
  --config diffusion_policy/configs/train_diffusion_underwater.yaml \
  --local-overrides diffusion_policy/configs/local_paths.template.yaml \
  --upstream-root <upstream_umi_root>
```

## Expected Dataset Schema
Required arrays:
- `data/camera`
- `data/qysea_camera`
- `data/depth`
- `data/depth_cam0`
- `data/affordance_final`
- `data/action`
- `data/status`
- `meta/episode_ends`

Optional metadata:
- `meta/grasp_success`
- `meta/episode_type`

Validate schema:

```bash
cd <repo_root>
python -m diffusion_policy.cli inspect-zarr <dataset_zarr_path>
```

## Using with External Deployment Repo (`UMI_underwater_system`)
This repo is designed to pair with a separate system/deployment repository (placeholder: `UMI_underwater_system`).

Responsibility split:
- `UMI_underwater`: model training, inference launcher, policy client, affordance client package.
- `UMI_underwater_system`: robot runtime, camera IO, eval/deployment orchestration (`eval_node.py`).

Runtime environment contract expected by `UMI_underwater_system`:

```bash
export UMI_UNDERWATER_DIR=<repo_root>
export DETACHED_UMI_POLICY_DIR=<detached_policy_dir>
```

### Launch Sequence
1. Start detached diffusion inference server from `UMI_underwater` on port `8766`.
2. Start affordance server/client flow on port `8765`.
3. Start `UMI_underwater_system` deployment entrypoint (`eval_node.py`) configured with checkpoint paths and endpoints.

Detached diffusion inference launch:

```bash
cd <repo_root>
python -m diffusion_policy.deployment.detached_policy_inference \
  -i <diffusion_checkpoint_path> \
  --device cuda \
  --ip 0.0.0.0 \
  --port 8766
```

Affordance client API expected by system deployment code:
- `affordance.deployment.affordance_client.AffordanceClient`
- `set_goal_depth(...)`
- `get_affordance_depth(...)`
- legacy RGB fallback methods for compatibility with older affordance servers.
