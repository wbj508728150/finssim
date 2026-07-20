# Vendored Copy: Depth-Anything-V2

This directory is a **vendored snapshot** of the upstream project:

- Upstream Repository: https://github.com/DepthAnything/Depth-Anything-V2
- Snapshot Commit: e5a2732d3ea2cddc081d7bfd708fc0bf09f812f1 (main)
- Snapshot Date: 2025-11-27
- Integrated Into: `umi_aquatic` repository

## Purpose
Vendor the depth estimation models to ensure long-term stability, allow local modifications, and avoid implicit dependency on upstream repository state or availability.

## Preserved Items
- Original `LICENSE` files and attribution sections
- Model architecture code under `depth_anything_v2/`
- Metric depth utilities under `metric_depth/`
- Demo scripts (`run.py`, `run_video.py`, `app.py`)

## Local Modifications
(Keep an updated bullet list here as you change files.)
- 2025-11-27: Added vendored header to `README.md` and created this notice file.

## Recommended Practices Going Forward
- When modifying code, append a comment starting with `# VENDORED:` explaining the change and rationale.
- Do **not** remove upstream author attribution or licensing notices.
- If syncing with upstream in the future, record the new commit hash and summarize the diff here.

## How to Update from Upstream (Manual Process)
1. (Optional) Create a git bundle of current vendored state for backup:
   ```bash
   git bundle create depth_anything_v2_pre_update.bundle HEAD:Teleop
   ```
2. Temporarily clone upstream elsewhere:
   ```bash
   git clone https://github.com/DepthAnything/Depth-Anything-V2 /tmp/depth_anything_v2_upstream
   ```
3. Compare:
   ```bash
   diff -ru /tmp/depth_anything_v2_upstream depth_anything_v2 | less
   ```
4. Cherry-pick or manually merge desired changes; document them in this file.

## Detaching Rationale
Removing the nested `.git` prevents accidental commits referencing the upstream repository and ensures the parent repo fully tracks these sources. This avoids broken submodule states and simplifies deployment.

## Notes
If you still need the original git history, archive the `.git` directory before deletion:
```bash
mv Depth-Anything-V2/.git Depth-Anything-V2/.git_history_backup
```

---
Please keep this file up to date.
