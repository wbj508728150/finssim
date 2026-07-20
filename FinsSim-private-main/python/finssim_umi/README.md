# finssim_umi

UMI imitation-policy backend for FinsSim.

The package mirrors the existing `finssim_rl` and `finssim_marl` backend layout:

- `src/finssim_umi/cli.py`: thin command router for `finssim-umi rollout`
- `scripts/rollout.py`: rollout entry point using `tyro`
- `src/finssim_umi/training/args.py`: CLI dataclasses
- `src/finssim_umi/training/config.py`: registered rollout configs and CLI merge logic
- `src/finssim_umi/training/artifacts.py`: artifact path resolution
- `src/finssim_umi/observation_adapter.py`: FinsSim/Unity observation to UMI policy observation
- `src/finssim_umi/action_mapping.py`: UMI 6D movement action to FinsSim 8-thruster action

Smoke check:

```bash
finssim-umi rollout --smoke-no-env
```
