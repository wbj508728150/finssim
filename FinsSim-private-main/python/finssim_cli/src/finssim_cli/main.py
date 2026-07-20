from __future__ import annotations

import dataclasses
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import typer

from finssim_core.artifacts import create_artifact_layout, default_artifacts_root
from finssim_core.config_loader import FinsSimExperimentConfig, load_experiment_config
from finssim_core.metadata import write_run_metadata

app = typer.Typer(help="FinsSim platform command line tools.")
rl_app = typer.Typer(help="Single-agent RL backend commands.")
marl_app = typer.Typer(help="Multi-agent RL backend commands.")
umi_app = typer.Typer(help="UMI imitation-policy backend commands.")


@dataclass(frozen=True)
class BackendSpec:
    name: str
    directory: Path
    executable: str
    uv_args: tuple[str, ...] = ()


def _find_workspace_root(start: Path | None = None) -> Path:
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        pyproject = candidate / "pyproject.toml"
        if (
            pyproject.exists()
            and (candidate / "configs").exists()
            and (candidate / "python" / "finssim_core").exists()
        ):
            return candidate
    return current


def _backend_spec(workspace_root: Path, backend: str) -> BackendSpec:
    specs = {
        "rl": BackendSpec("rl", workspace_root / "python" / "finssim_rl", "finssim-rl"),
        "marl": BackendSpec("marl", workspace_root / "python" / "finssim_marl", "finssim-marl"),
        "marllib": BackendSpec(
            "marllib",
            workspace_root / "python" / "finssim_marl",
            "finssim-marl",
            ("--extra", "marllib"),
        ),
        "umi": BackendSpec("umi", workspace_root / "python" / "finssim_umi", "finssim-umi"),
    }
    return specs[backend]


def _kebab(name: str) -> str:
    return name.replace("_", "-")


def _append_override_args(command: list[str], overrides: dict[str, Any]) -> None:
    for key, value in overrides.items():
        flag = f"--{_kebab(str(key))}"
        if value is None:
            continue
        if isinstance(value, bool):
            command.append(flag if value else f"--no-{_kebab(str(key))}")
        elif isinstance(value, (list, tuple)):
            command.append(flag)
            command.extend(str(item) for item in value)
        elif isinstance(value, (str, int, float)):
            command.extend([flag, str(value)])
        else:
            raise typer.BadParameter(
                f"trainer.overrides.{key} must be a scalar, bool, list, or tuple"
            )


def _resolved_config_payload(
    experiment_config: FinsSimExperimentConfig,
    output_dir: Path,
) -> dict[str, Any]:
    return {
        "base_config": experiment_config.base_config,
        "experiment": dataclasses.asdict(experiment_config.experiment),
        "unity": experiment_config.unity_overrides(),
        "trainer": dataclasses.asdict(experiment_config.trainer),
        "artifacts": {
            "output_dir": str(output_dir),
            "logs_dir": str(output_dir / "logs"),
            "checkpoints_dir": str(output_dir / "checkpoints"),
            "tensorboard_dir": str(output_dir / "tensorboard"),
        },
    }


def _build_backend_command(
    *,
    spec: BackendSpec,
    action: str,
    experiment_config: FinsSimExperimentConfig,
    output_dir: Path,
    resolved_config_path: Path,
) -> list[str]:
    unity = experiment_config.unity
    backend_action = "marllib-train" if spec.name == "marllib" and action == "train" else action
    command = [
        "uv",
        "run",
        *spec.uv_args,
        spec.executable,
        backend_action,
        "--config",
        experiment_config.base_config,
        "--exp-name",
        experiment_config.experiment.name,
        "--output-dir",
        str(output_dir),
        "--resolved-config",
        str(resolved_config_path),
    ]

    if experiment_config.has_unity_override("env_base_port"):
        command.extend(["--env-base-port", str(unity.env_base_port)])
    if experiment_config.has_unity_override("time_scale"):
        command.extend(["--time-scale", str(unity.time_scale)])

    if action == "train" and experiment_config.has_unity_override("num_envs"):
        command.extend(["--num-envs", str(unity.num_envs)])
    elif spec.name == "marl" and experiment_config.has_unity_override("num_envs"):
        command.extend(["--num-envs", str(unity.num_envs)])

    if experiment_config.has_unity_override("env_path") and unity.env_path:
        command.extend(["--env-path", unity.env_path])

    if spec.name == "rl" and experiment_config.has_unity_override("port_offset"):
        command.extend(["--port-offset", str(unity.port_offset)])

    if experiment_config.has_unity_override("no_graphics") and not unity.no_graphics:
        command.append("--show-graphics")

    _append_override_args(command, experiment_config.trainer.overrides)
    return command


def _run_backend(
    backend: str,
    action: str,
    config: Path,
    dry_run: bool,
) -> None:
    workspace_root = _find_workspace_root()
    spec = _backend_spec(workspace_root, backend)
    experiment_config = load_experiment_config(config)
    if experiment_config.backend != backend:
        raise typer.BadParameter(
            f"Config backend is '{experiment_config.backend}', but command targets '{backend}'"
        )

    artifacts_root = default_artifacts_root(workspace_root)
    run_dir = artifacts_root / "runs" / backend / experiment_config.experiment.name
    resolved_config_path = run_dir / "resolved_config.yaml"
    command = _build_backend_command(
        spec=spec,
        action=action,
        experiment_config=experiment_config,
        output_dir=run_dir,
        resolved_config_path=resolved_config_path,
    )

    if dry_run:
        typer.echo(f"Backend cwd: {spec.directory}")
        typer.echo(f"Output dir: {run_dir}")
        typer.echo(f"Command: {shlex.join(command)}")
        return

    layout = create_artifact_layout(
        backend,
        experiment_config.experiment.name,
        artifacts_root,
        create=False,
    )
    layout.run_dir.mkdir(parents=True, exist_ok=True)
    resolved_config = _resolved_config_payload(experiment_config, layout.run_dir)
    write_run_metadata(
        layout.run_dir,
        backend=backend,
        config_path=experiment_config.path,
        run_name=experiment_config.experiment.name,
        seed=experiment_config.experiment.seed,
        unity_env_path=experiment_config.unity_overrides().get("env_path"),
        num_envs=experiment_config.unity_overrides().get("num_envs"),
        env_base_port=experiment_config.unity_overrides().get("env_base_port"),
        resolved_config=resolved_config,
        command=command,
        git_root=workspace_root,
    )

    subprocess.run(command, cwd=spec.directory, check=True)


@app.callback()
def main() -> None:
    """Manage FinsSim experiments and runtime backends."""


@app.command()
def info() -> None:
    """Print the current FinsSim workspace layout."""
    workspace_root = _find_workspace_root()
    typer.echo("FinsSim workspace initialized.")
    typer.echo(f"Workspace root: {workspace_root}")
    typer.echo(f"RL backend: {_backend_spec(workspace_root, 'rl').directory}")
    typer.echo(f"MARL backend: {_backend_spec(workspace_root, 'marl').directory}")
    typer.echo(f"MARLlib backend: {_backend_spec(workspace_root, 'marllib').directory}")
    typer.echo(f"UMI backend: {_backend_spec(workspace_root, 'umi').directory}")
    typer.echo(f"Artifacts: {default_artifacts_root(workspace_root)}")


@rl_app.command()
def train(
    config: Path = typer.Option(
        ...,
        "--config",
        "-c",
        exists=True,
        file_okay=True,
        dir_okay=False,
        help="FinsSim RL experiment YAML.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print the backend command without launching Unity.",
    ),
) -> None:
    """Launch or preview a single-agent RL training run."""
    _run_backend("rl", "train", config, dry_run)


@rl_app.command()
def eval(
    config: Path = typer.Option(
        ...,
        "--config",
        "-c",
        exists=True,
        file_okay=True,
        dir_okay=False,
        help="FinsSim RL evaluation YAML.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print the backend command without launching Unity.",
    ),
) -> None:
    """Launch or preview a single-agent RL evaluation run."""
    _run_backend("rl", "eval", config, dry_run)


@marl_app.command()
def train(
    config: Path = typer.Option(
        ...,
        "--config",
        "-c",
        exists=True,
        file_okay=True,
        dir_okay=False,
        help="FinsSim MARL experiment YAML.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print the backend command without launching Unity.",
    ),
) -> None:
    """Launch or preview a multi-agent RL training run."""
    _run_backend("marl", "train", config, dry_run)


@marl_app.command()
def eval(
    config: Path = typer.Option(
        ...,
        "--config",
        "-c",
        exists=True,
        file_okay=True,
        dir_okay=False,
        help="FinsSim MARL evaluation YAML.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print the backend command without launching Unity.",
    ),
) -> None:
    """Launch or preview a multi-agent RL evaluation run."""
    _run_backend("marl", "eval", config, dry_run)


marllib_app = typer.Typer(help="MARLlib benchmark backend commands.")


@marllib_app.command()
def train(
    config: Path = typer.Option(
        ...,
        "--config",
        "-c",
        exists=True,
        file_okay=True,
        dir_okay=False,
        help="FinsSim MARLlib benchmark YAML.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print the backend command without launching Unity.",
    ),
) -> None:
    """Launch or preview a MARLlib benchmark training run."""
    _run_backend("marllib", "train", config, dry_run)


@umi_app.command()
def rollout(
    config: Path = typer.Option(
        ...,
        "--config",
        "-c",
        exists=True,
        file_okay=True,
        dir_okay=False,
        help="FinsSim UMI rollout YAML.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print the backend command without launching Unity or policy inference.",
    ),
) -> None:
    """Launch or preview a UMI imitation-policy rollout in FinsSim."""
    _run_backend("umi", "rollout", config, dry_run)


app.add_typer(rl_app, name="rl")
app.add_typer(marl_app, name="marl")
app.add_typer(marllib_app, name="marllib")
app.add_typer(umi_app, name="umi")
