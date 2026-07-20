#!/usr/bin/env bash

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "Source this script instead of executing it:" >&2
  echo "  source ./scripts/source_ros2_uv.sh" >&2
  exit 1
fi

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd -- "${WORKSPACE_DIR}/.." && pwd)"
VENV_DIR="${WORKSPACE_DIR}/.venv"
SKIP_INSTALL_SETUP=0

for arg in "$@"; do
  case "${arg}" in
    --)
      ;;
    --skip-install-setup)
      SKIP_INSTALL_SETUP=1
      ;;
    *)
      echo "Unknown option for source_ros2_uv.sh: ${arg}" >&2
      return 1
      ;;
  esac
done

if [ ! -f "${VENV_DIR}/bin/activate" ]; then
  echo "Virtual environment not found at ${VENV_DIR}." >&2
  echo "Run ${WORKSPACE_DIR}/scripts/bootstrap_uv_env.sh first." >&2
  return 1
fi

set +u
source /opt/ros/humble/setup.bash
source "${VENV_DIR}/bin/activate"
set -u

export FINSSIM_REPO_ROOT="${REPO_ROOT}"
export PYTHONNOUSERSITE=1
export COLCON_PYTHON_EXECUTABLE="${VENV_DIR}/bin/python"
export PYTHON_EXECUTABLE="${VENV_DIR}/bin/python"

VENV_SITE_PACKAGES="$("${VENV_DIR}/bin/python" -c 'import site; print(site.getsitepackages()[0])')"
case ":${PYTHONPATH:-}:" in
  *":${VENV_SITE_PACKAGES}:"*)
    ;;
  *)
    export PYTHONPATH="${VENV_SITE_PACKAGES}${PYTHONPATH:+:${PYTHONPATH}}"
    ;;
esac

if [ "${SKIP_INSTALL_SETUP}" -eq 0 ]; then
  if [ ! -f "${WORKSPACE_DIR}/install/setup.bash" ]; then
    echo "Workspace install/setup.bash not found." >&2
    echo "Run ${WORKSPACE_DIR}/scripts/colcon_build_uv.sh first." >&2
    return 1
  fi
  set +u
  source "${WORKSPACE_DIR}/install/setup.bash"
  set -u
fi
