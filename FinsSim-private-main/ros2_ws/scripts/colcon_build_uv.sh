#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${WORKSPACE_DIR}/.venv"

if [ ! -f "${VENV_DIR}/bin/activate" ]; then
  echo "Virtual environment not found at ${VENV_DIR}." >&2
  echo "Run ${WORKSPACE_DIR}/scripts/bootstrap_uv_env.sh first." >&2
  exit 1
fi

source /opt/ros/humble/setup.bash
source "${VENV_DIR}/bin/activate"

export FINSSIM_REPO_ROOT="$(cd -- "${WORKSPACE_DIR}/.." && pwd)"
export COLCON_PYTHON_EXECUTABLE="${VENV_DIR}/bin/python"
export PYTHON_EXECUTABLE="${VENV_DIR}/bin/python"

cd "${WORKSPACE_DIR}"
colcon build \
  "$@" \
  --cmake-args \
  -DPython3_EXECUTABLE="${VENV_DIR}/bin/python" \
  -DPYTHON_EXECUTABLE="${VENV_DIR}/bin/python"

while IFS= read -r -d '' script_path; do
  first_line="$(head -n 1 "${script_path}" || true)"
  if [[ "${first_line}" == "#!/usr/bin/python3" ]]; then
    sed -i "1s|^#!/usr/bin/python3$|#!${VENV_DIR}/bin/python|" "${script_path}"
  fi
done < <(find "${WORKSPACE_DIR}/install" -type f -path "*/lib/*/*" -perm -111 -print0)
