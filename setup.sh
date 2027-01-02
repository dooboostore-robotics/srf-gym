#!/usr/bin/env bash
# 학습용 파이썬 환경 (.venv) 을 만든다. torch · mujoco · warp 는 받지 않고 이미 깔린 venv 의 것을 읽기만 한다.
#   쓰는 법: ./setup.sh <torch · mujoco-warp 가 깔린 venv 폴더>
set -euo pipefail
base=${1:?"쓰는 법: ./setup.sh <torch · mujoco-warp 가 깔린 venv 폴더>"}
here=$(cd "$(dirname "$0")" && pwd)
site=$(echo "$base"/lib/python3.12/site-packages)
[ -d "$site/torch" ] && [ -d "$site/mujoco_warp" ] || { echo "torch · mujoco_warp 가 없다: $site" >&2; exit 1; }

python3.12 -m venv "$here/.venv"
printf '%s\n%s\n' "$site" "$here/src" > "$here/.venv/lib/python3.12/site-packages/base.pth"  # 읽는 자리 둘: 큰 묶음 · srf_gym
pip=("$here/.venv/bin/python" -m pip install --no-cache-dir --disable-pip-version-check)
"${pip[@]}" --dry-run -r "$here/requirements.txt" > "$here/.venv/plan.txt"
if grep "Would install" "$here/.venv/plan.txt" | grep -Eiq ' (torch|torchvision|mujoco|mujoco-warp|warp-lang|nvidia[a-z0-9-]*|numpy)-[0-9]'; then
  echo "이미 있어야 할 큰 묶음을 다시 받으려 한다. 멈춘다:" >&2
  grep "Would install" "$here/.venv/plan.txt" >&2
  exit 1
fi
"${pip[@]}" -r "$here/requirements.txt"
