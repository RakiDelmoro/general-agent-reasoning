#!/usr/bin/env bash
# Set up three isolated Python environments for GAR on Linux/WSL2.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PATH="$HOME/.local/bin:$PATH"
# Optional native filesystem location for venvs (e.g. when repo lives on WSL 9p mount).
# Symlinks .venv, .venv-gym, .venv-mario in repo root keep standard paths valid.
VENV_HOME="${GAR_VENV_HOME:-$ROOT}"
if [[ "$VENV_HOME" != "$ROOT" ]]; then
  mkdir -p "$VENV_HOME"
  [[ -L "$ROOT/.venv" || ! -e "$ROOT/.venv" ]] && ln -sfn "$VENV_HOME/.venv" "$ROOT/.venv"
  [[ -L "$ROOT/.venv-gym" || ! -e "$ROOT/.venv-gym" ]] && ln -sfn "$VENV_HOME/.venv-gym" "$ROOT/.venv-gym"
  [[ -L "$ROOT/.venv-mario" || ! -e "$ROOT/.venv-mario" ]] && ln -sfn "$VENV_HOME/.venv-mario" "$ROOT/.venv-mario"
fi

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
  for cand in python3.12 python3.11 python3; do
    if command -v "$cand" >/dev/null 2>&1; then PYTHON_BIN="$(command -v "$cand")"; break; fi
  done
fi

CUDA_AGENT=""
for cand in "${PYTHON_BIN:-}" python3.12 python3.11 python3; do
  [[ -n "$cand" && -x "$cand" || -n "$cand" && -f "$cand" ]] || continue
  if "$cand" - <<'PY' >/dev/null 2>&1
import torch
assert torch.cuda.is_available() and torch.version.cuda is not None
major, minor = map(int, torch.version.cuda.split('.')[:2])
assert (major, minor) >= (12, 8)
x = torch.randn(64, 64, device='cuda') @ torch.randn(64, 64, device='cuda')
assert torch.isfinite(x).all()
PY
  then CUDA_AGENT="$cand"; break; fi
done

install_uv_python() {
  local ver="$1"
  if command -v uv >/dev/null 2>&1; then
    uv python install "$ver" >/dev/null
    uv python find "$ver"
    return 0
  fi
  return 1
}

if [[ -z "$CUDA_AGENT" ]]; then
  if [[ -x .venv/bin/python ]] && .venv/bin/python -c "import torch, yaml, pytest, matplotlib, psutil" >/dev/null 2>&1; then
    CUDA_AGENT="$ROOT/.venv/bin/python"
  elif command -v uv >/dev/null 2>&1; then
    PY312="$(install_uv_python 3.12)"
    uv venv --python "$PY312" .venv
    uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu128 torch
    uv pip install --python .venv/bin/python numpy pyyaml pytest matplotlib psutil pillow
    CUDA_AGENT="$ROOT/.venv/bin/python"
  else
    PY312="${PYTHON_BIN:-python3}"
    "$PY312" -m venv .venv
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch
    .venv/bin/python -m pip install -r requirements-agent.txt
    CUDA_AGENT="$ROOT/.venv/bin/python"
  fi
fi

find_py_for_gym() {
  if command -v uv >/dev/null 2>&1; then install_uv_python 3.12 && return 0; fi
  for c in python3.12 python3.11 python3.10; do command -v "$c" >/dev/null && { command -v "$c"; return 0; }; done
  return 1
}
PYGYM="$(find_py_for_gym || true)"
if [[ -z "$PYGYM" ]]; then echo "ERROR: Python 3.10-3.12 not found for .venv-gym" >&2; exit 1; fi
if command -v uv >/dev/null 2>&1; then
  [[ -x .venv-gym/bin/python ]] || uv venv --python "$PYGYM" .venv-gym
  uv pip install --python .venv-gym/bin/python "gymnasium>=1.0" "ale-py>=0.9" minigrid numpy pillow
else
  [[ -x .venv-gym/bin/python ]] || "$PYGYM" -m venv .venv-gym
  .venv-gym/bin/python -m pip install "gymnasium>=1.0" "ale-py>=0.9" minigrid numpy pillow
fi
.venv-gym/bin/python - <<'PY'
import gymnasium as gym, ale_py, minigrid
gym.register_envs(ale_py)
e = gym.make('ALE/Pong-v5', frameskip=1, repeat_action_probability=0.0, render_mode='rgb_array')
o, _ = e.reset(seed=0)
for i in range(5): o, r, term, trunc, info = e.step(0)
assert o.shape[2] == 3
e.close()
m = gym.make('MiniGrid-FourRooms-v0', render_mode='rgb_array')
m.reset(seed=12345)
for i in range(5): m.step(0)
f = m.render()
assert f.ndim == 3 and f.shape[2] == 3
m.close()
print('Pong + Maze smoke OK')
PY

PY313=""
for c in python3.13 /root/.local/bin/python3.13; do
  if command -v "$c" >/dev/null 2>&1 || [[ -x "$c" ]]; then PY313="$c"; break; fi
done
if [[ -z "$PY313" ]] && command -v uv >/dev/null 2>&1; then PY313="$(install_uv_python 3.13 || true)"; fi

MARIO_PY="null"
MARIO_STATUS='"PENDING_PYTHON313"'
if [[ -n "$PY313" ]]; then
  if command -v uv >/dev/null 2>&1; then
    [[ -x .venv-mario/bin/python ]] || uv venv --python "$PY313" .venv-mario
    uv pip install --python .venv-mario/bin/python --only-binary :all: "gym-super-mario-bros==9.1.0" "nes-py==9.0.1" numpy pillow
  else
    [[ -x .venv-mario/bin/python ]] || "$PY313" -m venv .venv-mario
    .venv-mario/bin/python -m pip install --only-binary :all: "gym-super-mario-bros==9.1.0" "nes-py==9.0.1" numpy pillow
  fi
  if .venv-mario/bin/python - <<'PY'
import gym_super_mario_bros, nes_py, gymnasium as gym
from nes_py.wrappers import JoypadSpace
base = gym.make('SuperMarioBros-1-1-v0', max_episode_steps=4500, render_mode='rgb_array')
env = JoypadSpace(base, [[], ['right']])
o, _ = env.reset()
for _ in range(5): o, r, term, trunc, info = env.step(1)
f = env.render()
assert o.ndim == 3 and f.ndim == 3
env.close()
print('Mario obs shape', o.shape, 'render shape', f.shape)
PY
  then
    MARIO_PY="\"$ROOT/.venv-mario/bin/python\""
    MARIO_STATUS='"READY"'
  else
    MARIO_PY="\"$ROOT/.venv-mario/bin/python\""
    MARIO_STATUS='"RENDER_OR_INSTALL_FAILED"'
  fi
fi

cat > env_paths.json <<EOF
{
  "agent_python": "$CUDA_AGENT",
  "gym_python": "$ROOT/.venv-gym/bin/python",
  "mario_python": $MARIO_PY,
  "mario_status": $MARIO_STATUS
}
EOF

"$CUDA_AGENT" - <<'PY'
import torch
print('Agent torch:', torch.__version__, 'CUDA:', torch.version.cuda, 'available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('Device:', torch.cuda.get_device_name(0), 'capability:', torch.cuda.get_device_capability(0))
    a = torch.randn(512, 512, device='cuda'); b = a @ a
    torch.cuda.synchronize()
    print('CUDA matmul OK:', float(b.sum()))
PY
cat env_paths.json
