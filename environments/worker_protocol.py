"""Child worker server over localhost TCP with length-prefixed pickle frames.

Never imports gymnasium/ale_py at module import time: runs under each game venv's own
Python executable launched via subprocess.Popen (avoids cross-version multiprocessing
spawn stdlib/sys.path contamination, e.g. Python 3.12 parent -> Python 3.13 Mario child).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import socket
import struct
import sys
import traceback
from pathlib import Path

_HEADER = struct.Struct(">Q")
AGENT_KEYS = ("rgb", "reward", "terminated", "truncated")


def send_msg(sock: socket.socket, obj) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(_HEADER.pack(len(payload)) + payload)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("peer closed socket")
        buf.extend(chunk)
    return bytes(buf)


def recv_msg(sock: socket.socket):
    header = _recv_exact(sock, _HEADER.size)
    (n,) = _HEADER.unpack(header)
    if n > 512 * 1024 * 1024:
        raise ValueError(f"Refusing oversized frame of {n} bytes")
    return pickle.loads(_recv_exact(sock, n))


def perm_to_id(p) -> int:
    """Deterministic Lehmer rank: 0 for identity, small integer otherwise."""
    p = [int(x) for x in p]
    rank = 0
    n = len(p)
    for i in range(n):
        smaller = sum(1 for j in range(i + 1, n) if p[j] < p[i])
        fact = 1
        for k in range(2, n - i):
            fact *= k
        rank += smaller * fact
    return int(rank)


def _find_perm_wrapper(env):
    cur = env
    while cur is not None:
        if hasattr(cur, "perm") and hasattr(cur, "set_perm") and hasattr(cur, "swap_indices"):
            return cur
        cur = getattr(cur, "env", None)
    return None


def _to_scalars(info: dict | None) -> dict:
    import numpy as np

    out = {}
    if not isinstance(info, dict):
        return out
    for k, v in info.items():
        if isinstance(v, (bool, int, float, str)):
            out[k] = v
        elif isinstance(v, np.generic):
            item = v.item()
            if isinstance(item, (bool, int, float, str)):
                out[k] = item
    return out


def _agent_payload(obs, reward, term, trunc) -> dict:
    import numpy as np

    rgb = np.ascontiguousarray(np.asarray(obs, dtype=np.uint8))
    if rgb.shape != (64, 64, 3):
        raise RuntimeError(f"agent rgb must be (64,64,3), got {rgb.shape}")
    return {
        "rgb": rgb,
        "reward": float(reward),
        "terminated": bool(term),
        "truncated": bool(trunc),
    }


def _make_game_env(game: str, config: dict):
    if game == "pong":
        from environments.pong_worker import make_env
    elif game == "maze":
        from environments.maze_worker import make_env
    elif game == "mario":
        from environments.mario_worker import make_env
    else:
        raise ValueError(f"unknown game {game!r}; expected 'pong', 'maze', or 'mario'")
    return make_env(config or {})


def _serve_session(sock: socket.socket, env, metadata: dict) -> None:
    perm_wrapper = _find_perm_wrapper(env)
    current_perm_id = perm_to_id(perm_wrapper.perm) if perm_wrapper is not None else 0
    raw_frames_total = 0
    episode_raw_frames = 0
    episode_return_raw = 0.0
    episode_return_agent = 0.0
    episode_decision_steps = 0

    def build_scorer(info, raw_advanced, native_reward, agent_reward, term=False, trunc=False):
        nonlocal raw_frames_total, episode_raw_frames, episode_return_raw
        nonlocal episode_return_agent, episode_decision_steps
        scorer = _to_scalars(info)
        scorer["terminated"] = bool(term)
        scorer["truncated"] = bool(trunc)
        n_adv = int(raw_advanced)
        raw_frames_total += n_adv
        episode_raw_frames += n_adv
        episode_return_raw += float(native_reward)
        episode_return_agent += float(agent_reward)
        episode_decision_steps += 1
        scorer.update({
            "raw_frames_advanced": n_adv,
            "raw_frames_total": int(raw_frames_total),
            "episode_raw_frames": int(episode_raw_frames),
            "episode_return_raw": float(episode_return_raw),
            "episode_decision_steps": int(episode_decision_steps),
            "episode_return": float(episode_return_agent),
            "episode_length": int(episode_decision_steps),
            "perm_id": int(current_perm_id),
        })
        return scorer

    try:
        while True:
            try:
                msg = recv_msg(sock)
            except (EOFError, OSError, ConnectionError):
                break

            cmd = msg.get("cmd")
            if cmd == "close":
                try:
                    env.close()
                except Exception:
                    pass
                try:
                    send_msg(sock, {"ok": True})
                except Exception:
                    pass
                break
            elif cmd == "reset":
                try:
                    obs, info = env.reset(seed=msg.get("seed"), options=msg.get("options"))
                    episode_raw_frames = 0
                    episode_return_raw = 0.0
                    episode_return_agent = 0.0
                    episode_decision_steps = 0
                    scorer = _to_scalars(info)
                    scorer.update({
                        "raw_frames_advanced": 0,
                        "raw_frames_total": int(raw_frames_total),
                        "episode_raw_frames": 0,
                        "episode_return_raw": 0.0,
                        "episode_decision_steps": 0,
                        "episode_return": 0.0,
                        "episode_length": 0,
                        "terminated": False,
                        "truncated": False,
                        "perm_id": int(current_perm_id),
                    })
                    send_msg(sock, {"ok": True, "agent": _agent_payload(obs, 0.0, False, False), "scorer": scorer})
                except Exception as e:
                    send_msg(sock, {"ok": False, "error": repr(e), "traceback": traceback.format_exc()})
            elif cmd == "step":
                try:
                    obs, reward, term, trunc, info = env.step(int(msg["action"]))
                    info = info or {}
                    native_r = float(info.get("native_reward_sum", reward))
                    n_adv = int(info.get("raw_frames_advanced", 1))
                    scorer = build_scorer(info, n_adv, native_r, reward, term, trunc)
                    send_msg(sock, {"ok": True, "agent": _agent_payload(obs, reward, term, trunc), "scorer": scorer})
                except Exception as e:
                    try:
                        send_msg(sock, {"ok": False, "error": repr(e), "traceback": traceback.format_exc()})
                    except Exception:
                        break
            elif cmd == "set_perm":
                try:
                    perm_val = [int(x) for x in msg["perm"]]
                    if perm_wrapper is None:
                        raise RuntimeError("worker env has no ActionPermutationWrapper")
                    perm_wrapper.set_perm(perm_val)
                    current_perm_id = perm_to_id(perm_wrapper.perm)
                    send_msg(sock, {"ok": True, "perm_id": int(current_perm_id)})
                except Exception as e:
                    send_msg(sock, {"ok": False, "error": repr(e), "traceback": traceback.format_exc()})
            else:
                send_msg(sock, {"ok": False, "error": f"unknown command {cmd!r}", "traceback": ""})
    finally:
        try:
            env.close()
        except Exception:
            pass


def run_server(port_file: str, game: str, config: dict) -> None:
    # Child process group/session already created by Popen(start_new_session=True).
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = int(srv.getsockname()[1])
    Path(port_file).write_text(str(port), encoding="utf-8")

    sock = None
    env = None
    try:
        srv.settimeout(60.0)
        sock, _ = srv.accept()
        sock.settimeout(None)
        try:
            env, metadata = _make_game_env(game, config)
        except Exception as e:
            send_msg(sock, {"type": "error", "error": repr(e), "traceback": traceback.format_exc()})
            return
        send_msg(sock, {"type": "ready", "metadata": metadata})
        _serve_session(sock, env, metadata)
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass
        srv.close()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--port-file", required=True)
    p.add_argument("--game", required=True)
    p.add_argument("--config-json", required=True)
    args = p.parse_args(argv)
    run_server(args.port_file, args.game, json.loads(args.config_json))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
