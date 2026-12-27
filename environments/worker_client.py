"""Parent-side worker client over localhost TCP + subprocess.Popen (no gym imports)."""
from __future__ import annotations

import atexit
import json
import os
import signal
import socket
import subprocess
import tempfile
import time
from pathlib import Path

from environments.worker_protocol import recv_msg, send_msg

REPO_ROOT = Path(__file__).resolve().parent.parent
VALID_GAMES = ("pong", "maze", "mario")


def _default_interpreter(game: str) -> str:
    env_paths = REPO_ROOT / "env_paths.json"
    key = "mario_python" if game == "mario" else "gym_python"
    venv_name = ".venv-mario" if game == "mario" else ".venv-gym"
    if env_paths.is_file():
        try:
            data = json.loads(env_paths.read_text(encoding="utf-8"))
            p = data.get(key)
            if p and os.path.isfile(p) and os.access(p, os.X_OK):
                return str(p)
        except Exception:
            pass
    rel = Path(venv_name) / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return str(REPO_ROOT / rel)


class WorkerClient:
    """One isolated game environment subprocess with exact sensory/scorer separation."""

    def __init__(self, game: str, python_exe: str | None = None,
                 config: dict | None = None, timeout: float = 60.0):
        if game not in VALID_GAMES:
            raise ValueError(f"game must be one of {VALID_GAMES}, got {game!r}")
        self.game = game
        self.timeout = float(timeout)
        self._exe = os.path.abspath(python_exe) if python_exe else _default_interpreter(game)
        if not os.path.isfile(self._exe):
            raise FileNotFoundError(f"Worker Python executable not found: {self._exe}")
        self._proc: subprocess.Popen | None = None
        self._sock: socket.socket | None = None
        self._metadata: dict = {}
        self._closed = False
        self._log_f = None
        self._log_path: Path | None = None
        self._port_file: Path | None = None

        fd, log_path = tempfile.mkstemp(prefix=f"gar_{game}_worker_", suffix=".log")
        os.close(fd)
        self._log_path = Path(log_path)
        self._log_f = open(self._log_path, "wb")

        port_fd, port_path = tempfile.mkstemp(prefix="gar_worker_port_", suffix=".txt")
        os.close(port_fd)
        os.unlink(port_path)  # child creates atomically by write_text
        self._port_file = Path(port_path)

        env = os.environ.copy()
        env.pop("PYTHONHOME", None)
        # Ensure repo root importable without inheriting parent venv site-packages.
        env["PYTHONPATH"] = str(REPO_ROOT)
        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        self._proc = subprocess.Popen(
            [
                self._exe, "-u", "-m", "environments.worker_protocol",
                "--port-file", str(self._port_file),
                "--game", game, "--config-json", json.dumps(config or {}),
            ],
            cwd=str(REPO_ROOT), env=env,
            stdout=self._log_f, stderr=subprocess.STDOUT,
            start_new_session=(os.name != "nt"), creationflags=creationflags,
        )
        atexit.register(self.close)

        try:
            deadline = time.monotonic() + self.timeout
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    raise RuntimeError(self._failure_text("worker exited before opening socket"))
                if self._port_file.exists() and self._port_file.stat().st_size > 0:
                    try:
                        port = int(self._port_file.read_text(encoding="utf-8").strip())
                        break
                    except ValueError:
                        pass
                time.sleep(0.02)
            else:
                raise TimeoutError(self._failure_text("timed out waiting for worker port"))

            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(self.timeout)
            sock.connect(("127.0.0.1", port))
            self._sock = sock
            msg = recv_msg(sock)
            if msg.get("type") == "error":
                raise RuntimeError(f"Worker init error: {msg.get('error')}\n{msg.get('traceback', '')}")
            if msg.get("type") != "ready":
                raise RuntimeError(f"Unexpected worker handshake: {msg}")
            self._metadata = msg["metadata"]
        except Exception:
            self.close()
            raise

    @property
    def metadata(self) -> dict:
        return self._metadata

    @property
    def pid(self):
        return self._proc.pid if self._proc is not None else None

    @property
    def closed(self) -> bool:
        return self._closed

    def _log_tail(self) -> str:
        try:
            if self._log_f is not None and not self._log_f.closed:
                self._log_f.flush()
            if self._log_path is not None and self._log_path.exists():
                data = self._log_path.read_bytes()
                return data[-4000:].decode("utf-8", errors="replace")
        except Exception:
            pass
        return ""

    def _failure_text(self, msg: str) -> str:
        tail = self._log_tail()
        return f"{msg} (pid={self.pid})\n{tail}" if tail else f"{msg} (pid={self.pid})"

    def _request(self, payload: dict) -> dict:
        if self._closed or self._sock is None:
            raise RuntimeError("WorkerClient is closed")
        sock = self._sock
        sock.settimeout(self.timeout)
        try:
            send_msg(sock, payload)
            reply = recv_msg(sock)
        except socket.timeout as e:
            raise TimeoutError(self._failure_text(f"worker RPC timed out after {self.timeout}s: {payload.get('cmd')}")) from e
        except (EOFError, OSError) as e:
            raise RuntimeError(self._failure_text(f"worker connection lost on {payload.get('cmd')}: {e}")) from e
        if not reply.get("ok", False):
            raise RuntimeError(f"Worker command {payload.get('cmd')} failed: {reply.get('error')}\n{reply.get('traceback', '')}")
        return reply

    def reset(self, seed=None, options=None) -> dict:
        reply = self._request({"cmd": "reset", "seed": seed, "options": options})
        return {"agent": reply["agent"], "scorer": reply["scorer"]}

    def step(self, action: int) -> dict:
        reply = self._request({"cmd": "step", "action": int(action)})
        return {"agent": reply["agent"], "scorer": reply["scorer"]}

    def set_perm(self, perm) -> int:
        reply = self._request({"cmd": "set_perm", "perm": [int(x) for x in perm]})
        return int(reply["perm_id"])

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        sock, self._sock = self._sock, None
        proc, self._proc = self._proc, None

        if sock is not None:
            try:
                sock.settimeout(2.0)
                send_msg(sock, {"cmd": "close"})
                # Drain close ack if sent (ignore timeouts).
                try:
                    recv_msg(sock)
                except Exception:
                    pass
            except Exception:
                pass
            try:
                sock.close()
            except Exception:
                pass

        if proc is not None:
            try:
                proc.wait(timeout=3.0)
            except Exception:
                if os.name != "nt":
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except Exception:
                        pass
                try:
                    proc.terminate()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    if os.name != "nt":
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except Exception:
                            pass
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    try:
                        proc.wait(timeout=2.0)
                    except Exception:
                        pass

        for path in (self._port_file, self._log_path):
            if path is not None:
                try:
                    path.unlink(missing_ok=True)
                except Exception:
                    pass
        if self._log_f is not None:
            try:
                self._log_f.close()
            except Exception:
                pass

    def __enter__(self) -> "WorkerClient":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
