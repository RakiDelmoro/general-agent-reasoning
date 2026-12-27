"""Canonical GAR-1 agent implementation (closed-form, non-backpropagating)."""
from __future__ import annotations

import copy
import gc
from collections import deque
from time import perf_counter
from typing import Any

import numpy as np
import torch

from gar.core.adapters import gray_to_uint8, rgb_to_gray
from gar.core.config import validate_config
from gar.core.lens import SensoryLens
from gar.core.memory import EpisodicMemory
from gar.core.model import RuleBook
from gar.core.policy import blend_values, choose_action
from gar.core.referee import STEADY, SURPRISE, Referee


def _clone_nested(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone()
    if isinstance(obj, dict):
        return {k: _clone_nested(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_nested(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_nested(v) for v in obj)
    return copy.deepcopy(obj)


class GAR1:
    """Given five-part GAR-1 architecture. Plain Python + tensors, no gradients."""

    def __init__(
        self,
        cfg: dict[str, Any],
        action_dim: int,
        device: str = "cuda",
        seed: int = 0,
        shared_warmup: list | None = None,
    ):
        cfg = copy.deepcopy(cfg)
        validate_config(cfg)
        self.cfg = cfg
        self.action_dim = int(action_dim)
        self.device = torch.device(device)
        self.device_str = str(device)
        self.seed = int(seed)
        self._eval_mode = False

        self.lens = SensoryLens(cfg["lens"], self.action_dim, self.device_str)
        self.memory = EpisodicMemory(
            cfg["memory"], self.action_dim, self.lens.d_k, d_z=self.lens.d_z, device=self.device_str
        )
        self.model = RuleBook(
            cfg["model"], self.action_dim, self.lens.d_z, self.device_str,
            freeze_clip=float(cfg["lens"]["freeze_clip"]),
        )
        self.referee = Referee(cfg["referee"], cfg["model"], cfg["memory"])

        self.rng_warmup = torch.Generator(device="cpu")
        self.rng_eps = torch.Generator(device="cpu")
        self.rng_cem = torch.Generator(device="cpu")
        self.rng_tidy_cpu = torch.Generator(device="cpu")
        self.rng_warmup.manual_seed(self.seed * 1000003 + 11)
        self.rng_eps.manual_seed(self.seed * 1000003 + 23)
        self.rng_cem.manual_seed(self.seed * 1000003 + 37)
        self.rng_tidy_cpu.manual_seed(self.seed * 1000003 + 41)

        self.shared_warmup = shared_warmup
        self.has_pending = False
        self.pending: dict[str, Any] | None = None
        self.warm_records: list[tuple] | None = []
        self.decision_count = 0  # total completed decisions, including warm-up
        self.decision_step = 0   # alias counter kept equal to decision_count
        self.eval_decision_count = 0
        self.frozen_lens_hash: str | None = None
        self.warmup_records_deleted = False

        self.prev_f_tilde: torch.Tensor | None = None
        self.h_fast = torch.zeros(self.lens.d_f, device=self.device, dtype=torch.float32)
        self.h_slow = torch.zeros(self.lens.d_f, device=self.device, dtype=torch.float32)

        self.telemetry = deque(maxlen=512)
        self.last_telemetry: dict[str, Any] = {}
        self.surprise_steps = 0
        self.surprise_openings = 0
        self.chapter_tags = 0
        self.steady_steps = 0
        self.false_new_explore_steps = 0

    @property
    def lens_frozen(self) -> bool:
        return self.lens.lens_frozen

    @property
    def is_eval_mode(self) -> bool:
        return self._eval_mode

    def eval_mode(self, flag: bool = True) -> None:
        self._eval_mode = bool(flag)

    def set_shared_warmup(self, warmup_transitions: list) -> None:
        if self.decision_count != 0 or self.lens_frozen:
            raise RuntimeError("set_shared_warmup must be called before warm-up begins")
        self.shared_warmup = warmup_transitions

    def lens_sha256(self) -> str | None:
        h = self.lens.lens_sha256()
        if h is not None:
            if self.frozen_lens_hash is None:
                self.frozen_lens_hash = h
            elif self.frozen_lens_hash != h:
                raise RuntimeError("Frozen lens tensors changed after freeze!")
        return h

    @torch.no_grad()
    def _gray_u8_cpu(self, img: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(img, np.ndarray) and img.dtype == np.uint8 and img.shape == (64, 64):
            return torch.from_numpy(img.copy())
        if isinstance(img, torch.Tensor) and img.dtype == torch.uint8 and img.shape == (64, 64):
            return img.detach().cpu().clone()
        # Compute grayscale on CPU in float32 deterministically, then quantize once to uint8.
        gray = rgb_to_gray(np.asarray(img) if isinstance(img, np.ndarray) else img.detach().cpu().numpy(), "cpu")
        return gray_to_uint8(gray)

    @torch.no_grad()
    def q_blend_batch(self, z: torch.Tensor, k: torch.Tensor, current_chapter: int = 0):
        return blend_values(
            self.model, self.memory, self.cfg["policy"], float(self.cfg["memory"]["gamma"]),
            z, k, current_chapter=current_chapter,
            use_chapter_tags=bool(self.cfg["referee"]["use_chapter_tags"]),
            chapter_bonus=float(self.cfg["policy"]["chapter_bonus"]),
        )

    @torch.no_grad()
    def act(self, obs_rgb_uint8: np.ndarray | torch.Tensor) -> int:
        if self.has_pending:
            raise AssertionError("act() called with pending transition; call observe() first")
        if not self.lens_frozen:
            gray_u8_cpu = self._gray_u8_cpu(obs_rgb_uint8)
            override_record = None
            if self.shared_warmup is not None and self.decision_count < len(self.shared_warmup):
                rec = self.shared_warmup[self.decision_count]
                a_t = int(rec[1])
                override_record = (
                    self._gray_u8_cpu(rec[0]), int(rec[1]), float(rec[2]),
                    self._gray_u8_cpu(rec[3]), bool(rec[4]), bool(rec[5]),
                )
            else:
                a_t = int(torch.randint(0, self.action_dim, (1,), generator=self.rng_warmup).item())
            self.pending = {
                "warmup": True, "a_t": a_t, "gray_u8_cpu": gray_u8_cpu,
                "override_record": override_record,
            }
            self.has_pending = True
            return int(a_t)

        gray_u8_dev = self._gray_u8_cpu(obs_rgb_uint8).to(self.device)
        f_t = self.lens.f_tilde(gray_u8_dev)
        hf_t = 0.5 * self.h_fast + 0.5 * f_t
        hs_t = 0.9 * self.h_slow + 0.1 * f_t
        z_t = self.lens.build_z(f_t, self.prev_f_tilde)
        k_t = self.lens.build_key(z_t, f_t, hf_t, hs_t)

        q_blend, beta, details = blend_values(
            self.model, self.memory, self.cfg["policy"], float(self.cfg["memory"]["gamma"]),
            z_t.unsqueeze(0), k_t.unsqueeze(0), current_chapter=int(self.referee.chapter),
            use_chapter_tags=bool(self.cfg["referee"]["use_chapter_tags"]),
            chapter_bonus=float(self.cfg["policy"]["chapter_bonus"]),
            return_details=True,
        )
        a_t = choose_action(
            q_blend[0], z_t, k_t, self.model, self.memory, self.cfg["policy"],
            self.rng_eps, self.rng_cem, self._eval_mode,
        )
        if self.model.use_rulebook:
            # Exact pre-update RLS prediction and leverage, kept as GPU tensors (no act() sync).
            phi_t = self.model.make_phi(z_t)
            z_pred_hat = (phi_t @ self.model.W[a_t])[: self.lens.d_z]
            lev_t = phi_t @ self.model.P[a_t] @ phi_t
        else:
            z_pred_hat = torch.zeros_like(z_t)
            lev_t = torch.tensor(0.0, device=self.device)
        self.pending = {
            "warmup": False, "f_tilde_t": f_t, "z_t": z_t, "k_t": k_t, "a_t": int(a_t),
            "z_pred_hat": z_pred_hat, "lev_t": torch.as_tensor(lev_t, device=self.device, dtype=torch.float32),
            "d1_t": details["d1"][0].detach(), "hf_t": hf_t, "hs_t": hs_t,
            "beta0": beta[0].detach(),
        }
        self.has_pending = True
        return int(a_t)

    @torch.no_grad()
    def observe(self, reward: float, next_obs_rgb_uint8: np.ndarray | torch.Tensor,
                terminated: bool, truncated: bool) -> None:
        if not self.has_pending or self.pending is None:
            raise AssertionError("observe() called without matching act()")

        if self.pending.get("warmup", False):
            term, trunc = bool(terminated), bool(truncated)
            rec = self.pending["override_record"]
            if rec is None:
                rec = (
                    self.pending["gray_u8_cpu"], int(self.pending["a_t"]), float(reward),
                    self._gray_u8_cpu(next_obs_rgb_uint8), term, trunc,
                )
            self.has_pending = False
            self.pending = None
            self._warmup_ingest(*rec)
            return

        nx = self._gray_u8_cpu(next_obs_rgb_uint8).to(self.device)
        f_next = self.lens.f_tilde(nx)
        p = self.pending

        if self._eval_mode:
            self._advance_traces(f_next, p["hf_t"], p["hs_t"], terminated, truncated)
            self.has_pending = False
            self.pending = None
            self.eval_decision_count += 1
            return

        z_next = self.lens.build_z(f_next, p["f_tilde_t"])
        hf_next = 0.5 * p["hf_t"] + 0.5 * f_next
        hs_next = 0.9 * p["hs_t"] + 0.1 * f_next
        k_next = self.lens.build_key(z_next, f_next, hf_next, hs_next)

        e_sq_t = ((z_next - p["z_pred_hat"]) ** 2).mean()
        scout_raw = self.memory.scout_transition(p["k_t"], int(p["a_t"]))
        parts = [e_sq_t.reshape(()), p["lev_t"].reshape(()), p["d1_t"].reshape(()), p["beta0"].reshape(())]
        if scout_raw is not None:
            kt_s, vals_s, pos_s, finite_s = scout_raw
            parts.extend([
                finite_s[0].float().reshape(()), pos_s[0].float().reshape(()), vals_s[0].float().reshape(())
            ])
        batch_scalars = torch.stack(parts).detach().cpu().tolist()
        e_sq_f, lev_f, d1_f, beta_f = (float(x) for x in batch_scalars[:4])

        out = self.referee.step({
            "e_sq": e_sq_f, "lev_t": lev_f, "d1_t": d1_f,
            "decision_step": self.decision_count, "mem_size": int(self.memory.size),
        })

        if out["surprise_opened"] and self.cfg["model"]["use_cov_inflate"]:
            eye = torch.eye(self.model.P.shape[-1], device=self.device, dtype=self.model.P.dtype)
            self.model.P.add_(float(self.cfg["model"]["cov_inflate_q"]) * eye)

        r_val = float(reward)
        term_for_boot = 1.0 if terminated else 0.0
        if self.model.use_rulebook:
            self.model.rls_update(p["a_t"], p["z_t"], z_next, r_val, out["lambda_rls_eff"])
            self.model.lstd_update(p["z_t"], z_next, r_val, term_for_boot)

        q_next, _ = self.q_blend_batch(z_next.unsqueeze(0), k_next.unsqueeze(0), int(out["chapter"]))
        v_next_max = q_next[0].max()
        precomp = None
        if scout_raw is not None:
            precomp = (*scout_raw, int(batch_scalars[5]), float(batch_scalars[6]), batch_scalars[4] > 0.5)
        self.memory.learn_transition(
            p["k_t"], int(p["a_t"]), r_val, z_next, k_next,
            term_for_boot, v_next_max, out["alpha_mem_eff"], self.decision_count,
            int(out["chapter"]), precomputed=precomp,
        )

        tidy_wall_ms = 0.0
        tidy_merged = 0
        if out["trigger_tidy"]:
            self.referee.last_tidy_step = self.decision_count
            self.referee.tidy_count += 1
            t0 = perf_counter()
            growth = self.memory.size - self.referee.size_at_last_tidy
            if growth >= int(self.cfg["referee"]["tidy_min_growth_to_merge"]):
                tidy_merged = self.memory.consolidate_merge(self.memory.merge_dist)
            self.referee.size_at_last_tidy = self.memory.size
            tidy_alpha = float(self.cfg["referee"]["tidy_alpha"])
            tidy_rounds = int(self.cfg["referee"]["tidy_rounds"])
            tidy_batch = int(self.cfg["referee"]["tidy_batch"])
            gamma_m = float(self.cfg["memory"]["gamma"])
            for _ in range(tidy_rounds):
                if self.memory.size == 0:
                    break
                perm = torch.randperm(self.memory.size, generator=self.rng_tidy_cpu)[: min(tidy_batch, self.memory.size)].to(self.device)
                zb = self.memory.z_next_feat[perm].clone()
                kb = self.memory.k_next[perm].clone()
                v_next, _ = self.q_blend_batch(zb, kb, int(self.referee.chapter))
                v_next_max_b = v_next.max(dim=1).values
                target = self.memory.r_bar[perm] + gamma_m * (1.0 - self.memory.p_done[perm]) * v_next_max_b
                self.memory.Q[perm] = (1.0 - tidy_alpha) * self.memory.Q[perm] + tidy_alpha * target
            tidy_wall_ms = (perf_counter() - t0) * 1000.0
            self.referee.cumulative_tidy_ms += tidy_wall_ms

        if terminated or truncated:
            self.referee.on_episode_end()

        if out["mode"] == SURPRISE:
            self.surprise_steps += 1
        else:
            self.steady_steps += 1
        if out["surprise_opened"]:
            self.surprise_openings += 1
        if out["chapter_opened"]:
            self.chapter_tags += 1
        if out["exploring_new_flag"]:
            self.false_new_explore_steps += 1

        self._advance_traces(f_next, p["hf_t"], p["hs_t"], terminated, truncated)
        self.has_pending = False
        self.pending = None
        self.decision_count += 1
        self.decision_step = self.decision_count

        tel = {
            "decision_step": self.decision_count,
            "e_sq": e_sq_f, "s_t": out["s_t"], "s_fast": out["s_fast"],
            "lev": lev_f, "d1": d1_f, "conf_mem": out["conf_mem"], "conf_rb": out["conf_rb"],
            "mode": int(out["mode"]), "chapter": int(out["chapter"]),
            "surprise_opened": bool(out["surprise_opened"]), "chapter_opened": bool(out["chapter_opened"]),
            "exploring_new_flag": bool(out["exploring_new_flag"]),
            "trigger_tidy": bool(out["trigger_tidy"]), "tidy_wall_ms": float(tidy_wall_ms),
            "tidy_merged": int(tidy_merged), "beta": float(beta_f),
            "lambda_rls": float(out["lambda_rls_eff"]), "alpha_mem": float(out["alpha_mem_eff"]),
            "memory_size": int(self.memory.size), "lens_frozen": True,
        }
        self.last_telemetry = tel
        self.telemetry.append(tel)

    @torch.no_grad()
    def _advance_traces(self, f_next: torch.Tensor, hf_t: torch.Tensor, hs_t: torch.Tensor,
                        terminated: bool, truncated: bool) -> None:
        if terminated or truncated:
            self.prev_f_tilde = None
            self.h_fast.zero_()
            self.h_slow.zero_()
        else:
            self.prev_f_tilde = f_next.clone()
            self.h_fast = hf_t.clone()
            self.h_slow = hs_t.clone()

    @torch.no_grad()
    def _warmup_ingest(self, gray_u8_t: torch.Tensor, a_t: int, r_t: float,
                       next_gray_u8: torch.Tensor, terminated: bool, truncated: bool) -> None:
        if self.lens_frozen:
            raise RuntimeError("_warmup_ingest called after lens freeze")
        self.warm_records.append((
            gray_u8_t.cpu(), int(a_t), float(r_t), next_gray_u8.cpu(), bool(terminated), bool(truncated)
        ))
        self.decision_count += 1
        self.decision_step = self.decision_count
        self.h_fast.zero_()
        self.h_slow.zero_()
        self.prev_f_tilde = None
        if len(self.warm_records) >= int(self.cfg["lens"]["warmup_steps"]):
            self._freeze_and_replay()

    @torch.no_grad()
    def run_shared_warmup(self, records: list) -> None:
        """Replay pre-recorded shared warm-up transitions without stepping the live env."""
        warmup_steps = int(self.cfg["lens"]["warmup_steps"])
        if self.lens_frozen or self.decision_count != 0 or self.has_pending:
            raise RuntimeError("run_shared_warmup requires a fresh agent before warm-up")
        if len(records) < warmup_steps:
            raise ValueError(f"Need at least {warmup_steps} shared warm-up records, got {len(records)}")

        # Vectorized CPU grayscale luminance quantization to uint8 (matches adapter round-trip).
        chunk_size = 256
        for start in range(0, warmup_steps, chunk_size):
            sub = records[start : min(start + chunk_size, warmup_steps)]
            rgb0 = np.stack([np.asarray(r[0], dtype=np.uint8) for r in sub]).astype(np.float32)
            rgb1 = np.stack([np.asarray(r[3], dtype=np.uint8) for r in sub]).astype(np.float32)
            g0 = np.clip(np.round(0.299 * rgb0[..., 0] + 0.587 * rgb0[..., 1] + 0.114 * rgb0[..., 2]), 0, 255).astype(np.uint8)
            g1 = np.clip(np.round(0.299 * rgb1[..., 0] + 0.587 * rgb1[..., 1] + 0.114 * rgb1[..., 2]), 0, 255).astype(np.uint8)
            for j, rec in enumerate(sub):
                self._warmup_ingest(
                    torch.from_numpy(g0[j]), int(rec[1]), float(rec[2]),
                    torch.from_numpy(g1[j]), bool(rec[4]), bool(rec[5]),
                )

    @torch.no_grad()
    def _freeze_and_replay(self) -> None:
        assert self.warm_records is not None
        t0 = perf_counter()
        self.lens.freeze_from_grays(self.warm_records)
        self.frozen_lens_hash = self.lens.lens_sha256()
        freeze_ms = (perf_counter() - t0) * 1000.0

        lambda_steady = float(self.cfg["model"]["rls_lambda_steady"])
        alpha_steady = float(self.cfg["memory"]["alpha_steady"])
        prev_f: torch.Tensor | None = None
        h_fast = torch.zeros(self.lens.d_f, device=self.device)
        h_slow = torch.zeros(self.lens.d_f, device=self.device)
        esq_list: list[torch.Tensor] = []
        lev_list: list[float] = []
        n_rec = len(self.warm_records)

        for i, (g0, a_t, r_t, g1, term, trunc) in enumerate(self.warm_records):
            f_t = self.lens.f_tilde(g0)
            hf_t = 0.5 * h_fast + 0.5 * f_t
            hs_t = 0.9 * h_slow + 0.1 * f_t
            z_t = self.lens.build_z(f_t, prev_f)
            k_t = self.lens.build_key(z_t, f_t, hf_t, hs_t)

            f_next = self.lens.f_tilde(g1)
            z_next = self.lens.build_z(f_next, f_t)
            hf_next = 0.5 * hf_t + 0.5 * f_next
            hs_next = 0.9 * hs_t + 0.1 * f_next
            k_next = self.lens.build_key(z_next, f_next, hf_next, hs_next)

            if self.model.use_rulebook:
                z_hat, _, lev = self.model.predict_single(a_t, z_t)
                esq_list.append(((z_next - z_hat) ** 2).mean().detach())
                lev_list.append(float(lev))
                self.model.rls_update(a_t, z_t, z_next, float(r_t), lambda_steady)
                self.model.lstd_update(z_t, z_next, float(r_t), 1.0 if term else 0.0)
            else:
                esq_list.append(torch.tensor(0.0, device=self.device))
                lev_list.append(0.0)

            q_next, _ = self.q_blend_batch(z_next.unsqueeze(0), k_next.unsqueeze(0), 0)
            v_next_max = q_next[0].max()
            self.memory.learn_transition(
                k_t, int(a_t), float(r_t), z_next, k_next,
                1.0 if term else 0.0, v_next_max, alpha_steady, i, 0,
            )

            if term or trunc:
                prev_f = None
                h_fast = torch.zeros_like(h_fast)
                h_slow = torch.zeros_like(h_slow)
            else:
                prev_f = f_next
                h_fast = hf_t
                h_slow = hs_t

        all_esq = torch.stack(esq_list)
        half = max(1, n_rec // 2)
        noise2 = max(float(all_esq[half:].mean().item()), 1e-6)
        ema_lev = max(sum(lev_list) / max(len(lev_list), 1), 1e-6)
        self.referee.initialize(noise2, ema_lev, self.decision_count, self.memory.size)

        self.prev_f_tilde = None
        self.h_fast.zero_()
        self.h_slow.zero_()
        self.has_pending = False
        self.pending = None
        self.warm_records = None
        self.warmup_records_deleted = True
        self.lens.cfg = dict(self.cfg["lens"])
        gc.collect()
        torch.cuda.synchronize(self.device) if self.device.type == "cuda" else None

        self.last_telemetry = {
            "event": "lens_freeze", "decision_step": self.decision_count,
            "lens_sha256": self.frozen_lens_hash, "lens_freeze_and_stats_ms": freeze_ms,
            "noise2_init": noise2, "ema_lev_init": ema_lev,
            "memory_size_after_warmup": int(self.memory.size),
            "warmup_e_sq_second_half_mean": noise2,
            "warm_records_deleted": True,
        }

    @torch.no_grad()
    def end_episode(self) -> None:
        self.has_pending = False
        self.pending = None
        self.prev_f_tilde = None
        self.h_fast.zero_()
        self.h_slow.zero_()
        if not self._eval_mode:
            self.referee.on_episode_end()

    def snapshot_for_eval(self) -> "GAR1":
        snap = GAR1(copy.deepcopy(self.cfg), self.action_dim, device=self.device_str, seed=self.seed)
        snap.load_state_dict(self.state_dict())
        snap.eval_mode(True)
        snap.has_pending = False
        snap.pending = None
        snap.prev_f_tilde = None
        snap.h_fast.zero_()
        snap.h_slow.zero_()
        snap.rng_cem.manual_seed(12345)
        snap.rng_eps.manual_seed(12345)
        return snap

    def state_dict(self) -> dict[str, Any]:
        return {
            "format_version": 1,
            "cfg": copy.deepcopy(self.cfg),
            "action_dim": self.action_dim,
            "seed": self.seed,
            "device_str": self.device_str,
            "eval_mode": self._eval_mode,
            "has_pending": self.has_pending,
            "pending": _clone_nested(self.pending),
            "warm_records": _clone_nested(self.warm_records),
            "decision_count": self.decision_count,
            "decision_step": self.decision_step,
            "eval_decision_count": self.eval_decision_count,
            "frozen_lens_hash": self.frozen_lens_hash,
            "warmup_records_deleted": self.warmup_records_deleted,
            "prev_f_tilde": None if self.prev_f_tilde is None else self.prev_f_tilde.detach().clone(),
            "h_fast": self.h_fast.detach().clone(),
            "h_slow": self.h_slow.detach().clone(),
            "lens": self.lens.state_dict(),
            "memory": self.memory.state_dict(),
            "model": self.model.state_dict(),
            "referee": self.referee.state_dict(),
            "rng_warmup": self.rng_warmup.get_state(),
            "rng_eps": self.rng_eps.get_state(),
            "rng_cem": self.rng_cem.get_state(),
            "rng_tidy_cpu": self.rng_tidy_cpu.get_state(),
            "surprise_steps": self.surprise_steps,
            "surprise_openings": self.surprise_openings,
            "chapter_tags": self.chapter_tags,
            "steady_steps": self.steady_steps,
            "false_new_explore_steps": self.false_new_explore_steps,
            "last_telemetry": _clone_nested(self.last_telemetry),
        }

    @torch.no_grad()
    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.action_dim = int(sd["action_dim"])
        self._eval_mode = bool(sd.get("eval_mode", False))
        self.has_pending = bool(sd["has_pending"])
        self.pending = _clone_nested(sd["pending"])
        wr = _clone_nested(sd["warm_records"])
        self.warm_records = wr
        self.decision_count = int(sd["decision_count"])
        self.decision_step = int(sd.get("decision_step", self.decision_count))
        self.eval_decision_count = int(sd.get("eval_decision_count", 0))
        self.frozen_lens_hash = sd["frozen_lens_hash"]
        self.warmup_records_deleted = bool(sd.get("warmup_records_deleted", False))
        self.prev_f_tilde = None if sd["prev_f_tilde"] is None else sd["prev_f_tilde"].detach().clone().to(self.device)
        self.h_fast.copy_(sd["h_fast"].to(self.device))
        self.h_slow.copy_(sd["h_slow"].to(self.device))
        self.lens.load_state_dict(sd["lens"])
        self.memory.load_state_dict(sd["memory"])
        self.model.load_state_dict(sd["model"])
        self.referee.load_state_dict(sd["referee"])
        self.rng_warmup.set_state(sd["rng_warmup"])
        self.rng_eps.set_state(sd["rng_eps"])
        self.rng_cem.set_state(sd["rng_cem"])
        self.rng_tidy_cpu.set_state(sd["rng_tidy_cpu"])
        self.surprise_steps = int(sd.get("surprise_steps", 0))
        self.surprise_openings = int(sd.get("surprise_openings", 0))
        self.chapter_tags = int(sd.get("chapter_tags", 0))
        self.steady_steps = int(sd.get("steady_steps", 0))
        self.false_new_explore_steps = int(sd.get("false_new_explore_steps", 0))
        self.last_telemetry = _clone_nested(sd.get("last_telemetry", {}))
        self.telemetry = deque(maxlen=512)
