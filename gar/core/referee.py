"""Surprise and event controller FSM (pure closed-form state, unit-testable)."""
from __future__ import annotations

import math
from typing import Any

import torch

STEADY = 0
SURPRISE = 1


def _as_float(v: Any) -> float:
    if isinstance(v, torch.Tensor):
        return float(v.item())
    return float(v)


class Referee:
    """Pre-update surprise/confidence FSM with hysteresis and quiet tidy triggers."""

    def __init__(self, cfg_referee: dict[str, Any], cfg_model: dict[str, Any] | None = None,
                 cfg_memory: dict[str, Any] | None = None):
        self.cfg = dict(cfg_referee)
        self.cfg_model = dict(cfg_model or {})
        cfg_memory = dict(cfg_memory or {})
        self.rls_lambda_steady = float(self.cfg_model.get("rls_lambda_steady", 0.999))
        self.rls_lambda_surprise = float(self.cfg_model.get("rls_lambda_surprise", 0.995))
        self.alpha_steady = float(cfg_memory.get("alpha_steady", 0.1))
        self.alpha_surprise = float(cfg_memory.get("alpha_surprise", 0.3))
        self.noise_ema = float(self.cfg["noise_ema"])
        self.s_fast_alpha = float(self.cfg["s_fast_alpha"])
        self.open_thresh = float(self.cfg["open_thresh"])
        self.close_thresh = float(self.cfg["close_thresh"])
        self.h_on = int(self.cfg["h_on"])
        self.h_off = int(self.cfg["h_off"])
        self.h_seg = int(self.cfg["h_seg"])
        self.chapter_cooldown = int(self.cfg["chapter_cooldown"])
        self.conf_thresh = float(self.cfg["conf_thresh"])
        self.tau_conf_d = float(self.cfg["tau_conf_d"])
        self.h_quiet = int(self.cfg["h_quiet"])
        self.tidy_min_interval = int(self.cfg["tidy_min_interval"])
        self.tidy_min_growth_to_merge = int(self.cfg["tidy_min_growth_to_merge"])
        self.grace_steps_init = int(self.cfg["grace_steps_after_warmup"])
        self.initialize(1.0, 1.0, decision_step=0, size_at_last_tidy=0)

    def initialize(self, noise2: float, ema_lev: float, decision_step: int = 0,
                   size_at_last_tidy: int = 0) -> None:
        self.mode = STEADY
        self.noise2 = max(float(noise2), 1e-6)
        self.ema_lev = max(float(ema_lev), 1e-6)
        self.s_fast = 1.0
        self.chapter = 0
        self.consec_high_conf = 0
        self.consec_low = 0
        self.surprise_run_len = 0
        self.chapter_tagged_this_episode = False
        self.calm_run_len = 0
        self.steps_since_last_chapter = self.chapter_cooldown
        self.last_tidy_step = int(decision_step)
        self.size_at_last_tidy = int(size_at_last_tidy)
        self.grace_counter = self.grace_steps_init
        self.tidy_count = 0
        self.cumulative_tidy_ms = 0.0

    def on_episode_end(self) -> None:
        # Per-episode chapter flag and quiet streak are episode-local; EMAs and mode persist.
        self.chapter_tagged_this_episode = False
        self.calm_run_len = 0

    def step(self, ref_input: dict[str, Any]) -> dict[str, Any]:
        if "e_sq" in ref_input and ref_input["e_sq"] is not None:
            e_sq = _as_float(ref_input["e_sq"])
        else:
            diff = ref_input["z_next"] - ref_input["z_pred_hat"]
            e_sq = float((diff * diff).mean().item())
        lev_t = _as_float(ref_input.get("lev_t", 1.0))
        d1_t = _as_float(ref_input.get("d1_t", 1e9))
        decision_step = int(ref_input.get("decision_step", self.last_tidy_step + 1))
        mem_size = int(ref_input.get("mem_size", 0))

        s_t = e_sq / (self.noise2 + 1e-8)
        self.s_fast = (1.0 - self.s_fast_alpha) * self.s_fast + self.s_fast_alpha * s_t
        conf_mem = math.exp(-d1_t / self.tau_conf_d) if d1_t < 1e6 else 0.0
        conf_rb = min(max(self.ema_lev / (lev_t + 1e-8), 0.0), 1.0)
        was_confident_raw = (max(conf_mem, conf_rb) > self.conf_thresh)
        use_gate = bool(self.cfg["confidence_gate_in_referee"])
        was_confident = was_confident_raw if use_gate else True

        self.noise2 = self.noise_ema * self.noise2 + (1.0 - self.noise_ema) * e_sq
        self.ema_lev = 0.999 * self.ema_lev + 0.001 * lev_t

        self.steps_since_last_chapter += 1
        self.grace_counter = max(0, self.grace_counter - 1)
        if self.s_fast < self.close_thresh:
            self.consec_low += 1
            self.calm_run_len += 1
        else:
            self.consec_low = 0
            self.calm_run_len = 0
        if self.s_fast > self.open_thresh and was_confident:
            self.consec_high_conf += 1
        else:
            self.consec_high_conf = 0

        exploring_new_flag = bool(self.s_fast > self.open_thresh and (not was_confident_raw) and use_gate)
        surprise_opened = False
        chapter_opened = False

        if (self.cfg["use_surprise_plasticity"] and self.mode == STEADY
                and self.grace_counter == 0 and self.consec_high_conf >= self.h_on):
            self.mode = SURPRISE
            self.surprise_run_len = 0
            self.chapter_tagged_this_episode = False
            surprise_opened = True

        if self.mode == SURPRISE:
            self.surprise_run_len += 1
            if (self.cfg["use_chapter_tags"] and not self.chapter_tagged_this_episode
                    and self.surprise_run_len >= self.h_seg
                    and self.steps_since_last_chapter >= self.chapter_cooldown):
                self.chapter += 1
                self.chapter_tagged_this_episode = True
                self.steps_since_last_chapter = 0
                chapter_opened = True
            if self.consec_low >= self.h_off:
                self.mode = STEADY

        if self.mode == SURPRISE and self.cfg["use_surprise_plasticity"]:
            lambda_rls_eff = self.rls_lambda_surprise
            alpha_mem_eff = self.alpha_surprise
        else:
            lambda_rls_eff = self.rls_lambda_steady
            alpha_mem_eff = self.alpha_steady

        trigger_tidy = bool(
            self.cfg["use_consolidation"]
            and self.mode == STEADY
            and self.calm_run_len >= self.h_quiet
            and (decision_step - self.last_tidy_step) >= self.tidy_min_interval
        )

        return {
            "mode": int(self.mode),
            "chapter": int(self.chapter),
            "s_t": float(s_t),
            "e_sq": float(e_sq),
            "s_fast": float(self.s_fast),
            "conf_mem": float(conf_mem),
            "conf_rb": float(conf_rb),
            "was_confident": bool(was_confident),
            "was_confident_raw": bool(was_confident_raw),
            "exploring_new_flag": bool(exploring_new_flag),
            "surprise_opened": bool(surprise_opened),
            "chapter_opened": bool(chapter_opened),
            "lambda_rls_eff": float(lambda_rls_eff),
            "alpha_mem_eff": float(alpha_mem_eff),
            "trigger_tidy": bool(trigger_tidy),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode, "noise2": self.noise2, "ema_lev": self.ema_lev, "s_fast": self.s_fast,
            "chapter": self.chapter, "consec_high_conf": self.consec_high_conf,
            "consec_low": self.consec_low, "surprise_run_len": self.surprise_run_len,
            "chapter_tagged_this_episode": self.chapter_tagged_this_episode,
            "calm_run_len": self.calm_run_len, "steps_since_last_chapter": self.steps_since_last_chapter,
            "last_tidy_step": self.last_tidy_step, "size_at_last_tidy": self.size_at_last_tidy,
            "grace_counter": self.grace_counter, "tidy_count": self.tidy_count,
            "cumulative_tidy_ms": self.cumulative_tidy_ms,
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        for k, v in sd.items():
            setattr(self, k, v)
