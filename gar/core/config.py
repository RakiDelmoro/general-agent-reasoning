"""Strict configuration schema loader for GAR-1 and its baselines."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "gar1_default.yaml"


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    for key, value in override.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if key not in base:
            raise ValueError(f"Unknown configuration key: {full_key}")
        if isinstance(base[key], dict):
            if not isinstance(value, Mapping):
                raise ValueError(f"Configuration key {full_key} expects a mapping")
            _deep_merge(base[key], value, full_key)
        else:
            base[key] = copy.deepcopy(value)
    return base


def default_config() -> dict[str, Any]:
    with DEFAULT_CONFIG_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    validate_config(cfg)
    return cfg


def load_config(
    overrides: str | Path | Mapping[str, Any] | list[str | Path | Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Load default config and apply strict partial override file(s) or mapping(s)."""
    cfg = default_config()
    if overrides is None:
        return cfg
    items = overrides if isinstance(overrides, list) else [overrides]
    for item in items:
        if isinstance(item, (str, Path)):
            with Path(item).open("r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
        elif isinstance(item, Mapping):
            data = dict(item)
        else:
            raise TypeError(f"Unsupported override type: {type(item)!r}")
        if not isinstance(data, Mapping):
            raise ValueError("YAML config root must be a mapping")
        _deep_merge(cfg, data)
    validate_config(cfg)
    return cfg


def validate_config(cfg: Mapping[str, Any]) -> None:
    sections = ("experiment", "lens", "memory", "model", "referee", "policy", "env", "eval")
    for key in sections:
        if key not in cfg or not isinstance(cfg[key], Mapping):
            raise ValueError(f"Missing config section: {key}")
    defaults = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    for sec, default_values in defaults.items():
        for key in cfg[sec]:
            if key not in default_values:
                raise ValueError(f"Unknown configuration key: {sec}.{key}")
        for key in default_values:
            if key not in cfg[sec]:
                raise ValueError(f"Missing configuration key: {sec}.{key}")

    if not cfg["model"]["use_rulebook"]:
        if cfg["policy"]["force_beta"] != 1.0:
            raise ValueError("model.use_rulebook=False requires policy.force_beta == 1.0")
        if cfg["referee"]["use_surprise_plasticity"]:
            raise ValueError("model.use_rulebook=False requires referee.use_surprise_plasticity=False")
    force_beta = cfg["policy"]["force_beta"]
    if force_beta is not None and not (0.0 <= float(force_beta) <= 1.0):
        raise ValueError("policy.force_beta must be null or in [0, 1]")
    if int(cfg["lens"]["image_size"]) != 64 or int(cfg["lens"]["patch_size"]) != 8 or int(cfg["lens"]["stride"]) != 4:
        raise ValueError("GAR-1 fixed lens geometry requires image_size=64, patch_size=8, stride=4")
    if int(cfg["lens"]["warmup_steps"]) < 2:
        raise ValueError("lens.warmup_steps must be >= 2 for second-half noise calibration")
    if float(cfg["memory"]["max_notes"]) > 20000 or int(cfg["memory"]["max_notes"]) <= 0:
        raise ValueError("memory.max_notes must be in [1, 20000]")


def resolve_env_defaults(cfg: dict[str, Any], env_name: str | None = None, schedule: str | None = None,
                         frame_skip: int | None = None) -> dict[str, Any]:
    out = copy.deepcopy(cfg)
    if env_name is not None:
        out["env"]["name"] = env_name
    name = out["env"]["name"].lower()
    if frame_skip is not None:
        out["env"]["frame_skip"] = int(frame_skip)
    elif name in ("pong", "mario"):
        out["env"]["frame_skip"] = 4
    elif name == "maze":
        out["env"]["frame_skip"] = 1
    else:
        raise ValueError(f"Unknown env.name: {out['env']['name']!r}")
    if schedule is not None:
        out["env"]["schedule"] = schedule
    if out["env"]["schedule"] not in ("stationary", "aba_switch"):
        raise ValueError(f"Unknown schedule: {out['env']['schedule']}")
    return out
