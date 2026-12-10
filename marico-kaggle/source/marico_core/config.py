"""Configuration, paths, time helpers and Kaggle input discovery."""
from __future__ import annotations

import datetime as dt
import functools
import os
import pathlib
from typing import Any, Optional

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent  # release root (contains config/, data/, ...)
IST = dt.timezone(dt.timedelta(hours=5, minutes=30), name="IST")


def cfg_path(*parts: str) -> pathlib.Path:
    return ROOT.joinpath(*parts)


@functools.lru_cache(maxsize=None)
def load_yaml(rel: str) -> Any:
    p = cfg_path(rel)
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


@functools.lru_cache(maxsize=1)
def load_config() -> dict:
    return load_yaml("config/config.yaml")


def load_policy() -> dict:
    p = cfg_path("config", "policy_thresholds.yaml")
    return load_yaml("config/policy_thresholds.yaml") if p.exists() else {}


def release_version() -> str:
    p = cfg_path("VERSION.txt")
    return p.read_text().strip() if p.exists() else "dev"


def as_of_date() -> dt.date:
    return dt.date.fromisoformat(str(load_config()["as_of_date"]))


def lang_iso(name_or_code: str) -> str:
    """'Hindi' -> 'hi'; 'hi' -> 'hi'."""
    names = load_config()["language_names"]
    if name_or_code in names:
        return names[name_or_code]
    if name_or_code in names.values():
        return name_or_code
    low = str(name_or_code).strip().lower()
    for k, v in names.items():
        if k.lower() == low:
            return v
    raise KeyError(f"unknown language {name_or_code!r}")


def lang_name(code: str) -> str:
    for k, v in load_config()["language_names"].items():
        if v == code:
            return k
    return code


def now_ist() -> dt.datetime:
    return dt.datetime.now(tz=IST)


def parse_ist(s: str) -> dt.datetime:
    t = dt.datetime.fromisoformat(s)
    if t.tzinfo is None:
        t = t.replace(tzinfo=IST)
    return t.astimezone(IST)


def find_input(marker: str, base: str = "/kaggle/input", max_depth: int = 6) -> Optional[pathlib.Path]:
    """Return the directory under `base` that directly contains `marker` (file or dir).

    Kaggle mounts datasets at /kaggle/input/<slug>/ and notebook outputs at
    /kaggle/input/<notebook-slug>/ (layouts have changed over time), so we search.
    """
    basep = pathlib.Path(base)
    if not basep.exists():
        return None
    base_depth = len(basep.parts)
    for dirpath, dirnames, filenames in os.walk(basep):
        depth = len(pathlib.Path(dirpath).parts) - base_depth
        if marker in filenames or marker in dirnames:
            return pathlib.Path(dirpath)
        if depth >= max_depth:
            dirnames[:] = []
    return None


def find_all_inputs(marker: str, base: str = "/kaggle/input", max_depth: int = 6) -> list:
    out = []
    basep = pathlib.Path(base)
    if not basep.exists():
        return out
    base_depth = len(basep.parts)
    for dirpath, dirnames, filenames in os.walk(basep):
        depth = len(pathlib.Path(dirpath).parts) - base_depth
        if marker in filenames or marker in dirnames:
            out.append(pathlib.Path(dirpath))
        if depth >= max_depth:
            dirnames[:] = []
    return out
