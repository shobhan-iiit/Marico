"""JSON-Schema contracts (defined in NB01 before any component is built)."""
from __future__ import annotations

import functools
import json
from typing import Any, List

import jsonschema

from .config import cfg_path

CONTRACTS = ["nlu_output", "dialogue_act", "tool_io", "order", "complaint", "escalation_callback"]


@functools.lru_cache(maxsize=None)
def schema(name: str) -> dict:
    with open(cfg_path("contracts", f"{name}.schema.json"), encoding="utf-8") as f:
        return json.load(f)


@functools.lru_cache(maxsize=None)
def _validator(name: str):
    s = schema(name)
    cls = jsonschema.validators.validator_for(s)
    cls.check_schema(s)
    return cls(s)


def errors(payload: Any, name: str) -> List[str]:
    """Return a list of human-readable validation errors (empty = valid)."""
    return [f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}"
            for e in _validator(name).iter_errors(payload)]


def validate(payload: Any, name: str) -> None:
    errs = errors(payload, name)
    if errs:
        raise ValueError(f"{name} contract violated: " + "; ".join(errs[:5]))


def is_valid(payload: Any, name: str) -> bool:
    return not errors(payload, name)
