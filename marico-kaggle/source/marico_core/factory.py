"""Factories that wire data, working inventory, store and tools for a run (tests, sessions)."""
from __future__ import annotations

import functools
import pathlib
import shutil
from typing import Optional

from .catalog_search import CatalogSearch
from .config import cfg_path
from .db import Data
from .inventory import WorkingInventory
from .store import Store
from .tools import ToolAPI


@functools.lru_cache(maxsize=2)
def shared_data(processed_dir: Optional[str] = None) -> Data:
    return Data(processed_dir)


def make_tools(out_dir, clock=None, data: Optional[Data] = None, db_src=None, model_versions=None,
               inventory: Optional[WorkingInventory] = None) -> ToolAPI:
    """Fresh run: copy-on-write DB + inventory under `out_dir` (snapshot files are never touched)."""
    data = data or shared_data()
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    db = out / "working.db"
    if not db.exists():
        shutil.copy(db_src or cfg_path("data", "processed", "marico.db"), db)
    inv = inventory or WorkingInventory(data)
    return ToolAPI(data, inv, Store(db, out), catalog=CatalogSearch(data), clock=clock, model_versions=model_versions)
