"""Catalogue search. Returns ALL matching SKUs with confidence; never silently picks one of a tie.

Resolution order: brand -> product concepts -> explicit pack size -> size word (small/big) ->
dialogue focus (SKUs the agent just mentioned). Anything still tied is returned as
`ambiguous` and the dialogue manager asks (CS12).
"""
from __future__ import annotations

import functools
import re
from typing import Dict, Iterable, List, Optional, Set

from .config import load_yaml
from .textutil import find_numbers, fuzzy_ratio, normalize, tokens

GENERIC_CONCEPTS = {"oil"}
VARIANT_CONCEPTS = {"jasmine", "aloe vera", "advansed", "masala", "gold", "active", "naturals"}
LIQUID_HINTS = {"bottle", "bottles", "botal", "बोतल", "tel", "oil", "तेल", "பாட்டில்"}


@functools.lru_cache(maxsize=1)
def _aliases():
    return load_yaml("data/lexicons/sku_aliases.yaml")


@functools.lru_cache(maxsize=1)
def _units():
    return load_yaml("data/lexicons/units_and_pack_terms.yaml")


def _surface_map(d: Dict[str, List[str]]) -> Dict[str, str]:
    out = {}
    for canon, surfaces in d.items():
        for s in surfaces + [canon]:
            out[normalize(str(s))] = canon
    return out


def _contains(text_n: str, surface_n: str) -> bool:
    return f" {surface_n} " in f" {text_n} "


SKU_CONCEPTS = {  # concepts each SKU satisfies (derived from product names; reviewed by hand)
    "P001": {"coconut oil", "oil"}, "P002": {"coconut oil", "oil"}, "P003": {"coconut oil", "oil"},
    "P004": {"coconut oil", "oil", "jasmine", "advansed"}, "P005": {"coconut oil", "oil", "aloe vera", "advansed"},
    "P006": {"gold", "oil"}, "P007": {"gold", "oil"}, "P008": {"active", "oil"},
    "P009": {"oats"}, "P010": {"oats"}, "P011": {"oats", "masala"},
    "P012": {"serum"}, "P013": {"serum"}, "P014": {"hair gel"}, "P015": {"deodorant"}, "P016": {"hair cream"},
    "P017": {"coconut oil", "oil", "naturals"}, "P018": {"coconut oil", "oil", "naturals"},
    "P019": {"honey"}, "P020": {"peanut butter"},
}


class CatalogSearch:
    def __init__(self, data):
        self.data = data
        a = _aliases()
        u = _units()
        self.brand_map = _surface_map(a["brands"])
        self.concept_map = _surface_map(a["product_words"])
        self.size_map = _surface_map(a["size_words"])
        self.pack_unit_map: Dict[str, str] = {}
        for canon, surfaces in u["pack_size_units"].items():
            for s in surfaces:
                self.pack_unit_map[normalize(str(s))] = canon
        self.pack_phrases = {normalize(k): v for k, v in (u.get("pack_phrases") or {}).items()}
        self.unlisted = [[normalize(str(x)) for x in grp] for grp in a.get("known_unlisted", [])]
        self.competitors = [normalize(str(x)) for x in a.get("competitor_brands", [])]
        self.skus = {sid: data.sku(sid) for sid in data.sku_ids()}
        self.brand_of = {sid: s["brand"].lower() for sid, s in self.skus.items()}
        self.concepts = {sid: set(SKU_CONCEPTS.get(sid, set())) for sid in self.skus}

    # ------------------------------------------------------------------------------------------
    def mentions(self, text: str, lang: str = "hi") -> dict:
        tn = normalize(text)
        toks = tokens(text)
        brands: Set[str] = {c for s, c in self.brand_map.items() if _contains(tn, s)}
        if not brands:  # fuzzy brand match for typos ("parashut", "saffolla")
            for t in toks:
                if len(t) >= 5 and t.isascii():
                    for s, c in self.brand_map.items():
                        if s.isascii() and " " not in s and fuzzy_ratio(t, s) >= 0.84:
                            brands.add(c)
        concepts: Set[str] = {c for s, c in self.concept_map.items() if _contains(tn, s)}
        size = None
        for s, c in self.size_map.items():
            if _contains(tn, s):
                size = c
        packs = []           # (base, base_unit, value, unit, token_indices)
        pack_token_idx: Set[int] = set()
        for ph, val in self.pack_phrases.items():
            if _contains(tn, ph):
                v, unit = val.split()
                packs.append(self._pack(float(v), unit, None))
        for idx, value, surface in find_numbers(text, lang):
            n = len(surface.split())
            j = idx + n
            if j < len(toks) and toks[j] in self.pack_unit_map:
                unit = self.pack_unit_map[toks[j]]
                packs.append(self._pack(value, unit, list(range(idx, j + 1))))
                pack_token_idx.update(range(idx, j + 1))
        unlisted = [grp[0] for grp in self.unlisted if any(_contains(tn, s) for s in grp)]
        competitors = [c for c in self.competitors if _contains(tn, c)]
        liquid = any(_contains(tn, normalize(h)) for h in LIQUID_HINTS)
        return {"brands": brands, "concepts": concepts, "size": size, "packs": packs,
                "pack_token_idx": pack_token_idx, "unlisted": unlisted, "competitors": competitors,
                "liquid": liquid, "any": bool(brands or (concepts - GENERIC_CONCEPTS) or packs or size)}

    @staticmethod
    def _pack(value: float, unit: str, idx):
        base = value * 1000 if unit in ("litre", "kg") else value
        base_unit = "ml" if unit in ("ml", "litre") else "g"
        return {"base": base, "base_unit": base_unit, "value": value, "unit": unit, "tok": idx}

    # ------------------------------------------------------------------------------------------
    def search(self, text: str, lang: str = "hi", focus: Optional[Iterable[str]] = None,
               mention: Optional[dict] = None) -> dict:
        m = mention or self.mentions(text, lang)
        focus = [f for f in (focus or []) if f in self.skus]
        if m["unlisted"] and not m["brands"]:
            return {"status": "unlisted", "candidates": [], "query": m["unlisted"][0], "mention": m}
        if not m["any"]:
            return {"status": "no_mention", "candidates": [], "mention": m}
        cands = list(self.skus)
        if m["brands"]:
            cands = [s for s in cands if self.brand_of[s] in m["brands"]]
        specific = m["concepts"] - GENERIC_CONCEPTS
        if specific:
            strict = [s for s in cands if specific <= self.concepts[s]]
            loose = [s for s in cands if specific & self.concepts[s]]
            cands = strict or loose
        elif "oil" in m["concepts"]:
            cands = [s for s in cands if "oil" in self.concepts[s]] or cands
        pack_unmatched = []
        if m["packs"]:
            matched = [s for s in cands if any(abs(self.skus[s]["pack_base"] - p["base"]) < 1e-6
                                                and self.skus[s]["pack_base_unit"] == p["base_unit"] for p in m["packs"])]
            if matched:
                cands = matched
            else:
                pack_unmatched = m["packs"]
        if m["size"] and len(cands) > 1:
            pool = cands
            if m["liquid"]:
                pool = [s for s in cands if self.skus[s]["pack_base_unit"] == "ml"] or cands
            bases = [self.skus[s]["pack_base"] for s in pool]
            target = min(bases) if m["size"] == "small" else max(bases)
            cands = [s for s in pool if self.skus[s]["pack_base"] == target]
        resolved_by = "words"
        if len(cands) > 1 and focus:
            inter = [s for s in cands if s in focus]
            if len(inter) == 1:
                cands, resolved_by = inter, "context"
        cands = sorted(cands)
        status = "unique" if len(cands) == 1 else ("ambiguous" if cands else "none")
        conf = 0.95 if (status == "unique" and resolved_by == "words") else (0.85 if status == "unique" else
                                                                             (round(1 / max(1, len(cands)), 2)))
        return {"status": status, "resolved_by": resolved_by if status == "unique" else None,
                "candidates": [{"sku_id": s, "name": self.skus[s]["short_name"], "confidence": conf} for s in cands],
                "pack_unmatched": pack_unmatched, "mention": m}

    def order_options(self, sku_ids: List[str], retailer_history: Iterable[str] = ()) -> List[str]:
        """Order tied candidates for a clarification question: retailer's own history first."""
        hist = set(retailer_history)
        return sorted(sku_ids, key=lambda s: (s not in hist, s))
