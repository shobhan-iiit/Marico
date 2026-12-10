"""Retailer simulators. ScriptedRetailer (deterministic) is the default; LLMRetailer is DEV-ONLY (same model family as
the agent, so its pass rates are never headline numbers)."""
from __future__ import annotations

from typing import Optional

from ..dialogue.testkit import ScriptedRetailer  # noqa: F401


class LLMRetailer:
    def __init__(self, client, persona: str, goal: str, lang: str = "hi", max_turns: int = 12):
        self.client, self.persona, self.goal, self.lang, self.max_turns = client, persona, goal, lang, max_turns
        self.history = []

    def reply(self, agent_turn) -> Optional[dict]:
        if len(self.history) >= self.max_turns * 2 or agent_turn.ended:
            return None
        self.history.append({"role": "user", "content": agent_turn.text})
        sys_p = (f"You are a small Indian shop owner on a phone call with a sales assistant. Persona: {self.persona}. "
                 f"Goal for this call: {self.goal}. Reply in {self.lang} (romanised Hinglish is fine), one short "
                 "sentence, like a real busy shopkeeper. Never write stage directions.")
        out = self.client.chat([{"role": "system", "content": sys_p}] + self.history, max_tokens=60, temperature=0.7)
        out = (out or "").strip().split("\n")[0]
        self.history.append({"role": "assistant", "content": out})
        return {"say": out}
