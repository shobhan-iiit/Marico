"""Call state containers."""
from __future__ import annotations

import dataclasses as dc
from typing import Any, Dict, List, Optional

PHASES = ["OPENING", "IDENTIFY", "VERIFY", "CONSENT_TO_TALK", "NEEDS_DISCOVERY", "ORDER_COLLECTION", "CROSS_SELL",
          "READBACK", "CONFIRM", "CLOSE", "CALLBACK", "COMPLAINT", "ESCALATE", "ENDED"]

# acts that ask the retailer something (used by simulators to know what is being asked)
QUESTION_ACTS = {"open_verify", "open_identify", "identify_ask_city", "identify_ask_contact", "identify_not_found",
                 "verify_repeat", "ask_consent", "needs_prompt", "needs_prompt_generic", "ask_more", "ask_quantity",
                 "ask_quantity_vague", "ask_which_product", "clarify_sku", "clarify_unit_box", "unit_box_unknown",
                 "clarify_litre_pack", "oos_with_alternative", "stock_shortfall", "anomaly_confirm", "cross_sell_offer",
                 "readback", "readback_updated", "readback_change_ask", "confirm_retry", "callback_ask_time",
                 "callback_ask_day", "not_interested_offer_callback", "complaint_ask_product", "complaint_ask_quantity",
                 "complaint_ask_quantity_norecord", "complaint_recorded", "human_handoff_ask_time",
                 "human_callback_confirmed", "commercial_refusal", "repeat_request", "low_conf_handoff", "order_empty",
                 "robot_disclosure"}


@dc.dataclass
class Pending:
    kind: str
    data: Dict[str, Any] = dc.field(default_factory=dict)
    asked: int = 1


@dc.dataclass
class AgentTurn:
    acts: List[dict]
    text: str = ""
    lang: str = "hi"
    phase: str = "OPENING"
    ended: bool = False
    pending: Optional[str] = None
    nlu: Optional[dict] = None
    order: Optional[dict] = None
    events: List[dict] = dc.field(default_factory=list)
    nlg: Optional[dict] = None

    @property
    def act_names(self) -> List[str]:
        return [a["act"] for a in self.acts]

    @property
    def last_question(self) -> Optional[str]:
        for a in reversed(self.acts):
            if a["act"] in QUESTION_ACTS:
                return a["act"]
        return self.acts[-1]["act"] if self.acts else None


@dc.dataclass
class CallState:
    call_id: str
    retailer_id: Optional[str]
    mode: str = "outbound"                 # outbound | identify
    phase: str = "OPENING"
    verified: bool = False
    preferred_lang: str = "hi"
    reply_lang: str = "hi"
    languages_used: List[str] = dc.field(default_factory=list)
    pending: Optional[Pending] = None
    item_queue: List[dict] = dc.field(default_factory=list)
    focus_skus: List[str] = dc.field(default_factory=list)
    last_line_sku: Optional[str] = None
    readback_version: Optional[int] = None
    cross_sell: Optional[dict] = None       # candidate offered
    cross_sell_offered: bool = False
    cross_sell_accepted: Optional[bool] = None
    open_complaint: bool = False
    complaint: Dict[str, Any] = dc.field(default_factory=dict)
    refusal: bool = False
    rushing: bool = False
    sentiment: str = "neutral"
    low_conf_total: int = 0
    low_conf_consecutive: int = 0
    abuse_strikes: int = 0
    security_strikes: int = 0
    commercial_escalated: bool = False
    ni_callback_offered: bool = False
    lang_fallback_noticed: bool = False
    identify_attempts: int = 0
    verify_attempts: int = 0
    turn_no: int = 0
    outcome: Optional[str] = None
    order_id: Optional[str] = None
    order: Optional[dict] = None
    follow_ups: Dict[str, List[str]] = dc.field(default_factory=lambda: {
        "callback_ids": [], "complaint_ids": [], "escalation_ids": [], "security_event_ids": [],
        "dnc_event_ids": [], "insight_ids": []})
    transcript: List[dict] = dc.field(default_factory=list)
    ended: bool = False
    started_at: Optional[str] = None
    ended_at: Optional[str] = None
    flags: List[str] = dc.field(default_factory=list)
