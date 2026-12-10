"""Architecture / call-flow / scale diagrams rendered with matplotlib (no external tools needed on Kaggle)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

INK, ACC, MUTE = "#1f2937", "#2563eb", "#6b7280"


def _box(ax, x, y, w, h, text, fc="#eef2ff", ec=ACC, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.02", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, wrap=True)


def _arrow(ax, x1, y1, x2, y2, text=""):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color=MUTE, lw=1.2))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.015, text, fontsize=7, color=MUTE, ha="center")


def architecture(path):
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    _box(ax, 0.02, 0.80, 0.16, 0.12, "Retailer\n(simulated phone:\nmic / file)", fc="#fff7ed", ec="#ea580c")
    _box(ax, 0.24, 0.80, 0.14, 0.12, "VAD\n(Silero)")
    _box(ax, 0.43, 0.80, 0.18, 0.12, "ASR router\nIndicConformer +\nfaster-whisper (LID)")
    _box(ax, 0.66, 0.80, 0.16, 0.12, "NLU\nLLM JSON + rule\nparser (arbitration)")
    _box(ax, 0.25, 0.42, 0.50, 0.26, "DIALOGUE MANAGER (deterministic)\nphases · versioned order draft · guards S1-S6\n"
         "verification gate · policy firewall · simulated clock", fc="#ecfdf5", ec="#059669", fs=10)
    _box(ax, 0.02, 0.10, 0.20, 0.16, "Data layer\nSQLite / parquet\nstock · price · history")
    _box(ax, 0.27, 0.10, 0.22, 0.16, "Business logic\ncall planner · recommender\nquantity · cross-sell · escalation")
    _box(ax, 0.54, 0.10, 0.20, 0.16, "Order writer\n+ follow-ups (callbacks,\ncomplaints, DNC, insights)")
    _box(ax, 0.82, 0.42, 0.16, 0.14, "NLG\ntemplates + LLM\nparaphrase (fact-checked)")
    _box(ax, 0.82, 0.10, 0.16, 0.16, "TTS\nIndic Parler-TTS\n+ phrase cache\n(MMS fallback)")
    _arrow(ax, 0.18, 0.86, 0.24, 0.86); _arrow(ax, 0.38, 0.86, 0.43, 0.86); _arrow(ax, 0.61, 0.86, 0.66, 0.86)
    _arrow(ax, 0.74, 0.80, 0.62, 0.68, "validated JSON")
    _arrow(ax, 0.40, 0.42, 0.12, 0.26, "typed tools"); _arrow(ax, 0.45, 0.42, 0.38, 0.26); _arrow(ax, 0.60, 0.42, 0.64, 0.26)
    _arrow(ax, 0.75, 0.55, 0.82, 0.50, "dialogue acts + facts"); _arrow(ax, 0.90, 0.42, 0.90, 0.26)
    ax.plot([0.98, 0.995, 0.995, 0.10], [0.18, 0.18, 0.955, 0.955], color=MUTE, lw=1.2)
    _arrow(ax, 0.10, 0.955, 0.10, 0.92)
    ax.text(0.55, 0.965, "agent audio back to the retailer", fontsize=7, color=MUTE, ha="center")
    ax.text(0.5, 1.03, "Prototype architecture - the LLM has no write access to any tool", ha="center", fontsize=12, color=INK)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def call_flow(path):
    steps = ["OPENING\n(AI disclosed)", "VERIFY\nshop + city", "CONSENT\n2 minutes?", "NEEDS\nhistory-based", "ORDER\nlines + checks",
             "CROSS-SELL\n(<=1)", "READ-BACK\n+ total", "CONFIRM\nversion-bound", "CLOSE\norder id"]
    fig, ax = plt.subplots(figsize=(13, 4.2)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    w = 0.1
    for i, s in enumerate(steps):
        x = 0.01 + i * 0.11
        _box(ax, x, 0.55, w, 0.25, s, fs=8)
        if i:
            _arrow(ax, x - 0.01, 0.675, x, 0.675)
    sides = ["CALLBACK (clock)", "COMPLAINT (record-grounded)", "ESCALATE / HUMAN", "DNC", "WRONG PERSON",
             "POLICY REFUSAL", "PRODUCT Q&A", "OOS / STOCK SHORTFALL"]
    for i, s in enumerate(sides):
        _box(ax, 0.01 + i * 0.124, 0.12, 0.115, 0.16, s, fc="#fef2f2", ec="#dc2626", fs=7)
    ax.text(0.5, 0.42, "side flows reachable from any phase after verification", ha="center", fontsize=9, color=MUTE)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def scale(path, table_a, table_b):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = range(len(table_a))
    ax.bar([i - 0.2 for i in x], table_a.peak_concurrent, width=0.4, label="Reading A: 5 lakh attempts", color=ACC)
    ax.bar([i + 0.2 for i in x], table_b.peak_concurrent, width=0.4, label="Reading B: 5 lakh connected", color="#93c5fd")
    ax.set_xticks(list(x)); ax.set_xticklabels(table_a.window)
    ax.set_ylabel("peak concurrent call streams"); ax.set_title("Concurrency by calling window (burst 1.3)")
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
