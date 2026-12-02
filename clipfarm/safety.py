"""Why a clip is held for a human look before it can be approved or posted.

Two checks hold a clip (status "held"):
  - the nudity check is unsure (nudity.py, decision "review")
  - the game profile marks the moment `safety: review` (e.g. gore in gta6.yaml)
"""
from __future__ import annotations


def hold_reasons(receipt: dict, nudity: dict | None = None) -> list[str]:
    """Plain-language reasons to hold this clip; empty when it can go to normal review."""
    out = []
    nd = nudity if nudity is not None else (receipt.get("nudity") or {})
    if nd.get("decision") == "review":
        out.append(f"nudity check: {nd.get('why') or 'unsure'}")
    if receipt.get("safety_review"):
        label = (receipt.get("moment") or {}).get("label") or "this moment"
        out.append(f"game profile marks {label} for safety review")
    return out


def held_why(receipt: dict) -> str:
    """One line for the pages: the stored reasons, or the nudity check's note for clips
    crafted before reasons were stored."""
    reasons = receipt.get("hold_reasons") or hold_reasons(receipt)
    return "; ".join(reasons) or "held for review"
