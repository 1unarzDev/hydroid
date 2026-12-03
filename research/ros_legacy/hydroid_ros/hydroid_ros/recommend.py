"""Next-recommended-manoeuvre text for a human driver (pure Python; STUB).

Calls hydroid_research.design.c2.C2Planner.recommend(ctx, remaining) when hydroid_research.design is importable and a planner context
is supplied. Building that context (vehicle card, primitive library, posterior, latency) from a live log is NOT
implemented yet: it needs the design-c2 worker's live-session API. Without it the text says so instead of guessing.
"""
from __future__ import annotations


def design_available():
    try:
        from hydroid_research.design.c2 import C2Planner  # noqa: F401
        return True
    except Exception:                                        # noqa: BLE001
        return False


def format_recommendation(rec):
    if rec is None:
        return "STOP: no admissible manoeuvre left in the budget (or the model is ready)."
    box = rec.get("footprint")
    fp = f"; footprint {box}" if box is not None else ""
    return (f"NEXT: {rec.get('label', '?')} - {rec.get('instruction', '')} "
            f"(~{rec.get('cost_s', float('nan')):.0f} s, expected gain {rec.get('expected_gain', float('nan')):.3g} "
            f"[{rec.get('criterion', '')}]{fp})")


def next_recommendation_text(planner=None, ctx=None, remaining_s=None):
    """One line of text. planner: object with .recommend(ctx, remaining) (e.g. C2Planner)."""
    if not design_available():
        return "hydroid_research.design not importable: no recommendation available."
    if planner is None or ctx is None:
        return "No live planner context yet (design-c2 live-session API pending): no recommendation."
    try:
        return format_recommendation(planner.recommend(ctx, float(remaining_s if remaining_s is not None else 1e9)))
    except Exception as e:                                   # noqa: BLE001
        return f"recommendation failed: {type(e).__name__}: {e}"
