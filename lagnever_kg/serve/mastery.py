"""Student model: Bayesian Knowledge Tracing per concept + forgetting + tricky spots.

BKT is small, explainable and cheap (a few float operations per update), which
matters when it runs inside a live voice turn.
"""
from __future__ import annotations

import math
import time

P_TRANSIT = 0.15     # chance of learning the concept on each practice opportunity
P_SLIP = 0.10        # knows it but gets it wrong
P_GUESS = 0.15       # doesn't know it but gets it right (open-ended maths: low)
MASTERED = 0.85
READY = 0.70         # prerequisite threshold for moving on
GAP = 0.60           # below this, a prerequisite counts as a gap
CLEAR_AFTER = 3      # tricky spot clears after 3 right in a row (same rule as the voice tutor)
DAY = 86400.0


def grade_gap(student_grade, concept_grade) -> int:
    try:
        return int(student_grade) - int(concept_grade)
    except (TypeError, ValueError):
        return 0


def prior(difficulty: int | float | None, grade_gap: int = 0) -> float:
    """Initial mastery estimate before any evidence.

    Harder concepts start lower; concepts from an earlier grade start higher
    (they were taught already), so a class 12 student isn't sent back to class 11
    basics until evidence says so.
    """
    d = float(difficulty or 3)
    base = max(0.05, 0.40 - 0.07 * d)
    if grade_gap >= 1:
        base = max(base, 0.72 - 0.03 * d)
    return base


def bkt_update(p: float, correct: bool) -> float:
    if correct:
        post = p * (1 - P_SLIP) / (p * (1 - P_SLIP) + (1 - p) * P_GUESS)
    else:
        post = p * P_SLIP / (p * P_SLIP + (1 - p) * (1 - P_GUESS))
    return post + (1 - post) * P_TRANSIT


def effective(m: dict | None, difficulty, now: float | None = None, grade_gap: int = 0) -> float:
    """Mastery adjusted for forgetting since the concept was last practised.

    Memory half-life grows with the current streak (spaced repetition):
    7 days, 14 days, 21 days ... capped at 90 days.
    """
    p0 = prior(difficulty, grade_gap)
    if not m:
        return p0
    p = float(m.get("p", p0))
    last = m.get("last_seen")
    if not last:
        return p
    days = max(0.0, ((now or time.time()) - float(last)) / DAY)
    half_life = min(90.0, 7.0 * (1 + int(m.get("streak", 0))))
    retention = 0.5 ** (days / half_life)
    return p0 + (p - p0) * retention


def update_concept(m: dict | None, difficulty, correct: bool, now: float, grade_gap: int = 0) -> dict:
    p = effective(m, difficulty, now, grade_gap)
    m = dict(m or {})
    m["p"] = round(bkt_update(p, correct), 4)
    m["attempts"] = int(m.get("attempts", 0)) + 1
    m["correct"] = int(m.get("correct", 0)) + int(correct)
    m["streak"] = int(m.get("streak", 0)) + 1 if correct else 0
    m["last_seen"] = now
    return m


def slip(t: dict | None, now: float) -> dict:
    t = dict(t or {})
    t.update(status="active", right_in_a_row=0, count=int(t.get("count", 0)) + 1, last_seen=now)
    t.setdefault("first_seen", now)
    return t


def right_on(t: dict, now: float) -> dict:
    t = dict(t)
    t["right_in_a_row"] = int(t.get("right_in_a_row", 0)) + 1
    t["last_seen"] = now
    if t["right_in_a_row"] >= CLEAR_AFTER:
        t["status"] = "cleared"
    return t
