"""Structured import: curriculum CSVs -> construction plan (the domain graph).

The file roles and column mappings below are what the schema-proposal agent
produced and the critic approved (see construct/agents.py); they are frozen
here as code so production builds are deterministic.
"""
from __future__ import annotations

import csv
from pathlib import Path

from .plan import Plan

FILE_ROLES = {
    "exams.csv": "Exam nodes",
    "chapters.csv": "Chapter nodes",
    "concepts.csv": "Concept nodes + PART_OF + ASSESSED_IN",
    "prerequisites.csv": "REQUIRES relationships between concepts",
    "misconceptions.csv": "Misconception nodes + ABOUT",
    "formulas.csv": "Formula nodes + USED_IN",
    "questions.csv": "Question nodes + TESTS + TRAPS",
}


def _rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return [{k.strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]


def _f(x, default=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def build_structured_plan(data_dir: str | Path) -> Plan:
    d = Path(data_dir)
    plan = Plan(source="structured")

    for r in _rows(d / "exams.csv"):
        plan.add_node("Exam", r["exam_id"], name=r["name"], board=r["board"])

    chapters = {}
    for r in _rows(d / "chapters.csv"):
        chapters[r["chapter_id"]] = r
        plan.add_node("Chapter", r["chapter_id"], name=r["name"], subject=r["subject"],
                      grade=int(r["grade"]), order=int(r["order"]))

    for r in _rows(d / "concepts.csv"):
        ch = chapters.get(r["chapter_id"], {})
        plan.add_node("Concept", r["concept_id"], name=r["name"], description=r["description"],
                      difficulty=int(r["difficulty"]), jee_weight=_f(r["jee_weight"], 0.0),
                      cbse_weight=_f(r["cbse_weight"], 0.0),
                      grade=int(ch["grade"]) if ch else None, subject=ch.get("subject"))
        plan.add_rel("PART_OF", ("Concept", r["concept_id"]), ("Chapter", r["chapter_id"]))
        for exam, w in (("jee_main", r["jee_weight"]), ("cbse", r["cbse_weight"])):
            if _f(w, 0) > 0:
                plan.add_rel("ASSESSED_IN", ("Concept", r["concept_id"]), ("Exam", exam), weight=_f(w))

    for r in _rows(d / "prerequisites.csv"):
        plan.add_rel("REQUIRES", ("Concept", r["concept_id"]), ("Concept", r["requires_id"]),
                     strength=_f(r["strength"], 0.5))

    for r in _rows(d / "misconceptions.csv"):
        plan.add_node("Misconception", r["misconception_id"], description=r["description"],
                      correction=r["correction"], spoken_hint=r["spoken_hint"],
                      severity=int(r["severity"] or 1), source="curriculum")
        plan.add_rel("ABOUT", ("Misconception", r["misconception_id"]), ("Concept", r["concept_id"]))

    for r in _rows(d / "formulas.csv"):
        plan.add_node("Formula", r["formula_id"], name=r["name"], expression=r["expression"],
                      spoken=r["spoken"])
        plan.add_rel("USED_IN", ("Formula", r["formula_id"]), ("Concept", r["concept_id"]))

    for r in _rows(d / "questions.csv"):
        plan.add_node("Question", r["question_id"], text=r["text"], answer=r["answer"],
                      difficulty=int(r["difficulty"]), exam=r["exam"])
        for cid in filter(None, r["concept_ids"].split(";")):
            plan.add_rel("TESTS", ("Question", r["question_id"]), ("Concept", cid.strip()))
        for mid in filter(None, r["trap_misconception_ids"].split(";")):
            plan.add_rel("TRAPS", ("Question", r["question_id"]), ("Misconception", mid.strip()))
    return plan
