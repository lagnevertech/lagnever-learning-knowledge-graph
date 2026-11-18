"""Construction rules: the agent-approved mapping from CSV files to graph elements.

The schema-proposal agent writes these rules (course lesson: "construction
plan"); a critic agent and a human approve them; this executor turns them into
a Plan deterministically. Production builds never call an LLM for structured data.

Rule shapes:
  {"kind": "node", "file": "concepts.csv", "label": "Concept", "key": "concept_id",
   "props": {"name": "name", "difficulty": {"column": "difficulty", "type": "int"},
             "grade": {"lookup": {"file": "chapters.csv", "match": "chapter_id",
                                   "on": "chapter_id", "column": "grade"}, "type": "int"}}}
  {"kind": "rel", "file": "prerequisites.csv", "type": "REQUIRES",
   "from": ["Concept", "concept_id"], "to": ["Concept", "requires_id"],
   "props": {"strength": {"column": "strength", "type": "float"}},
   "split": ";"  (optional: column holds several ids)
   "to_constant": "jee_main"  (optional: fixed target key)
   "when": "jee_weight"       (optional: only rows where this column is > 0)}
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .. import schema
from .plan import Plan

CASTS = {"int": int, "float": float, "str": str}


def load_rules(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text())


def check_rules(rules: list[dict], data_dir: str | Path) -> list[str]:
    """Static checks run by the critic tool before any data is touched."""
    errs, d = [], Path(data_dir)
    headers = {}
    for f in {r["file"] for r in rules}:
        p = d / f
        if not p.exists():
            errs.append(f"file not found: {f}")
            continue
        with open(p, newline="", encoding="utf-8") as fh:
            headers[f] = set(next(csv.reader(fh)))
    for i, r in enumerate(rules):
        h = headers.get(r["file"], set())
        cols = []
        if r["kind"] == "node":
            if r["label"] not in schema.NODES:
                errs.append(f"rule {i}: unknown label {r['label']}")
                continue
            cols.append(r["key"])
            allowed = set(schema.NODES[r["label"]]["required"]) | set(schema.NODES[r["label"]]["optional"])
            for prop in r.get("props", {}):
                if prop not in allowed:
                    errs.append(f"rule {i}: {r['label']} has no property {prop!r} in the schema")
            missing = set(schema.NODES[r["label"]]["required"]) - set(r.get("props", {}))
            if missing:
                errs.append(f"rule {i}: {r['label']} rule does not set required {sorted(missing)}")
        elif r["kind"] == "rel":
            if r["type"] not in schema.RELS:
                errs.append(f"rule {i}: unknown relationship {r['type']}")
                continue
            src, dst, _ = schema.RELS[r["type"]]
            if r["from"][0] != src or (dst != "*" and r["to"][0] != dst):
                errs.append(f"rule {i}: {r['type']} must go ({src})->({dst})")
            cols.append(r["from"][1])
            if "to_constant" not in r:
                cols.append(r["to"][1])
            if r.get("when"):
                cols.append(r["when"])
        else:
            errs.append(f"rule {i}: unknown kind {r['kind']}")
        for spec in r.get("props", {}).values():
            if isinstance(spec, str):
                cols.append(spec)
            elif "column" in spec and "lookup" not in spec:
                cols.append(spec["column"])
            elif "lookup" in spec:
                cols.append(spec["lookup"]["on"])
        for c in cols:
            if c not in h:
                errs.append(f"rule {i}: column {c!r} not in {r['file']} (has {sorted(h)})")
    return errs


def _rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [{k.strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]


def execute_rules(rules: list[dict], data_dir: str | Path) -> Plan:
    d = Path(data_dir)
    cache: dict[str, list[dict]] = {}

    def rows(f):
        if f not in cache:
            cache[f] = _rows(d / f)
        return cache[f]

    def value(row, spec):
        if isinstance(spec, str):
            v = row.get(spec, "")
        elif "lookup" in spec:
            lk = spec["lookup"]
            match = next((r for r in rows(lk["file"]) if r[lk["match"]] == row.get(lk["on"])), None)
            v = match.get(lk["column"], "") if match else ""
        else:
            v = row.get(spec["column"], "")
        if v == "":
            return None
        cast = CASTS.get(spec.get("type", "str") if isinstance(spec, dict) else "str", str)
        try:
            return cast(v)
        except ValueError:
            return None

    plan = Plan(source="rules")
    for r in (x for x in rules if x["kind"] == "node"):
        for row in rows(r["file"]):
            props = {p: value(row, s) for p, s in r.get("props", {}).items()}
            props.update(r.get("constants", {}))
            plan.add_node(r["label"], row[r["key"]], **props)
    for r in (x for x in rules if x["kind"] == "rel"):
        for row in rows(r["file"]):
            if r.get("when"):
                try:
                    if float(row.get(r["when"]) or 0) <= 0:
                        continue
                except ValueError:
                    continue
            src = row[r["from"][1]]
            targets = [r["to_constant"]] if "to_constant" in r else (
                [t.strip() for t in row[r["to"][1]].split(r["split"]) if t.strip()] if r.get("split")
                else [row[r["to"][1]]])
            srcs = [s.strip() for s in src.split(r["split_from"])] if r.get("split_from") else [src]
            props = {p: value(row, s) for p, s in r.get("props", {}).items()}
            for s in srcs:
                for t in targets:
                    if s and t:
                        plan.add_rel(r["type"], (r["from"][0], s), (r["to"][0], t), **props)
    return plan
