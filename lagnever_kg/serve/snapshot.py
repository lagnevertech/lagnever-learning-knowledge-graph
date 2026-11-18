"""In-process, read-only snapshot of the curriculum layers.

The curriculum changes only when a new build is published, so the serving
layer keeps it in memory (a few thousand nodes, a few MB) and answers
curriculum questions in microseconds. Only per-student state goes to the
database on each request.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np


@dataclass
class CurriculumSnapshot:
    version: str = ""
    concepts: dict[str, dict] = field(default_factory=dict)
    chapters: dict[str, dict] = field(default_factory=dict)
    concept_chapter: dict[str, str] = field(default_factory=dict)
    requires: dict[str, list[tuple[str, float]]] = field(default_factory=lambda: defaultdict(list))
    required_by: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    misconceptions: dict[str, dict] = field(default_factory=dict)
    misc_by_concept: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    formulas_by_concept: dict[str, list[dict]] = field(default_factory=lambda: defaultdict(list))
    questions: dict[str, dict] = field(default_factory=dict)
    questions_by_concept: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    traps_by_question: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    chunks: dict[str, dict] = field(default_factory=dict)
    chunk_mentions: dict[str, list[tuple[str, float]]] = field(default_factory=lambda: defaultdict(list))
    chunks_by_entity: dict[str, list[tuple[str, float]]] = field(default_factory=lambda: defaultdict(list))
    _emb_ids: list[str] = field(default_factory=list)
    _emb: np.ndarray | None = None

    # ------------------------------------------------------------ building
    def finalize(self) -> "CurriculumSnapshot":
        ids = [cid for cid, c in self.chunks.items() if c.get("embedding") is not None]
        if ids:
            m = np.asarray([self.chunks[i]["embedding"] for i in ids], dtype=np.float32)
            m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-9
            self._emb_ids, self._emb = ids, m
        for cid, lst in self.chunk_mentions.items():
            for eid, conf in lst:
                self.chunks_by_entity[eid].append((cid, conf))
        return self

    # ------------------------------------------------------------ queries
    def ancestors(self, concept_id: str, depth: int = 3) -> list[tuple[str, float, int]]:
        """Prerequisites up to `depth` hops: (id, path strength, hops), strongest first."""
        best: dict[str, tuple[float, int]] = {}
        frontier = [(concept_id, 1.0, 0)]
        while frontier:
            nxt = []
            for cid, s, d in frontier:
                if d >= depth:
                    continue
                for req, st in self.requires.get(cid, []):
                    ps = s * st
                    if req not in best or ps > best[req][0]:
                        best[req] = (ps, d + 1)
                        nxt.append((req, ps, d + 1))
            frontier = nxt
        return sorted(((k, v[0], v[1]) for k, v in best.items()), key=lambda t: -t[1])

    def vector_search(self, qvec, k: int = 3, restrict: set[str] | None = None) -> list[tuple[str, float]]:
        if self._emb is None:
            return []
        q = np.asarray(qvec, dtype=np.float32)
        q /= np.linalg.norm(q) + 1e-9
        sims = self._emb @ q
        order = np.argsort(-sims)
        out = []
        for i in order:
            cid = self._emb_ids[i]
            if restrict is None or cid in restrict:
                out.append((cid, float(sims[i])))
                if len(out) == k:
                    break
        return out

    def stats(self) -> dict:
        return {"version": self.version, "concepts": len(self.concepts),
                "prerequisite_edges": sum(len(v) for v in self.requires.values()),
                "misconceptions": len(self.misconceptions), "questions": len(self.questions),
                "chunks": len(self.chunks),
                "mentions": sum(len(v) for v in self.chunk_mentions.values())}


def snapshot_from_records(version, concepts, chapters, part_of, requires, misconceptions, about,
                          formulas, questions, tests, traps, chunks, mentions) -> CurriculumSnapshot:
    """Assemble a snapshot from flat records (shared by every store backend)."""
    s = CurriculumSnapshot(version=version)
    s.concepts = {c["id"]: c for c in concepts}
    s.chapters = {c["id"]: c for c in chapters}
    s.concept_chapter = dict(part_of)
    for a, b, st in requires:
        s.requires[a].append((b, float(st if st is not None else 0.5)))
        s.required_by[b].append(a)
    s.misconceptions = {m["id"]: m for m in misconceptions}
    for mid, cid in about:
        s.misc_by_concept[cid].append(mid)
    for f, cid in formulas:
        s.formulas_by_concept[cid].append(f)
    s.questions = {q["id"]: q for q in questions}
    for qid, cid in tests:
        s.questions_by_concept[cid].append(qid)
    for qid, mid in traps:
        s.traps_by_question[qid].append(mid)
    s.chunks = {c["id"]: c for c in chunks}
    for cid, eid, conf in mentions:
        s.chunk_mentions[cid].append((eid, float(conf or 0.5)))
    return s.finalize()
