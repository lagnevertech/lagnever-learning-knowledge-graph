"""In-memory store with the same behaviour as the Neo4j store (MERGE semantics)."""
from __future__ import annotations

import copy
import threading

from ..construct.plan import Plan
from ..serve.snapshot import CurriculumSnapshot, snapshot_from_records
from .base import StudentState


class MemoryStore:
    def __init__(self):
        self.nodes: dict[tuple[str, str], dict] = {}
        self.rels: dict[tuple[str, tuple, tuple], dict] = {}
        self.students: dict[str, StudentState] = {}
        self.builds: list[dict] = []
        self._lock = threading.Lock()

    def ensure_schema(self):
        return None

    def ping(self):
        return True

    def write_plan(self, plan: Plan, build: dict) -> dict:
        with self._lock:
            created = 0
            for n in plan.nodes:
                k = n.ident()
                created += k not in self.nodes
                self.nodes.setdefault(k, {}).update(n.props)
            for r in plan.rels:
                k = (r.type, r.src, r.dst)
                self.rels.setdefault(k, {}).update(r.props)
            self.builds.append(build)
            return {"nodes_created": created, "nodes": len(plan.nodes), "rels": len(plan.rels)}

    def current_build(self):
        return self.builds[-1] if self.builds else None

    def _by_label(self, label):
        return [dict(p) for (l, _), p in self.nodes.items() if l == label]

    def _rels(self, t):
        return [(s, d, p) for (tt, s, d), p in self.rels.items() if tt == t]

    def load_snapshot(self) -> CurriculumSnapshot:
        b = self.current_build() or {}
        return snapshot_from_records(
            version=b.get("id", "dev"),
            concepts=self._by_label("Concept"),
            chapters=self._by_label("Chapter"),
            part_of=[(s[1], d[1]) for s, d, _ in self._rels("PART_OF")],
            requires=[(s[1], d[1], p.get("strength")) for s, d, p in self._rels("REQUIRES")],
            misconceptions=self._by_label("Misconception"),
            about=[(s[1], d[1]) for s, d, _ in self._rels("ABOUT")],
            formulas=[(self.nodes[s], d[1]) for s, d, _ in self._rels("USED_IN")],
            questions=self._by_label("Question"),
            tests=[(s[1], d[1]) for s, d, _ in self._rels("TESTS")],
            traps=[(s[1], d[1]) for s, d, _ in self._rels("TRAPS")],
            chunks=self._by_label("Chunk"),
            mentions=[(s[1], d[1], p.get("confidence")) for s, d, p in self._rels("MENTIONS")],
        )

    def get_student(self, student_id: str) -> StudentState:
        with self._lock:
            st = self.students.get(student_id)
            return copy.deepcopy(st) if st else StudentState(student_id)

    def upsert_student(self, student_id, profile):
        with self._lock:
            self.students.setdefault(student_id, StudentState(student_id)).profile.update(profile)

    def apply_student_update(self, student_id, mastery, tricky):
        with self._lock:
            st = self.students.setdefault(student_id, StudentState(student_id))
            for cid, m in mastery.items():
                st.mastery.setdefault(cid, {}).update(m)
            for mid, t in tricky.items():
                st.tricky.setdefault(mid, {}).update(t)

    def delete_student(self, student_id):
        with self._lock:
            self.students.pop(student_id, None)
