"""Personalisation service used by the tutor agents.

Per request: at most one indexed read of the student's own state (often served
from a write-through cache) + in-memory curriculum lookups. Per answer: one
write transaction.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict

from ..store.base import Store, StudentState
from . import mastery as M
from .snapshot import CurriculumSnapshot


class StudentCache:
    """Small write-through LRU cache of student state.

    Correct across several API replicas when requests for one student are routed
    to the same replica (consistent hashing on student_id); the TTL bounds
    staleness otherwise.
    """

    def __init__(self, maxsize: int = 20000, ttl: float = 60.0):
        self.max, self.ttl = maxsize, ttl
        self._d: OrderedDict[str, tuple[float, StudentState]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, sid):
        with self._lock:
            hit = self._d.get(sid)
            if hit and time.monotonic() - hit[0] < self.ttl:
                self._d.move_to_end(sid)
                return hit[1]
            return None

    def put(self, sid, st):
        with self._lock:
            self._d[sid] = (time.monotonic(), st)
            self._d.move_to_end(sid)
            while len(self._d) > self.max:
                self._d.popitem(last=False)

    def drop(self, sid):
        with self._lock:
            self._d.pop(sid, None)


class Personalizer:
    def __init__(self, store: Store, embedder=None, cache: StudentCache | None = None,
                 snapshot: CurriculumSnapshot | None = None):
        self.store = store
        self.embedder = embedder
        self.cache = cache or StudentCache()
        self.snap = snapshot or store.load_snapshot()
        self._snap_lock = threading.Lock()
        if embedder is not None and self.snap.concepts:
            self._concept_index()          # warm up so the first request isn't slow

    # ------------------------------------------------------------ lifecycle
    def refresh_if_new_build(self) -> bool:
        b = self.store.current_build()
        if b and b.get("id") != self.snap.version:
            snap = self.store.load_snapshot()
            with self._snap_lock:
                self.snap = snap
            if self.embedder is not None:
                self._concept_index()
            return True
        return False

    def student(self, sid: str) -> StudentState:
        st = self.cache.get(sid)
        if st is None:
            st = self.store.get_student(sid)
            self.cache.put(sid, st)
        return st

    # ------------------------------------------------------------ helpers
    def _p(self, st: StudentState, cid: str, now=None) -> float:
        c = self.snap.concepts.get(cid, {})
        return M.effective(st.mastery.get(cid), c.get("difficulty"), now,
                           grade_gap=M.grade_gap(st.profile.get("grade"), c.get("grade")))

    def _concept_brief(self, cid):
        c = self.snap.concepts[cid]
        return {"id": cid, "name": c["name"], "description": c["description"],
                "difficulty": c.get("difficulty"), "chapter": self.snap.concept_chapter.get(cid)}

    # ------------------------------------------------------------ concept linking
    def _concept_index(self):
        """Embeddings of concept descriptions (+ aliases) and of the question bank, built once per snapshot."""
        idx = getattr(self, "_cidx", None)
        if idx is not None and idx[0] == self.snap.version:
            return idx
        import numpy as np
        from ..construct.unstructured import ALIASES
        cids = list(self.snap.concepts)
        docs = [f"{self.snap.concepts[c]['name']}. {self.snap.concepts[c]['description']} "
                + " ".join(ALIASES.get(c, [])) for c in cids]
        qids = list(self.snap.questions)
        C = np.asarray(self.embedder.embed(docs), dtype=np.float32)
        Q = np.asarray(self.embedder.embed([self.snap.questions[q]["text"] for q in qids]) if qids
                       else np.zeros((0, C.shape[1])), dtype=np.float32)
        for A in (C, Q):
            if len(A):
                A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-9
        q_concepts = [self.snap_tests_of(q) for q in qids]
        self._cidx = (self.snap.version, cids, C, q_concepts, Q)
        return self._cidx

    def snap_tests_of(self, qid):
        return [c for c, qs in self.snap.questions_by_concept.items() if qid in qs]

    def find_concepts(self, text: str, k: int = 3) -> list[dict]:
        """Link a student's question / utterance to curriculum concepts.

        The utterance is first normalised from spoken maths ("x square", "mod x",
        "dy by dx") to written form. Then
          score = 0.6 * similarity to the concept description
                + 0.4 * best similarity to a bank question that tests the concept
                + alias bonus (0.2 .. 0.4, longer = more specific) for teacher/student phrasings
        """
        import numpy as np
        from ..construct.unstructured import best_alias, normalize_spoken
        if self.embedder is None:
            raise RuntimeError("find_concepts needs an embedder")
        _, cids, C, q_concepts, Q = self._concept_index()
        norm = normalize_spoken(text)
        v = np.asarray(self.embedder.embed([f"{text} {norm}"])[0], dtype=np.float32)
        v /= np.linalg.norm(v) + 1e-9
        cs = C @ v
        qbest = {}
        if len(Q):
            for i, s in enumerate(Q @ v):
                for c in q_concepts[i]:
                    qbest[c] = max(qbest.get(c, 0.0), float(s))
        scored = []
        for i, cid in enumerate(cids):
            s = 0.6 * float(cs[i]) + 0.4 * qbest.get(cid, 0.0)
            L = best_alias(cid, norm)
            if L:
                s += min(0.4, 0.2 + 0.015 * L)
            scored.append((s, cid))
        scored.sort(reverse=True)
        return [{"id": c, "name": self.snap.concepts[c]["name"], "score": round(s, 3)} for s, c in scored[:k]]

    # ------------------------------------------------------------ read APIs
    def prerequisite_gaps(self, sid: str, concept_id: str, st: StudentState | None = None,
                          limit: int = 3) -> list[dict]:
        """Weak prerequisites, the most likely cause of trouble first."""
        st = st or self.student(sid)
        out = []
        for pid, strength, hops in self.snap.ancestors(concept_id, depth=3):
            p = self._p(st, pid)
            if p < M.GAP:
                c = self.snap.concepts[pid]
                out.append({"id": pid, "name": c["name"], "mastery": round(p, 2), "hops": hops,
                            "score": round(strength * (1 - p) / hops, 3)})
        return sorted(out, key=lambda x: -x["score"])[:limit]

    def watch_for(self, sid: str, concept_id: str, st: StudentState | None = None, limit: int = 3) -> list[dict]:
        """Misconceptions the tutor should pre-empt for this student on this concept.

        Active tricky spots on the concept or its direct prerequisites come first
        (that's the "recall note before a risky step"), then the most severe
        curriculum misconceptions for the concept.
        """
        st = st or self.student(sid)
        related = {concept_id} | {p for p, _ in self.snap.requires.get(concept_id, [])}
        mine, general = [], []
        for cid in related:
            for mid in self.snap.misc_by_concept.get(cid, []):
                m = self.snap.misconceptions[mid]
                t = st.tricky.get(mid)
                item = {"id": mid, "concept": cid, "description": m["description"],
                        "correction": m["correction"], "spoken_hint": m.get("spoken_hint"),
                        "severity": m.get("severity", 1)}
                if t and t.get("status") == "active":
                    mine.append({**item, "personal": True, "count": t.get("count", 1),
                                 "right_in_a_row": t.get("right_in_a_row", 0)})
                elif cid == concept_id:
                    general.append({**item, "personal": False})
        mine.sort(key=lambda x: (-x["count"], -x["severity"]))
        general.sort(key=lambda x: -x["severity"])
        return (mine + general)[:limit]

    def pick_question(self, sid: str, concept_id: str, st: StudentState | None = None,
                      exclude: set[str] | None = None) -> dict | None:
        """Practice question matched to the student's level; prefers questions that
        target the student's own active tricky spots (deliberate practice)."""
        st = st or self.student(sid)
        p = self._p(st, concept_id)
        target = 1 + round(p * 4)             # mastery 0 -> difficulty 1, mastery 1 -> difficulty 5
        active = {m for m, t in st.tricky.items() if t.get("status") == "active"}
        best, best_s = None, -1e9
        for qid in self.snap.questions_by_concept.get(concept_id, []):
            if exclude and qid in exclude:
                continue
            q = self.snap.questions[qid]
            s = -abs(int(q["difficulty"]) - target)
            s += 2.0 * len(active & set(self.snap.traps_by_question.get(qid, [])))
            exam = st.profile.get("target_exam")
            if exam and q.get("exam") == exam:
                s += 0.5
            if s > best_s:
                best, best_s = q, s
        return best and {"id": best["id"], "text": best["text"], "answer": best["answer"],
                         "difficulty": best["difficulty"],
                         "traps": self.snap.traps_by_question.get(best["id"], [])}

    def retrieve(self, concept_id: str | None = None, query: str | None = None,
                 misconception_ids: list[str] | None = None, k: int = 2) -> list[dict]:
        """GraphRAG: chunks linked to the concept / misconceptions, re-ranked by the query."""
        scores: dict[str, float] = {}
        # A chunk that discusses the concept AND the student's own misconception beats one
        # that only mentions the concept in passing, so evidence is summed, not maxed.
        for eid in [concept_id, *(misconception_ids or [])]:
            for cid, conf in self.snap.chunks_by_entity.get(eid or "", []):
                scores[cid] = scores.get(cid, 0) + conf * (1.5 if eid != concept_id else 1.0)
        if query and self.embedder is not None:
            qv = self.embedder.embed([query])[0]
            restrict = set(scores) or None
            for cid, sim in self.snap.vector_search(qv, k=max(k * 3, 6), restrict=restrict):
                scores[cid] = scores.get(cid, 0) + sim
            if not scores:
                scores = dict(self.snap.vector_search(qv, k=k))
        top = sorted(scores.items(), key=lambda t: -t[1])[:k]
        return [{"id": cid, "text": self.snap.chunks[cid]["text"], "score": round(s, 3)} for cid, s in top]

    def tutor_context(self, sid: str, concept_id: str, query: str | None = None) -> dict:
        """Everything the tutor brain needs for one turn, in one call."""
        if concept_id not in self.snap.concepts:
            raise KeyError(f"unknown concept {concept_id}")
        st = self.student(sid)
        watch = self.watch_for(sid, concept_id, st)
        return {
            "student": {"id": sid, **{k: st.profile.get(k) for k in ("grade", "target_exam", "language")}},
            "concept": self._concept_brief(concept_id),
            "mastery": round(self._p(st, concept_id), 2),
            "prerequisite_gaps": self.prerequisite_gaps(sid, concept_id, st),
            "watch_for": watch,
            "formulas": [{"name": f["name"], "expression": f["expression"], "spoken": f.get("spoken")}
                         for f in self.snap.formulas_by_concept.get(concept_id, [])],
            "practice_question": self.pick_question(sid, concept_id, st),
            "notes": self.retrieve(concept_id, query, [w["id"] for w in watch if w.get("personal")]),
            "graph_version": self.snap.version,
        }

    def learning_path(self, sid: str, exam: str | None = None, k: int = 5, now: float | None = None) -> list[dict]:
        """Next best concepts: due reviews + the 'ready to learn' frontier, weighted by exam."""
        st = self.student(sid)
        exam = exam or st.profile.get("target_exam") or "cbse"
        grade = st.profile.get("grade")
        weight_key = "jee_weight" if exam == "jee_main" else "cbse_weight"
        out = []
        for cid, c in self.snap.concepts.items():
            if grade and c.get("grade") and int(c["grade"]) > int(grade):
                continue
            p = self._p(st, cid, now)
            raw = float(st.mastery.get(cid, {}).get("p", 0))
            w = float(c.get(weight_key) or 0.1)
            reqs = self.snap.requires.get(cid, [])
            readiness = min([self._p(st, r, now) for r, _ in reqs], default=1.0)
            m = st.mastery.get(cid, {})
            active = sum(1 for mid in self.snap.misc_by_concept.get(cid, [])
                         if st.tricky.get(mid, {}).get("status") == "active")
            if (active or (m.get("attempts", 0) >= 1 and raw < M.GAP)) and raw < M.MASTERED:
                kind, score = "fix", (w + 0.5) * (1 - p) + 0.3 * active  # struggling right now
            elif raw >= M.MASTERED and p < M.READY:
                kind, score = "review", w * (raw - p) * 2.0           # learned but fading
            elif p < M.MASTERED and readiness >= M.READY:
                kind, score = "learn", w * (1 - p) * (0.5 + readiness)
            else:
                continue
            out.append({"id": cid, "name": c["name"], "kind": kind, "mastery": round(p, 2),
                        "score": round(score, 3)})
        return sorted(out, key=lambda x: -x["score"])[:k]

    # ------------------------------------------------------------ write API
    def record_attempt(self, sid: str, concept_ids: list[str], correct: bool,
                       misconception_id: str | None = None, now: float | None = None) -> dict:
        """Update the student model after a checked step (from the sympy checker)."""
        now = now or time.time()
        st = self.student(sid)
        m_upd, t_upd, events = {}, {}, []
        for cid in concept_ids:
            if cid not in self.snap.concepts:
                continue
            old = st.mastery.get(cid)
            c = self.snap.concepts[cid]
            new = M.update_concept(old, c.get("difficulty"), correct, now,
                                   M.grade_gap(st.profile.get("grade"), c.get("grade")))
            m_upd[cid] = new
            events.append(f"mastery {cid}: {round(self._p(st, cid, now), 2)} -> {new['p']}")
        if misconception_id and misconception_id in self.snap.misconceptions and not correct:
            t_upd[misconception_id] = M.slip(st.tricky.get(misconception_id), now)
            events.append(f"tricky spot {misconception_id} active")
        if correct:
            for mid, t in st.tricky.items():
                if t.get("status") == "active":
                    about = {c for c, lst in self.snap.misc_by_concept.items() if mid in lst}
                    if about & set(concept_ids):
                        t_upd[mid] = M.right_on(t, now)
                        events.append(f"tricky spot {mid}: right {t_upd[mid]['right_in_a_row']}/{M.CLEAR_AFTER}"
                                      + (" -> cleared" if t_upd[mid]["status"] == "cleared" else ""))
        self.store.apply_student_update(sid, m_upd, t_upd)
        for cid, v in m_upd.items():
            st.mastery[cid] = v
        for mid, v in t_upd.items():
            st.tricky[mid] = v
        self.cache.put(sid, st)
        return {"mastery": {k: v["p"] for k, v in m_upd.items()}, "events": events}

    def forget_student(self, sid: str) -> None:
        self.store.delete_student(sid)
        self.cache.drop(sid)
