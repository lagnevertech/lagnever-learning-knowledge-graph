"""Neo4j backend (production: Neo4j AuraDB / self-hosted 5.x).

* Writes are idempotent UNWIND ... MERGE batches, one label / rel type at a time.
* Curriculum reads happen once per build (snapshot); per-request reads touch only
  the student's own relationships through the unique-constraint index on :Student(id).
* Every query is parameterised; no string-built Cypher from user input.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict

from neo4j import GraphDatabase, Driver
from neo4j.exceptions import ServiceUnavailable, SessionExpired, TransientError

from .. import schema
from ..construct.plan import Plan
from ..serve.snapshot import CurriculumSnapshot, snapshot_from_records
from .base import StudentState

RETRYABLE = (ServiceUnavailable, SessionExpired, TransientError)


def _clean(v):
    # Neo4j properties must be primitives or lists of primitives.
    if isinstance(v, dict):
        return json.dumps(v, sort_keys=True)
    return v


class Neo4jStore:
    def __init__(self, uri: str, user: str, password: str, database: str | None = None,
                 driver: Driver | None = None, batch_size: int = 500):
        self.driver = driver or GraphDatabase.driver(
            uri, auth=(user, password), max_connection_pool_size=50,
            connection_acquisition_timeout=5.0, max_transaction_retry_time=5.0)
        self.db = database
        self.batch = batch_size

    @classmethod
    def from_env(cls):
        import os
        user = os.environ.get("NEO4J_USERNAME") or "neo4j"
        # same database rule as the course's neo4j_for_adk helper
        db = os.environ.get("NEO4J_DATABASE") or os.environ.get("NEO4J_USERNAME") or None
        return cls(os.environ["NEO4J_URI"], user, os.environ["NEO4J_PASSWORD"], db)

    def close(self):
        self.driver.close()

    # ------------------------------------------------------------ plumbing
    def _write(self, query, **params):
        with self.driver.session(database=self.db) as s:
            return s.execute_write(lambda tx: tx.run(query, **params).consume().counters)

    def _read(self, query, **params):
        with self.driver.session(database=self.db) as s:
            return s.execute_read(lambda tx: [r.data() for r in tx.run(query, **params)])

    def ping(self) -> bool:
        try:
            self.driver.verify_connectivity()
            return True
        except Exception:
            return False

    def ensure_schema(self):
        for q in schema.CONSTRAINTS + schema.INDEXES:
            try:
                self._write(q)
            except Exception as e:  # e.g. vector index unsupported on old servers
                if "vector" not in q.lower():
                    raise
                print("warning: vector index not created:", e)

    # ------------------------------------------------------------ build writes
    def write_plan(self, plan: Plan, build: dict) -> dict:
        by_label = defaultdict(list)
        for n in plan.nodes:
            by_label[n.label].append({"key": n.key, "props": {k: _clean(v) for k, v in n.props.items()}})
        created = 0
        for label, rows in by_label.items():
            key = schema.NODES[label]["key"]
            q = (f"UNWIND $rows AS row MERGE (n:`{label}` {{{key}: row.key}}) "
                 f"SET n += row.props")
            for i in range(0, len(rows), self.batch):
                created += self._write(q, rows=rows[i:i + self.batch]).nodes_created
        by_type = defaultdict(list)
        for r in plan.rels:
            by_type[(r.type, r.src[0], r.dst[0])].append(
                {"s": r.src[1], "d": r.dst[1], "props": {k: _clean(v) for k, v in r.props.items()}})
        rels = 0
        for (t, sl, dl), rows in by_type.items():
            sk, dk = schema.NODES[sl]["key"], schema.NODES[dl]["key"]
            q = (f"UNWIND $rows AS row MATCH (a:`{sl}` {{{sk}: row.s}}) MATCH (b:`{dl}` {{{dk}: row.d}}) "
                 f"MERGE (a)-[r:`{t}`]->(b) SET r += row.props")
            for i in range(0, len(rows), self.batch):
                rels += self._write(q, rows=rows[i:i + self.batch]).relationships_created
        self._write("MERGE (b:Build {id: $id}) SET b += $props",
                    id=build["id"], props={k: _clean(v) for k, v in build.items() if k != "id"})
        return {"nodes_created": created, "rels_created": rels, "nodes": len(plan.nodes), "rels": len(plan.rels)}

    def current_build(self):
        rows = self._read("MATCH (b:Build) WHERE coalesce(b.status,'published') = 'published' "
                          "RETURN b {.*} AS b ORDER BY b.built_at DESC LIMIT 1")
        return rows[0]["b"] if rows else None

    def prune_stale(self, label: str, keep_keys: list[str]) -> int:
        """Remove curriculum nodes that a new build no longer contains (never students)."""
        assert label not in ("Student", "Build")
        return self._write(f"MATCH (n:`{label}`) WHERE NOT n.id IN $keep DETACH DELETE n",
                           keep=keep_keys).nodes_deleted

    # ------------------------------------------------------------ snapshot
    def load_snapshot(self) -> CurriculumSnapshot:
        b = self.current_build() or {}
        R = self._read
        return snapshot_from_records(
            version=b.get("id", "unknown"),
            concepts=[r["c"] for r in R("MATCH (c:Concept) RETURN c {.*} AS c")],
            chapters=[r["c"] for r in R("MATCH (c:Chapter) RETURN c {.*} AS c")],
            part_of=[(r["a"], r["b"]) for r in R("MATCH (a:Concept)-[:PART_OF]->(b:Chapter) RETURN a.id AS a, b.id AS b")],
            requires=[(r["a"], r["b"], r["s"]) for r in R(
                "MATCH (a:Concept)-[r:REQUIRES]->(b:Concept) RETURN a.id AS a, b.id AS b, r.strength AS s")],
            misconceptions=[r["m"] for r in R("MATCH (m:Misconception) RETURN m {.*} AS m")],
            about=[(r["m"], r["c"]) for r in R("MATCH (m:Misconception)-[:ABOUT]->(c:Concept) RETURN m.id AS m, c.id AS c")],
            formulas=[(r["f"], r["c"]) for r in R("MATCH (f:Formula)-[:USED_IN]->(c:Concept) RETURN f {.*} AS f, c.id AS c")],
            questions=[r["q"] for r in R("MATCH (q:Question) RETURN q {.*} AS q")],
            tests=[(r["q"], r["c"]) for r in R("MATCH (q:Question)-[:TESTS]->(c:Concept) RETURN q.id AS q, c.id AS c")],
            traps=[(r["q"], r["m"]) for r in R("MATCH (q:Question)-[:TRAPS]->(m:Misconception) RETURN q.id AS q, m.id AS m")],
            chunks=[r["c"] for r in R("MATCH (c:Chunk) RETURN c {.*} AS c")],
            mentions=[(r["c"], r["e"], r["conf"]) for r in R(
                "MATCH (c:Chunk)-[m:MENTIONS]->(e) RETURN c.id AS c, e.id AS e, m.confidence AS conf")],
        )

    # ------------------------------------------------------------ student layer
    def get_student(self, student_id: str) -> StudentState:
        rows = self._read(
            """OPTIONAL MATCH (s:Student {id: $sid})
               CALL {
                 WITH s
                 OPTIONAL MATCH (s)-[m:MASTERY]->(c:Concept)
                 RETURN collect(CASE WHEN c IS NULL THEN NULL ELSE [c.id, properties(m)] END) AS mastery }
               CALL {
                 WITH s
                 OPTIONAL MATCH (s)-[t:HAS_TRICKY_SPOT]->(x:Misconception)
                 RETURN collect(CASE WHEN x IS NULL THEN NULL ELSE [x.id, properties(t)] END) AS tricky }
               RETURN properties(s) AS profile, mastery, tricky""", sid=student_id)
        if not rows or rows[0]["profile"] is None:
            return StudentState(student_id)
        r = rows[0]
        return StudentState(student_id, r["profile"] or {},
                            {k: v for k, v in r["mastery"]}, {k: v for k, v in r["tricky"]})

    def upsert_student(self, student_id, profile):
        self._write("MERGE (s:Student {id: $sid}) SET s += $p", sid=student_id,
                    p={k: v for k, v in profile.items() if v is not None})

    def apply_student_update(self, student_id, mastery, tricky):
        self._write(
            """MERGE (s:Student {id: $sid})
               WITH s
               CALL {
                 WITH s
                 UNWIND $mastery AS m
                 MATCH (c:Concept {id: m.id})
                 MERGE (s)-[r:MASTERY]->(c) SET r += m.props
               }
               CALL {
                 WITH s
                 UNWIND $tricky AS t
                 MATCH (x:Misconception {id: t.id})
                 MERGE (s)-[r:HAS_TRICKY_SPOT]->(x) SET r += t.props
               }""",
            sid=student_id,
            mastery=[{"id": k, "props": v} for k, v in mastery.items()],
            tricky=[{"id": k, "props": v} for k, v in tricky.items()])

    def delete_student(self, student_id):
        """Right-to-erasure: removes the student node and all of their state."""
        self._write("MATCH (s:Student {id: $sid}) DETACH DELETE s", sid=student_id)
