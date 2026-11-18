"""Lagnever learning knowledge graph: the single source of truth for the schema.

Four layers, following the domain / lexical / subject split from the
Agentic Knowledge Graph Construction course:

  Curriculum (domain graph, from structured CSVs)
    (:Exam) (:Chapter) (:Concept) (:Formula) (:Misconception) (:Question)
  Lexical graph (from unstructured notes)
    (:Document)<-[:FROM_DOCUMENT]-(:Chunk)-[:NEXT_CHUNK]->(:Chunk)
  Subject graph (entities extracted from chunks, resolved onto the domain graph)
    (:Chunk)-[:MENTIONS]->(:Concept|:Misconception)
  Student layer (written at runtime by the tutor)
    (:Student)-[:MASTERY]->(:Concept)
    (:Student)-[:HAS_TRICKY_SPOT]->(:Misconception)

Everything an agent proposes is checked against this file before it is written.
"""
from __future__ import annotations

SCHEMA_VERSION = "2026.11.1"

# label -> (key property, required properties, optional properties)
NODES: dict[str, dict] = {
    "Exam":          {"key": "id", "required": ["name"], "optional": ["board"]},
    "Chapter":       {"key": "id", "required": ["name", "subject", "grade"], "optional": ["order"]},
    "Concept":       {"key": "id", "required": ["name", "description", "difficulty"],
                      "optional": ["jee_weight", "cbse_weight", "grade", "subject"]},
    "Formula":       {"key": "id", "required": ["name", "expression"], "optional": ["spoken"]},
    "Misconception": {"key": "id", "required": ["description", "correction"],
                      "optional": ["spoken_hint", "severity", "source"]},
    "Question":      {"key": "id", "required": ["text", "answer", "difficulty"], "optional": ["exam"]},
    "Document":      {"key": "id", "required": ["title", "source"], "optional": ["checksum"]},
    "Chunk":         {"key": "id", "required": ["text", "index"], "optional": ["embedding", "checksum"]},
    "Student":       {"key": "id", "required": [], "optional": ["grade", "board", "target_exam", "language"]},
    "Build":         {"key": "id", "required": ["schema_version", "fingerprint", "built_at"],
                      "optional": ["stats", "status"]},
}

# rel type -> (from label, to label, allowed properties)
RELS: dict[str, tuple[str, str, list[str]]] = {
    "PART_OF":         ("Concept", "Chapter", []),
    "REQUIRES":        ("Concept", "Concept", ["strength"]),
    "ASSESSED_IN":     ("Concept", "Exam", ["weight"]),
    "USED_IN":         ("Formula", "Concept", []),
    "ABOUT":           ("Misconception", "Concept", []),
    "TESTS":           ("Question", "Concept", []),
    "TRAPS":           ("Question", "Misconception", []),
    "FROM_DOCUMENT":   ("Chunk", "Document", []),
    "NEXT_CHUNK":      ("Chunk", "Chunk", []),
    "MENTIONS":        ("Chunk", "*", ["confidence", "method"]),
    "MASTERY":         ("Student", "Concept", ["p", "attempts", "correct", "streak", "last_seen"]),
    "HAS_TRICKY_SPOT": ("Student", "Misconception",
                        ["status", "right_in_a_row", "count", "first_seen", "last_seen"]),
}

MENTION_TARGETS = ("Concept", "Misconception", "Formula")

EMBEDDING_DIM = 1536  # text-embedding-3-small in production

CONSTRAINTS = [
    f"CREATE CONSTRAINT {label.lower()}_id IF NOT EXISTS FOR (n:{label}) REQUIRE n.{spec['key']} IS UNIQUE"
    for label, spec in NODES.items()
]

INDEXES = [
    "CREATE INDEX concept_chapter IF NOT EXISTS FOR (c:Concept) ON (c.grade, c.subject)",
    "CREATE FULLTEXT INDEX chunk_text IF NOT EXISTS FOR (c:Chunk) ON EACH [c.text]",
    "CREATE FULLTEXT INDEX concept_text IF NOT EXISTS FOR (c:Concept) ON EACH [c.name, c.description]",
    f"""CREATE VECTOR INDEX chunk_embedding IF NOT EXISTS FOR (c:Chunk) ON (c.embedding)
        OPTIONS {{indexConfig: {{`vector.dimensions`: {EMBEDDING_DIM}, `vector.similarity_function`: 'cosine'}}}}""",
]


def check_node(label: str, props: dict) -> list[str]:
    """Return a list of problems with a proposed node (empty list = valid)."""
    if label not in NODES:
        return [f"unknown label {label!r}"]
    spec = NODES[label]
    errs = []
    if not props.get(spec["key"]):
        errs.append(f"{label} missing key {spec['key']!r}")
    for p in spec["required"]:
        if props.get(p) in (None, ""):
            errs.append(f"{label}({props.get(spec['key'])}) missing required {p!r}")
    allowed = {spec["key"], *spec["required"], *spec["optional"]}
    extra = set(props) - allowed
    if extra:
        errs.append(f"{label}({props.get(spec['key'])}) has unknown properties {sorted(extra)}")
    return errs


def check_rel(rel: str, src_label: str, dst_label: str, props: dict) -> list[str]:
    if rel not in RELS:
        return [f"unknown relationship {rel!r}"]
    src, dst, allowed = RELS[rel]
    errs = []
    if src_label != src:
        errs.append(f"{rel} must start at {src}, got {src_label}")
    if dst != "*" and dst_label != dst:
        errs.append(f"{rel} must end at {dst}, got {dst_label}")
    if dst == "*" and rel == "MENTIONS" and dst_label not in MENTION_TARGETS:
        errs.append(f"MENTIONS cannot target {dst_label}")
    extra = set(props) - set(allowed)
    if extra:
        errs.append(f"{rel} has unknown properties {sorted(extra)}")
    return errs


def describe() -> str:
    """Compact text description of the schema, given to the agents as context."""
    lines = [f"Schema version {SCHEMA_VERSION}", "Nodes:"]
    for label, s in NODES.items():
        lines.append(f"  ({label}) key={s['key']} required={s['required']} optional={s['optional']}")
    lines.append("Relationships:")
    for r, (a, b, p) in RELS.items():
        lines.append(f"  ({a})-[:{r} {p}]->({b})")
    return "\n".join(lines)
