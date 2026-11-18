"""A construction plan: the backend-neutral list of nodes and relationships to write.

Agents never write to the database directly. They produce (or help produce) a
plan; the plan is validated; only a valid plan is written, idempotently.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Node:
    label: str
    key: str
    props: dict

    def ident(self) -> tuple[str, str]:
        return (self.label, self.key)


@dataclass(frozen=True)
class Rel:
    type: str
    src: tuple[str, str]   # (label, key)
    dst: tuple[str, str]
    props: dict = field(default_factory=dict)


@dataclass
class Plan:
    nodes: list[Node] = field(default_factory=list)
    rels: list[Rel] = field(default_factory=list)
    source: str = ""

    def add_node(self, label: str, key: str, **props) -> None:
        props = {k: v for k, v in props.items() if v not in (None, "")}
        self.nodes.append(Node(label, key, {"id": key, **props}))

    def add_rel(self, type_: str, src: tuple[str, str], dst: tuple[str, str], **props) -> None:
        self.rels.append(Rel(type_, src, dst, {k: v for k, v in props.items() if v is not None}))

    def extend(self, other: "Plan") -> "Plan":
        self.nodes += other.nodes
        self.rels += other.rels
        return self

    def fingerprint(self) -> str:
        """Stable hash of the plan content, recorded with each build for traceability."""
        body = json.dumps(
            [[n.label, n.key, sorted(n.props.items())] for n in sorted(self.nodes, key=lambda n: n.ident())]
            + [[r.type, r.src, r.dst, sorted(r.props.items())]
               for r in sorted(self.rels, key=lambda r: (r.type, r.src, r.dst))],
            default=str,
        )
        return hashlib.sha256(body.encode()).hexdigest()[:16]

    def summary(self) -> dict:
        out: dict[str, int] = {}
        for n in self.nodes:
            out[n.label] = out.get(n.label, 0) + 1
        for r in self.rels:
            out[f":{r.type}"] = out.get(f":{r.type}", 0) + 1
        return out
