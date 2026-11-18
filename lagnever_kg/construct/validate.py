"""Quality gates. A plan that fails any ERROR check is never written."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from .. import schema
from .plan import Plan


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def __str__(self) -> str:
        s = [f"validation: {'PASS' if self.ok else 'FAIL'} "
             f"({len(self.errors)} errors, {len(self.warnings)} warnings)"]
        s += [f"  ERROR {e}" for e in self.errors[:30]]
        s += [f"  warn  {w}" for w in self.warnings[:30]]
        return "\n".join(s)


def find_cycle(edges: dict[str, set[str]]) -> list[str] | None:
    """Return one cycle in a directed graph, or None (iterative DFS)."""
    WHITE, GREY, BLACK = 0, 1, 2
    color = defaultdict(int)
    parent: dict[str, str] = {}
    for start in list(edges):
        if color[start] != WHITE:
            continue
        stack = [(start, iter(edges.get(start, ())))]
        color[start] = GREY
        while stack:
            node, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                color[node] = BLACK
                stack.pop()
            elif color[nxt] == GREY:
                cyc, cur = [nxt], node
                while cur != nxt:
                    cyc.append(cur)
                    cur = parent[cur]
                return list(reversed(cyc + [nxt]))
            elif color[nxt] == WHITE:
                parent[nxt] = node
                color[nxt] = GREY
                stack.append((nxt, iter(edges.get(nxt, ()))))
    return None


def validate(plan: Plan, existing: set[tuple[str, str]] | None = None) -> Report:
    """Check a plan. `existing` = node identities already in the graph (for incremental builds)."""
    rep = Report()
    known: dict[tuple[str, str], dict] = {}
    for n in plan.nodes:
        rep.errors += schema.check_node(n.label, n.props)
        if n.ident() in known and known[n.ident()] != n.props:
            rep.errors.append(f"conflicting duplicate node {n.ident()}")
        known[n.ident()] = n.props
    universe = set(known) | (existing or set())

    seen_rels = set()
    for r in plan.rels:
        rep.errors += schema.check_rel(r.type, r.src[0], r.dst[0], r.props)
        for end in (r.src, r.dst):
            if end not in universe:
                rep.errors.append(f"{r.type} references missing node {end}")
        k = (r.type, r.src, r.dst)
        if k in seen_rels:
            rep.warnings.append(f"duplicate relationship {k} (will be merged)")
        seen_rels.add(k)
        if r.type == "REQUIRES" and r.src == r.dst:
            rep.errors.append(f"concept requires itself: {r.src[1]}")

    # Prerequisites must form a DAG, otherwise "what to learn first" is undefined.
    prereq = defaultdict(set)
    for r in plan.rels:
        if r.type == "REQUIRES":
            prereq[r.src[1]].add(r.dst[1])
    cyc = find_cycle(prereq)
    if cyc:
        rep.errors.append("prerequisite cycle: " + " -> ".join(cyc))

    # Coverage checks.
    concepts = {k for (l, k) in known if l == "Concept"}
    in_chapter = {r.src[1] for r in plan.rels if r.type == "PART_OF"}
    for c in sorted(concepts - in_chapter):
        rep.errors.append(f"concept {c} is not PART_OF any chapter")
    about = {r.src[1] for r in plan.rels if r.type == "ABOUT"}
    for (l, k) in known:
        if l == "Misconception" and k not in about:
            rep.errors.append(f"misconception {k} is not ABOUT any concept")
        if l == "Question" and not any(r.type == "TESTS" and r.src == (l, k) for r in plan.rels):
            rep.errors.append(f"question {k} does not TEST any concept")
    with_misc = {r.dst[1] for r in plan.rels if r.type == "ABOUT"}
    tested = {r.dst[1] for r in plan.rels if r.type == "TESTS"}
    no_q = sorted(concepts - tested)
    if no_q:
        rep.warnings.append(f"{len(no_q)} concepts have no practice question yet")
    rep.stats = {
        **plan.summary(),
        "concepts_with_misconceptions": len(concepts & with_misc),
        "concepts_with_questions": len(concepts & tested),
        "concepts_total": len(concepts),
    }
    return rep
