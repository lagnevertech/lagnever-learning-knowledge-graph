"""Glue between the knowledge graph and the real-time voice tutor (tutor.py in the voice prototype).

Per student utterance (hot path, budget < 5 ms):
  1. candidates = personalizer.find_concepts(utterance, k=8)          # shortlist (recall@10 = 1.0 on holdout)
  2. ctx = personalizer.tutor_context(student_id, current_concept)     # ~20 us warm
  3. the tutor brain gets `context_block(ctx, candidates)` in its prompt and
     returns `concept_id` (chosen from the shortlist) inside its tutor_turn tool call,
     so concept linking costs no extra model call
After the sympy checker settles a step:
  4. personalizer.record_attempt(student_id, [concept_id], correct, misconception_id)

The voice tutor's old JSON "tricky spots" memory becomes HAS_TRICKY_SPOT edges in
the graph, with the same 3-right-in-a-row clearing rule.
"""
from __future__ import annotations

from .personalize import Personalizer

# Fields to add to the voice tutor's tutor_turn tool schema.
TUTOR_TOOL_ADDITIONS = {
    "concept_id": {"type": "string",
                   "description": "Curriculum concept this turn is about; pick one id from CANDIDATE CONCEPTS."},
    "misconception_id": {"type": "string",
                         "description": "If the student's step shows a listed misconception, its id; else empty."},
}


def context_block(ctx: dict, candidates: list[dict] | None = None, max_chars: int = 1800) -> str:
    """Compact, token-cheap text for the tutor prompt."""
    L = [f"STUDENT MODEL (graph {ctx['graph_version']})",
         f"Concept: {ctx['concept']['name']} [{ctx['concept']['id']}]  mastery {ctx['mastery']:.2f}"]
    if ctx["prerequisite_gaps"]:
        L.append("Weak prerequisites: " + "; ".join(f"{g['name']} ({g['mastery']:.2f})"
                                                    for g in ctx["prerequisite_gaps"]))
    for w in ctx["watch_for"]:
        tag = f"HER TRICKY SPOT x{w.get('count', 1)}" if w.get("personal") else "common slip"
        L.append(f"Watch for [{w['id']}] ({tag}): {w['description']} -> say: {w.get('spoken_hint') or w['correction']}")
    if ctx["formulas"]:
        L.append("Formulas: " + "; ".join(f"{f['name']}: {f['expression']}" for f in ctx["formulas"][:3]))
    if ctx.get("practice_question"):
        q = ctx["practice_question"]
        L.append(f"If she asks for practice: {q['text']} (answer: {q['answer']})")
    if ctx.get("notes"):
        L.append("Teaching note: " + ctx["notes"][0]["text"].replace("\n", " ")[:500])
    if candidates:
        L.append("CANDIDATE CONCEPTS: " + ", ".join(f"{c['id']} ({c['name']})" for c in candidates))
    return "\n".join(L)[:max_chars]


class TutorKG:
    """What tutor.py's TutorSession holds instead of its JSON student memory."""

    def __init__(self, personalizer: Personalizer, student_id: str):
        self.p, self.sid = personalizer, student_id
        self.concept_id: str | None = None

    def before_turn(self, utterance: str) -> str:
        cands = self.p.find_concepts(utterance, k=8)
        if self.concept_id is None:
            self.concept_id = cands[0]["id"]
        ctx = self.p.tutor_context(self.sid, self.concept_id, utterance)
        return context_block(ctx, cands)

    def after_check(self, concept_id: str | None, verdict: str, misconception_id: str | None) -> dict:
        """verdict comes from the sympy checker: correct | wrong | unchecked."""
        if concept_id in self.p.snap.concepts:
            self.concept_id = concept_id
        if verdict not in ("correct", "wrong") or not self.concept_id:
            return {}
        return self.p.record_attempt(self.sid, [self.concept_id], verdict == "correct",
                                     misconception_id or None)
