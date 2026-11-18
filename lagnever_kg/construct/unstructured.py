"""Unstructured import: notes -> lexical graph + subject graph resolved onto the domain graph.

Pipeline per document:
  1. chunk (paragraphs, ~120-220 words, stable ids from content hash)
  2. embed each chunk
  3. extract mentions of catalog entities (LLM, grounded; or the lexical baseline)
  4. resolve every mention to an existing Concept / Misconception / Formula id
  5. anything new (a misconception the curriculum doesn't have yet) goes to a
     human review queue instead of straight into the graph
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

from rapidfuzz import fuzz

from .plan import Plan


# ---------------------------------------------------------------- chunking
def chunk_markdown(text: str, max_words: int = 130, min_words: int = 50) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur = [], []
    for p in paras:
        if p.startswith("#"):          # headings join the following paragraph
            cur.append(p)
            continue
        words = sum(len(x.split()) for x in cur) + len(p.split())
        if cur and words > max_words and sum(len(x.split()) for x in cur) >= min_words:
            chunks.append("\n\n".join(cur))
            cur = []
        cur.append(p)
    if cur:
        if chunks and sum(len(x.split()) for x in cur) < min_words // 2:
            chunks[-1] += "\n\n" + "\n\n".join(cur)
        else:
            chunks.append("\n\n".join(cur))
    return chunks


def sha(s: str, n: int = 12) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:n]


# ---------------------------------------------------------------- catalog
@dataclass
class Entity:
    label: str
    id: str
    name: str
    text: str                       # longer description used for semantic matching
    aliases: list[str] = field(default_factory=list)
    concept: str | None = None      # for misconceptions: the concept it is ABOUT


def catalog_from_plan(plan: Plan) -> list[Entity]:
    about = {r.src[1]: r.dst[1] for r in plan.rels if r.type == "ABOUT"}
    ents = []
    for n in plan.nodes:
        p = n.props
        if n.label == "Concept":
            ents.append(Entity("Concept", n.key, p["name"], f"{p['name']}. {p['description']}",
                               ALIASES.get(n.key, [])))
        elif n.label == "Misconception":
            ents.append(Entity("Misconception", n.key, p["description"][:80],
                               f"{p['description']} {p['correction']}", concept=about.get(n.key)))
        elif n.label == "Formula":
            ents.append(Entity("Formula", n.key, p["name"], f"{p['name']}: {p['expression']}"))
    return ents


# Surface forms teachers actually use. Extend over time from review-queue decisions.
ALIASES = {
    "c.sets.basics": ["set builder", "roster form", "subset", "empty set"],
    "c.sets.operations": ["union", "intersection", "venn diagram", "complement of a set"],
    "c.alg.linear_eq": ["linear equation", "solve for x"],
    "c.alg.factorising": ["factorise", "factorize", "factor the polynomial"],
    "c.alg.abs_value": ["modulus", "absolute value", "mod x", "|x|", "mod of x"],
    "c.alg.inequalities": ["inequality", "greater than", "less than"],
    "c.alg.mod_inequalities": ["mod x minus", "modulus inequality", "|x - a| <", "|x - a| >"],
    "c.fn.relations": ["cartesian product", "relation from a to b"],
    "c.fn.functions": ["domain", "range of the function", "domain and range"],
    "c.fn.composition": ["fog", "gof", "composite function", "inverse function"],
    "c.fn.graphs": ["graph of", "greatest integer function", "signum function"],
    "c.quad.equation": ["quadratic formula", "quadratic", "splitting the middle term"],
    "c.quad.discriminant": ["discriminant", "b^2 - 4ac", "nature of the roots", "equal roots", "real and distinct"],
    "c.quad.vieta": ["sum of roots", "product of roots", "sum is -b/a", "alpha plus beta", "alpha beta"],
    "c.quad.substitution": ["substitution", "put t =", "t = |x|", "biquadratic", "x^4", "|x| + 6", "mod x plus", "x^2 - 5|x|"],
    "c.complex.basics": ["complex number", "iota", "i^2", "imaginary part"],
    "c.complex.modulus_arg": ["argument of z", "modulus and argument", "polar form", "arg z"],
    "c.complex.conjugate": ["conjugate", "z bar"],
    "c.trig.ratios": ["trigonometric ratio", "sin cos tan", "standard angles"],
    "c.trig.radian": ["radians", "in degrees", "radian measure"],
    "c.trig.identities": ["half-angle identity", "sin^2", "double angle", "compound angle", "identity"],
    "c.trig.equations": ["general solution", "sin x = 1/2", "principal solution"],
    "c.seq.ap": ["arithmetic progression", "common difference", "nth term of an ap", "a.p."],
    "c.seq.gp": ["geometric progression", "common ratio", "sum to infinity", "infinite gp", "g.p."],
    "c.seq.am_gm": ["am gm", "am-gm", "arithmetic mean geometric mean"],
    "c.pnc.counting": ["fundamental principle of counting", "multiplication principle"],
    "c.pnc.factorial": ["factorial"],
    "c.pnc.permutations": ["8p3", "arrange", "arrangement", "seating", "in a row", "npr"],
    "c.pnc.combinations": ["order matters", "8c3", "selection", "choose", "ncr", "committee", "team of"],
    "c.binom.theorem": ["binomial expansion", "expand (a + b)", "expand a plus b", "whole power", "(a + b)^n"],
    "c.binom.general_term": ["general term", "middle term", "term independent of x", "coefficient of x"],
    "c.lines.slope": ["slope", "gradient of the line", "inclination"],
    "c.lines.forms": ["equation of the line", "point slope form", "intercept form"],
    "c.lines.distance": ["distance of a point from a line", "perpendicular distance"],
    "c.coord.distance": ["distance formula", "section formula", "distance between two points"],
    "c.conics.circle": ["circle", "centre and radius", "center and radius"],
    "c.conics.parabola": ["parabola", "latus rectum", "directrix"],
    "c.conics.ellipse": ["ellipse"],
    "c.conics.hyperbola": ["hyperbola"],
    "c.lim.intro": ["left hand limit", "right hand limit", "limit exists"],
    "c.lim.trig_standard": ["sin x / x", "(1 - cos x)/x^2", "standard limits", "trigonometric limit", "sin x/(2x)", "1 - cos"],
    "c.lim.algebraic": ["0/0", "factorise and cancel", "(x^n - a^n)/(x - a)", "x^2 - 4", "rationalise"],
    "c.lim.lhopital": ["l'hopital", "lhopital", "l hospital"],
    "c.diff.first_principles": ["first principle", "first principles", "f(x + h)"],
    "c.diff.rules": ["product rule", "u'v + uv'", "quotient rule", "derivative of x^n"],
    "c.diff.chain": ["chain rule", "derivative of the inside", "inner derivative", "differentiate sin of"],
    "c.diff.implicit": ["implicit differentiation", "parametric", "x^2 + y^2", "dy/dx if"],
    "c.cont.continuity": ["continuous", "continuity"],
    "c.cont.differentiability": ["differentiable", "corner", "left-hand and right-hand derivatives", "differentiability"],
    "c.aod.monotonic": ["increasing", "decreasing", "monotonic"],
    "c.aod.maxima_minima": ["maximum value", "minimum value", "maxima", "minima", "optimise", "optimize"],
    "c.aod.tangents": ["tangent", "normal to the curve", "slope of the tangent"],
    "c.int.indefinite": ["constant of integration", "+ c", "antiderivative", "indefinite integral"],
    "c.int.substitution": ["substitution works", "put u =", "du = ", "integrate 2x cos"],
    "c.int.parts": ["integration by parts", "ilate", "x e^x", "x * e^x"],
    "c.int.partial_fractions": ["partial fractions"],
    "c.int.definite": ["definite integral", "limits along with the variable", "from 0 to 1", "change the limits"],
    "c.int.area": ["area under", "area between", "area bounded"],
    "c.de.formation": ["order and degree", "order of the differential equation", "degree of the differential equation"],
    "c.de.separable": ["variable separable", "separable", "separate the variables"],
    "c.de.linear": ["integrating factor", "dy/dx + py = q", "dy/dx + y", "linear differential equation"],
    "c.mat.basics": ["matrix multiplication", "ab = ba", "order of a matrix", "matrices"],
    "c.mat.transpose": ["transpose", "symmetric matrix", "skew symmetric"],
    "c.det.evaluate": ["determinant of", "expand the determinant", "evaluate the determinant"],
    "c.det.inverse": ["inverse of a matrix", "adjoint", "inverse", "matrix inverse"],
    "c.det.linear_systems": ["system of equations", "consistent", "ax = b"],
    "c.vec.basics": ["unit vector", "position vector", "magnitude of a vector"],
    "c.vec.dot": ["dot product", "scalar product", "projection"],
    "c.vec.cross": ["cross product", "vector product"],
    "c.prob.basics": ["equally likely outcomes", "classical probability", "dice", "coin", "cards", "sample space"],
    "c.prob.conditional": ["conditional probability", "p(a|b)", "independent", "mutually exclusive", "p of a and b"],
    "c.prob.bayes": ["bayes", "reverses a conditional probability", "tests positive", "if positive"],
    "c.prob.binomial_dist": ["binomial distribution", "bernoulli trials"],
}


SPOKEN = [  # spoken Indian-English maths -> written form (applied before matching)
    (r"\bwhole power\b", "^"), (r"\bto the power( of)?\b", "^"), (r"\braised to\b", "^"),
    (r"\b(x|y|t) square(d)?\b", r"\1^2"), (r"\b(x|y|t) cube(d)?\b", r"\1^3"),
    (r"\bmod (of )?([a-z])\b", r"|\2|"), (r"\bdy by dx\b", "dy/dx"), (r"\bd y by d x\b", "dy/dx"),
    (r"\bby\b", "/"), (r"\binto\b", "*"), (r"\btends to\b", "->"), (r"\bgoes to\b", "->"),
    (r"\bequals?( to)?\b", "="), (r"\bminus\b", "-"), (r"\bplus\b", "+"),
    (r"\bzero\b", "0"), (r"\bone\b", "1"), (r"\btwo\b", "2"), (r"\bthree\b", "3"), (r"\bfour\b", "4"),
    (r"\bfive\b", "5"), (r"\bsix\b", "6"), (r"\bseven\b", "7"), (r"\beight\b", "8"),
    (r"\bnine\b", "9"), (r"\bten\b", "10"), (r"\bhalf\b", "1/2"),
]


def normalize_spoken(text: str) -> str:
    t = text.lower()
    for pat, rep in SPOKEN:
        t = re.sub(pat, rep, t)
    return re.sub(r"\s+", " ", t)


# ---------------------------------------------------------------- extraction
@dataclass
class Mention:
    entity_id: str
    label: str
    confidence: float
    evidence: str
    method: str


class Extractor(Protocol):
    def extract(self, chunk: str, catalog: list[Entity]) -> tuple[list[Mention], list[dict]]: ...


class LexicalExtractor:
    """Deterministic baseline: alias matching + TF-IDF similarity for misconceptions.

    Runs offline in ~1 ms per chunk. Used for tests, as the production fallback
    when the LLM is unavailable, and as a cross-check on LLM output.
    """

    def __init__(self, misconception_threshold: float = 0.20):
        self.th = misconception_threshold
        self._vec = None

    def _fit(self, catalog):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._mis = [e for e in catalog if e.label == "Misconception"]
        self._vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self._M = self._vec.fit_transform([e.text for e in self._mis] + [e.text for e in catalog])
        self._M = self._M[: len(self._mis)]
        self._catalog_ids = tuple(e.id for e in catalog)

    def extract(self, chunk: str, catalog: list[Entity]):
        if self._vec is None or self._catalog_ids != tuple(e.id for e in catalog):
            self._fit(catalog)
        low = chunk.lower()
        out: dict[str, Mention] = {}
        for e in catalog:
            if e.label == "Misconception":
                continue
            forms = [e.name.lower()] + [a.lower() for a in e.aliases]
            for f in forms:
                if len(f) >= 4 and alias_match(f, low) and f.replace(" ", "")[:6] in low.replace(" ", ""):
                    i = max(0, low.find(f.split()[0]))
                    out[e.id] = Mention(e.id, e.label, 0.9 if f == e.name.lower() else 0.8,
                                        chunk[max(0, i - 40): i + len(f) + 40], "alias")
                    break
        # misconceptions: compare each sentence against misconception descriptions
        sents = [s for s in re.split(r"(?<=[.!?])\s+", chunk) if len(s.split()) > 4]
        if sents and self._mis:
            from sklearn.metrics.pairwise import cosine_similarity
            S = self._vec.transform(sents)
            sim = cosine_similarity(S, self._M)
            concepts_here = {m.entity_id for m in out.values() if m.label == "Concept"}
            for j, e in enumerate(self._mis):
                i = int(sim[:, j].argmax())
                # graph-consistency constraint: a misconception is only mentioned
                # where the concept it is about is also discussed
                if sim[i, j] >= self.th and e.concept in concepts_here:
                    out[e.id] = Mention(e.id, "Misconception", round(float(sim[i, j]), 3), sents[i], "tfidf")
        return list(out.values()), []


EXTRACTION_PROMPT = """You extract knowledge-graph facts from Indian school maths teaching notes.

Catalog of existing entities (use ONLY these ids for mentions):
{catalog}

Chunk:
\"\"\"{chunk}\"\"\"

Return JSON only:
{{"mentions": [{{"id": "<catalog id>", "evidence": "<exact quote from the chunk, <= 25 words>", "confidence": 0.0-1.0}}],
  "new_misconceptions": [{{"concept_id": "<catalog Concept id>", "description": "<the student error>",
                          "correction": "<the fix>", "evidence": "<exact quote>"}}]}}

Rules: a mention means the chunk teaches or discusses that entity, not just uses a word.
A misconception mention means the chunk describes that specific student error.
Only propose a new misconception if no catalog misconception already covers it."""


class LLMExtractor:
    """Grounded LLM extraction. `complete(prompt) -> str` is any JSON-mode chat call."""

    def __init__(self, complete: Callable[[str], str], min_confidence: float = 0.5):
        self.complete = complete
        self.min_conf = min_confidence

    def extract(self, chunk: str, catalog: list[Entity]):
        cat = "\n".join(f"{e.id} | {e.label} | {e.name}" for e in catalog)
        raw = self.complete(EXTRACTION_PROMPT.format(catalog=cat, chunk=chunk))
        try:
            data = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
        except (ValueError, json.JSONDecodeError):
            return [], []
        ids = {e.id: e for e in catalog}
        mentions, new = [], []
        for m in data.get("mentions", []):
            e = ids.get(m.get("id"))
            ev = str(m.get("evidence", ""))
            conf = float(m.get("confidence", 0) or 0)
            # grounding: the id must exist and the evidence must really be in the chunk
            if e and conf >= self.min_conf and grounded(ev, chunk):
                mentions.append(Mention(e.id, e.label, round(conf, 3), ev, "llm"))
        for nm in data.get("new_misconceptions", []):
            if nm.get("concept_id") in ids and grounded(str(nm.get("evidence", "")), chunk):
                new.append(nm)
        return mentions, new


def grounded(evidence: str, chunk: str, threshold: int = 85) -> bool:
    if not evidence or len(evidence) < 8:
        return False
    return fuzz.partial_ratio(evidence.lower(), chunk.lower()) >= threshold


# ---------------------------------------------------------------- embeddings
class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OpenAIEmbedder:
    def __init__(self, model: str = "text-embedding-3-small"):
        from openai import OpenAI
        self.client, self.model = OpenAI(), model

    def embed(self, texts):
        r = self.client.embeddings.create(model=self.model, input=texts)
        return [d.embedding for d in r.data]


class LocalEmbedder:
    """Offline embedder for tests/dev: hashed word + char n-gram TF vectors (dim 1536)."""

    def __init__(self, dim: int = 1536):
        from sklearn.feature_extraction.text import HashingVectorizer
        self.w = HashingVectorizer(n_features=dim, ngram_range=(1, 2), stop_words="english",
                                   alternate_sign=False, norm="l2")
        self.c = HashingVectorizer(n_features=dim, analyzer="char_wb", ngram_range=(3, 4),
                                   alternate_sign=False, norm="l2")

    def embed(self, texts):
        import numpy as np
        v = self.w.transform(texts).toarray() + 0.5 * self.c.transform(texts).toarray()
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
        return v.tolist()


# ---------------------------------------------------------------- builder
@dataclass
class UnstructuredResult:
    plan: Plan
    review_queue: list[dict]
    stats: dict


def build_unstructured_plan(notes_dir: str | Path, catalog: list[Entity], extractor: Extractor,
                            embedder: Embedder | None) -> UnstructuredResult:
    plan, review, n_chunks, n_mentions = Plan(source="unstructured"), [], 0, 0
    for path in sorted(Path(notes_dir).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = text.splitlines()[0].lstrip("# ").strip()
        doc_id = f"doc.{path.stem}"
        plan.add_node("Document", doc_id, title=title, source=f"notes/{path.name}", checksum=sha(text))
        chunks = chunk_markdown(text)
        vecs = embedder.embed(chunks) if embedder else [None] * len(chunks)
        prev = None
        for i, (ch, vec) in enumerate(zip(chunks, vecs)):
            cid = f"{doc_id}#{i}"
            plan.add_node("Chunk", cid, text=ch, index=i, embedding=vec, checksum=sha(ch))
            plan.add_rel("FROM_DOCUMENT", ("Chunk", cid), ("Document", doc_id))
            if prev:
                plan.add_rel("NEXT_CHUNK", ("Chunk", prev), ("Chunk", cid))
            prev = cid
            mentions, new = extractor.extract(ch, catalog)
            for m in mentions:
                plan.add_rel("MENTIONS", ("Chunk", cid), (m.label, m.entity_id),
                             confidence=m.confidence, method=m.method)
            n_mentions += len(mentions)
            review += [{**nm, "chunk_id": cid} for nm in new]
            n_chunks += 1
    return UnstructuredResult(plan, review, {"documents": len(list(Path(notes_dir).glob('*.md'))),
                                             "chunks": n_chunks, "mentions": n_mentions,
                                             "proposed_misconceptions": len(review)})


def alias_match(alias: str, text_norm: str) -> bool:
    """Word aliases match on word boundaries; symbolic aliases ignore spacing."""
    a = alias.lower()
    if re.fullmatch(r"[a-z' .-]+", a):
        return re.search(r"(?<![a-z])" + re.escape(a) + r"(?![a-z])", text_norm) is not None
    return a.replace(" ", "") in text_norm.replace(" ", "")


def best_alias(concept_id: str, text_norm: str) -> int:
    """Length of the longest alias of the concept present in the text (0 = none)."""
    return max((len(a) for a in ALIASES.get(concept_id, []) if len(a) > 2 and alias_match(a, text_norm)),
               default=0)
