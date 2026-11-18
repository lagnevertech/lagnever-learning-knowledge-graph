import random
import time

import pytest

from lagnever_kg.build import run_build
from lagnever_kg.construct.plan import Plan
from lagnever_kg.construct.rules import check_rules, execute_rules, load_rules
from lagnever_kg.construct.structured import build_structured_plan
from lagnever_kg.construct.unstructured import (LLMExtractor, LocalEmbedder, catalog_from_plan,
                                                chunk_markdown, grounded)
from lagnever_kg.construct.validate import find_cycle, validate
from lagnever_kg.serve import mastery as M
from lagnever_kg.serve.personalize import Personalizer
from lagnever_kg.store.memory import MemoryStore

DATA = "data"


@pytest.fixture(scope="module")
def built():
    store = MemoryStore()
    run_build(store, log=lambda *_: None)
    return store


@pytest.fixture()
def P(built):
    # fresh student state per test, shared curriculum
    built.students.clear()
    return Personalizer(built, embedder=LocalEmbedder())


# ---------------------------------------------------------------- construction
def test_rules_match_reference_builder():
    rules = load_rules(f"{DATA}/construction_rules.json")
    assert check_rules(rules, DATA) == []
    assert execute_rules(rules, DATA).fingerprint() == build_structured_plan(DATA).fingerprint()


def test_curriculum_passes_quality_gates():
    rep = validate(build_structured_plan(DATA))
    assert rep.ok, rep.errors
    assert rep.stats["Concept"] >= 70


def test_bad_rules_are_caught():
    rules = load_rules(f"{DATA}/construction_rules.json")
    rules[2] = {**rules[2], "props": {**rules[2]["props"], "colour": "name"}}
    rules.append({"kind": "rel", "file": "concepts.csv", "type": "REQUIRES",
                  "from": ["Concept", "concept_id"], "to": ["Chapter", "chapter_id"]})
    errs = check_rules(rules, DATA)
    assert any("colour" in e for e in errs) and any("REQUIRES must go" in e for e in errs)


def test_cycle_detection_blocks_write():
    p = build_structured_plan(DATA)
    p.add_rel("REQUIRES", ("Concept", "c.alg.linear_eq"), ("Concept", "c.quad.substitution"), strength=0.5)
    rep = validate(p)
    assert not rep.ok and any("cycle" in e for e in rep.errors)
    assert find_cycle({"a": {"b"}, "b": {"c"}, "c": {"a"}}) is not None
    assert find_cycle({"a": {"b"}, "b": {"c"}}) is None


def test_dangling_reference_blocks_write():
    p = build_structured_plan(DATA)
    p.add_rel("TESTS", ("Question", "q.abs.01"), ("Concept", "c.does.not.exist"))
    assert any("missing node" in e for e in validate(p).errors)


def test_build_is_idempotent():
    s = MemoryStore()
    run_build(s, log=lambda *_: None)
    n1, r1 = len(s.nodes), len(s.rels)
    run_build(s, log=lambda *_: None)
    assert (len(s.nodes), len(s.rels)) == (n1, r1)


def test_chunking_and_grounding():
    chunks = chunk_markdown(open(f"{DATA}/notes/modulus_and_substitution.md").read())
    assert 2 <= len(chunks) <= 5 and all(len(c.split()) <= 160 for c in chunks)
    assert grounded("Solving gives t = 2 or t = 3", chunks[0] + chunks[1])
    assert not grounded("the derivative of tan x is sec squared x", chunks[0])


def test_llm_extractor_rejects_hallucinations():
    cat = catalog_from_plan(build_structured_plan(DATA))
    chunk = "When a student meets |x| = 5 there are two points: 5 and -5. Most write only x = 5."
    fake = ('{"mentions": [{"id": "c.alg.abs_value", "evidence": "there are two points: 5 and -5", "confidence": 0.9},'
            '{"id": "c.made.up", "evidence": "two points", "confidence": 0.9},'
            '{"id": "c.int.parts", "evidence": "integrate by parts using ILATE", "confidence": 0.9}],'
            '"new_misconceptions": []}')
    ms, _ = LLMExtractor(lambda _: fake).extract(chunk, cat)
    assert [m.entity_id for m in ms] == ["c.alg.abs_value"]


# ---------------------------------------------------------------- student model
def test_bkt_moves_in_the_right_direction():
    p = 0.3
    assert M.bkt_update(p, True) > p
    assert M.bkt_update(p, False) < M.bkt_update(p, True)


def test_forgetting_decays_towards_prior():
    now = time.time()
    m = {"p": 0.95, "streak": 0, "last_seen": now - 60 * M.DAY}
    assert M.prior(3) < M.effective(m, 3, now) < 0.5
    m2 = {"p": 0.95, "streak": 5, "last_seen": now - 60 * M.DAY}
    assert M.effective(m2, 3, now) > M.effective(m, 3, now)   # longer streak, slower forgetting


def test_tricky_spot_lifecycle(P):
    P.record_attempt("s1", ["c.alg.abs_value"], False, "m.abs.single_root")
    assert P.student("s1").tricky["m.abs.single_root"]["status"] == "active"
    for _ in range(2):
        P.record_attempt("s1", ["c.alg.abs_value"], True)
    assert P.student("s1").tricky["m.abs.single_root"]["status"] == "active"
    r = P.record_attempt("s1", ["c.alg.abs_value"], True)
    assert P.student("s1").tricky["m.abs.single_root"]["status"] == "cleared"
    assert any("cleared" in e for e in r["events"])


def test_context_puts_personal_tricky_spot_first(P):
    P.record_attempt("s2", ["c.alg.abs_value"], False, "m.abs.single_root")
    ctx = P.tutor_context("s2", "c.quad.substitution")
    assert ctx["watch_for"][0]["id"] == "m.abs.single_root" and ctx["watch_for"][0]["personal"]
    assert ctx["practice_question"]["id"] in {"q.sub.01", "q.sub.04"}      # targets her slip
    assert any(g["id"] == "c.alg.abs_value" for g in ctx["prerequisite_gaps"])


def test_gaps_disappear_when_prerequisites_are_mastered(P):
    for _ in range(8):
        P.record_attempt("s3", ["c.alg.abs_value", "c.quad.equation", "c.alg.factorising",
                                "c.alg.linear_eq"], True)
    assert P.prerequisite_gaps("s3", "c.quad.substitution") == []


def test_learning_path_respects_prerequisites(P):
    rnd = random.Random(7)
    concepts = list(P.snap.concepts)
    for s in range(25):
        sid = f"r{s}"
        for _ in range(40):
            P.record_attempt(sid, [rnd.choice(concepts)], rnd.random() < 0.6)
        st = P.student(sid)
        for item in P.learning_path(sid, "jee_main", k=8):
            if item["kind"] == "learn":
                for req, _ in P.snap.requires.get(item["id"], []):
                    assert P._p(st, req) >= M.READY, (item, req)


def test_grade_filter(P):
    P.store.upsert_student("g11", {"grade": 11, "target_exam": "jee_main"})
    path = P.learning_path("g11", k=20)
    assert path and all(P.snap.concepts[i["id"]]["grade"] == 11 for i in path)


def test_fading_concept_comes_back_as_review(P):
    now = time.time()
    for _ in range(10):
        P.record_attempt("s4", ["c.alg.linear_eq"], True, now=now - 120 * M.DAY)
    path = P.learning_path("s4", "cbse", k=30, now=now)
    assert any(i["id"] == "c.alg.linear_eq" and i["kind"] == "review" for i in path)


def test_unknown_ids_are_ignored_safely(P):
    r = P.record_attempt("s5", ["c.nope"], False, "m.nope")
    assert r["mastery"] == {}
    with pytest.raises(KeyError):
        P.tutor_context("s5", "c.nope")


def test_right_to_erasure(P):
    P.record_attempt("s6", ["c.alg.abs_value"], True)
    P.forget_student("s6")
    assert P.student("s6").mastery == {}


def test_concept_linking_basic(P):
    top = P.find_concepts("how many real solutions does x squared minus five mod x plus six have", k=3)
    assert "c.quad.substitution" in [t["id"] for t in top]


def test_grade_aware_prior(P):
    P.store.upsert_student("g12", {"grade": 12})
    st = P.student("g12")
    assert P._p(st, "c.alg.abs_value") > 0.6        # class 11 concept: assumed taught
    assert P._p(st, "c.int.parts") < 0.3            # class 12, hard: not assumed


def test_struggling_concept_is_fixed_first(P):
    P.store.upsert_student("g12b", {"grade": 12, "target_exam": "jee_main"})
    P.record_attempt("g12b", ["c.alg.abs_value"], False, "m.abs.single_root")
    top = P.learning_path("g12b", k=3)[0]
    assert top["id"] == "c.alg.abs_value" and top["kind"] == "fix"


def test_retrieval_prefers_chunk_with_personal_misconception(P):
    P.record_attempt("s7", ["c.alg.abs_value"], False, "m.abs.single_root")
    ctx = P.tutor_context("s7", "c.alg.abs_value", "so x is plus or minus two")
    assert ctx["notes"][0]["id"].startswith("doc.modulus_and_substitution")
