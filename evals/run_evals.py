"""Quality + latency evaluation.

  python evals/run_evals.py                      # in-memory store, local embedder, lexical extractor
  python evals/run_evals.py --backend neo4j --embedder openai   # inside the lab / staging
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lagnever_kg.build import run_build                      # noqa: E402
from lagnever_kg.construct.unstructured import LocalEmbedder  # noqa: E402
from lagnever_kg.serve.personalize import Personalizer        # noqa: E402


def jl(name):
    return [json.loads(l) for l in open(ROOT / "evals" / name) if l.strip()]


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def timeit(fn, n):
    out = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t) * 1000)
    return {"p50_ms": round(pct(out, 50), 3), "p95_ms": round(pct(out, 95), 3),
            "p99_ms": round(pct(out, 99), 3), "n": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="memory", choices=["memory", "neo4j"])
    ap.add_argument("--embedder", default="local", choices=["local", "openai"])
    ap.add_argument("--extractor", default="lexical", choices=["lexical", "llm"])
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", default=str(ROOT / "evals" / "results.json"))
    a = ap.parse_args()

    if a.backend == "neo4j":
        from lagnever_kg.store.neo4j_store import Neo4jStore
        store = Neo4jStore.from_env()
    else:
        from lagnever_kg.store.memory import MemoryStore
        store = MemoryStore()
    if a.embedder == "openai":
        from lagnever_kg.construct.unstructured import OpenAIEmbedder
        emb = OpenAIEmbedder()
    else:
        emb = LocalEmbedder()

    t = time.time()
    build = run_build(store, extractor=a.extractor, embedder=a.embedder, log=lambda *_: None)
    build_s = time.time() - t
    P = Personalizer(store, embedder=emb)
    res = {"backend": a.backend, "embedder": a.embedder, "extractor": a.extractor,
           "build_seconds": round(build_s, 2), "graph": P.snap.stats()}

    # 1. extraction quality vs hand-labelled gold (concepts + misconceptions per document)
    gold = json.load(open(ROOT / "evals" / "extraction_gold.json"))
    found = defaultdict(set)
    for cid, ments in P.snap.chunk_mentions.items():
        doc = cid.split("#")[0]
        for eid, _ in ments:
            if eid.startswith(("c.", "m.")):
                found[doc].add(eid)
    tp = sum(len(found[d] & set(g)) for d, g in gold.items())
    fp = sum(len(found[d] - set(g)) for d, g in gold.items())
    fn = sum(len(set(g) - found[d]) for d, g in gold.items())
    prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
    res["extraction"] = {"precision": round(prec, 3), "recall": round(rec, 3),
                         "f1": round(2 * prec * rec / max(1e-9, prec + rec), 3),
                         "false_positives": sorted(e for d in gold for e in found[d] - set(gold[d])),
                         "misses": sorted(e for d, g in gold.items() for e in set(g) - found[d])}

    # 2. concept linking (student utterance -> concept). The dev set was used while
    #    writing aliases; the holdout set was written afterwards and never tuned on.
    res["concept_linking"] = {}
    for name in ("concept_linking.jsonl", "concept_linking_holdout.jsonl"):
        items = jl(name)
        ranked = [[m["id"] for m in P.find_concepts(it["q"], k=10)] for it in items]
        res["concept_linking"][name.split(".")[0]] = {
            "n": len(items),
            **{f"recall@{k}": round(sum(it["expect"] in r[:k] for it, r in zip(items, ranked)) / len(items), 3)
               for k in (1, 3, 5, 10)},
            "top1_failures": [{"q": it["q"], "expect": it["expect"], "got": r[:3]}
                              for it, r in zip(items, ranked) if r[0] != it["expect"]]}

    # 3. GraphRAG retrieval (is the right teaching note in the top 2?)
    items = jl("retrieval.jsonl")
    hit_graph = hit_vec = 0
    for it in items:
        g = [c["id"].split("#")[0] for c in P.retrieve(it["concept"], it["q"], k=2)]
        v = [cid.split("#")[0] for cid, _ in P.snap.vector_search(emb.embed([it["q"]])[0], k=2)]
        hit_graph += it["expect_doc"] in g
        hit_vec += it["expect_doc"] in v
    res["retrieval"] = {"n": len(items), "graph_rag_hit@2": round(hit_graph / len(items), 3),
                        "vector_only_hit@2": round(hit_vec / len(items), 3)}

    # 4. personalisation behaviour on simulated students
    rnd = random.Random(42)
    concepts = list(P.snap.concepts)
    violations = checked = 0
    for s in range(200):
        sid = f"sim{s}"
        skill = rnd.random()
        for _ in range(60):
            c = rnd.choice(concepts)
            P.record_attempt(sid, [c], rnd.random() < 0.3 + 0.6 * skill)
        st = P.student(sid)
        for item in P.learning_path(sid, "jee_main", k=5):
            checked += 1
            if item["kind"] == "learn" and any(P._p(st, r) < 0.7 for r, _ in P.snap.requires.get(item["id"], [])):
                violations += 1
    res["personalisation"] = {"simulated_students": 200, "recommendations_checked": checked,
                              "prerequisite_violations": violations}

    # 5. latency (warm cache = the live-turn case; cold = first request for a student)
    sids = [f"sim{i}" for i in range(200)]
    queries = [it["q"] for it in jl("concept_linking.jsonl")]
    lat = {
        "tutor_context_warm": timeit(lambda: P.tutor_context(rnd.choice(sids), "c.quad.substitution"), a.n),
        "tutor_context_with_query": timeit(lambda: P.tutor_context(rnd.choice(sids), "c.lim.trig_standard",
                                                                   rnd.choice(queries)), a.n // 2),
        "record_attempt": timeit(lambda: P.record_attempt(rnd.choice(sids), [rnd.choice(concepts)],
                                                          rnd.random() < 0.6), a.n),
        "learning_path": timeit(lambda: P.learning_path(rnd.choice(sids), "jee_main"), a.n // 2),
        "find_concepts": timeit(lambda: P.find_concepts(rnd.choice(queries)), a.n // 2),
    }

    def cold():
        P.cache.drop(sid := rnd.choice(sids))
        P.tutor_context(sid, "c.quad.substitution")
    lat["tutor_context_cold"] = timeit(cold, a.n // 2)
    res["latency"] = lat

    for sid in sids:                      # leave no simulated students behind
        P.forget_student(sid)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items()}, indent=2))


if __name__ == "__main__":
    main()
