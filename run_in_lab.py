"""End-to-end run inside the course lab (real Neo4j + OpenAI), producing evals/lab_results.json.

  python run_in_lab.py            # everything
  python run_in_lab.py --skip-agents
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(os.environ.get("ENV_FILE", Path.home() / ".env"))
    load_dotenv()
except ImportError:
    pass

OUT = {}


def pct(xs, p):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))], 2)


def step(name):
    print(f"\n=== {name} ===", flush=True)


# ------------------------------------------------------------------ 1. agentic schema proposal (ADK)
async def run_agents():
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types

    from lagnever_kg.construct import agents as A
    from lagnever_kg.construct.rules import execute_rules, load_rules

    svc = InMemorySessionService()
    app, user = "lagnever_kg", "curriculum_lead"

    async def session(sid, state):
        s = svc.create_session(app_name=app, user_id=user, session_id=sid, state=state)
        return await s if asyncio.iscoroutine(s) else s

    async def talk(agent, sid, messages, state):
        await session(sid, state)
        runner = Runner(agent=agent, app_name=app, session_service=svc)
        transcript = []
        for m in messages:
            async for ev in runner.run_async(user_id=user, session_id=sid,
                                             new_message=types.Content(role="user", parts=[types.Part(text=m)])):
                if ev.content and ev.content.parts:
                    for p in ev.content.parts:
                        if getattr(p, "text", None):
                            transcript.append(f"{ev.author}: {p.text.strip()[:300]}")
                        if getattr(p, "function_call", None):
                            transcript.append(f"{ev.author} -> {p.function_call.name}()")
        s = svc.get_session(app_name=app, user_id=user, session_id=sid)
        s = await s if asyncio.iscoroutine(s) else s
        return s.state, transcript

    t0 = time.time()
    st, tr1 = await talk(A.user_intent_agent, "intent", [
        "I want a knowledge graph of the CBSE / JEE maths curriculum for our AI tutor: concepts, "
        "prerequisites, common misconceptions, formulas and practice questions, so the tutor can "
        "personalise lessons for each student.",
        "Yes, that's right. Approved."], {})
    goal = st.get("approved_user_goal")
    st, tr2 = await talk(A.file_suggestion_agent, "files", [
        "Which files should we use?", "Yes, use those. Approved."], {"approved_user_goal": goal})
    files = st.get("approved_files")
    st, tr3 = await talk(A.schema_refinement_loop, "schema", ["Propose the construction rules."],
                         {"approved_user_goal": goal, "approved_files": files})
    rules = st.get("approved_rules")
    res = {"seconds": round(time.time() - t0, 1), "approved_user_goal": goal, "approved_files": files,
           "critic_feedback": st.get("feedback"), "rules_approved": bool(rules),
           "transcript_tail": (tr1 + tr2 + tr3)[-25:]}
    if rules:
        Path(ROOT / "data" / "agent_rules.json").write_text(json.dumps(rules, indent=1))
        agent_plan = execute_rules(rules, ROOT / "data")
        ref_plan = execute_rules(load_rules(ROOT / "data" / "construction_rules.json"), ROOT / "data")
        res["agent_plan"] = agent_plan.summary()
        res["reference_plan"] = ref_plan.summary()
        res["identical_to_reference"] = agent_plan.fingerprint() == ref_plan.fingerprint()
    return res


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-agents", action="store_true")
    ap.add_argument("--extractor", default="llm")
    ap.add_argument("--embedder", default="openai")
    a = ap.parse_args()

    from lagnever_kg.build import run_build
    from lagnever_kg.store.neo4j_store import Neo4jStore

    store = Neo4jStore.from_env()
    step("neo4j")
    v = store._read("CALL dbms.components() YIELD name, versions, edition RETURN name, versions, edition")
    print(v)
    OUT["neo4j"] = v

    if not a.skip_agents:
        step("ADK agents: intent -> files -> schema proposal + critic loop")
        try:
            OUT["agents"] = asyncio.run(run_agents())
        except Exception as e:
            OUT["agents"] = {"error": repr(e)[:500]}
        print(json.dumps(OUT["agents"], indent=1)[:3000])

    step(f"build into Neo4j (extractor={a.extractor}, embedder={a.embedder})")
    OUT["build"] = run_build(store, extractor=a.extractor, embedder=a.embedder)
    counts = store._read("MATCH (n) RETURN labels(n)[0] AS label, count(*) AS n ORDER BY label")
    OUT["neo4j_counts"] = counts
    print(counts)

    step("idempotency: rebuild must not change counts")
    run_build(store, extractor="lexical", embedder=a.embedder, log=lambda *_: None)
    counts2 = store._read("MATCH (n) WHERE NOT n:Build RETURN labels(n)[0] AS label, count(*) AS n ORDER BY label")
    OUT["idempotent"] = [c for c in counts if c["label"] != "Build"] == counts2

    step("graph checks in Cypher")
    OUT["cypher_checks"] = {
        "prereq_cycles": store._read("MATCH p=(c:Concept)-[:REQUIRES*1..10]->(c) RETURN count(p) AS n")[0]["n"],
        "concepts_without_chapter": store._read(
            "MATCH (c:Concept) WHERE NOT (c)-[:PART_OF]->(:Chapter) RETURN count(c) AS n")[0]["n"],
        "longest_prereq_chain": store._read(
            "MATCH p=(c:Concept)-[:REQUIRES*]->(r:Concept) WHERE NOT (r)-[:REQUIRES]->() "
            "RETURN length(p) AS n ORDER BY n DESC LIMIT 1")[0]["n"],
        "vector_search_sample": store._read(
            "MATCH (c:Chunk) WITH c LIMIT 1 CALL db.index.vector.queryNodes('chunk_embedding', 3, c.embedding) "
            "YIELD node, score RETURN node.id AS id, round(score, 3) AS score"),
    }
    print(OUT["cypher_checks"])

    step("serving latency against Neo4j")
    from lagnever_kg.construct.unstructured import OpenAIEmbedder, LocalEmbedder
    from lagnever_kg.serve.personalize import Personalizer, StudentCache
    emb = OpenAIEmbedder() if a.embedder == "openai" else LocalEmbedder()
    t = time.time()
    P = Personalizer(store, embedder=emb)
    OUT["snapshot_load_seconds"] = round(time.time() - t, 2)
    rnd = random.Random(1)
    sids = [f"lab-sim-{i}" for i in range(50)]
    concepts = list(P.snap.concepts)
    for s in sids:
        store.upsert_student(s, {"grade": 12, "target_exam": "jee_main"})
    w, rd, ctx_cold, ctx_warm = [], [], [], []
    for i in range(300):
        s = rnd.choice(sids)
        t = time.perf_counter(); P.record_attempt(s, [rnd.choice(concepts)], rnd.random() < 0.6); w.append((time.perf_counter() - t) * 1000)
        t = time.perf_counter(); store.get_student(s); rd.append((time.perf_counter() - t) * 1000)
        P.cache.drop(s)
        t = time.perf_counter(); P.tutor_context(s, "c.quad.substitution"); ctx_cold.append((time.perf_counter() - t) * 1000)
        t = time.perf_counter(); P.tutor_context(s, "c.quad.substitution"); ctx_warm.append((time.perf_counter() - t) * 1000)
    OUT["neo4j_latency_ms"] = {
        "record_attempt_write": {"p50": pct(w, 50), "p95": pct(w, 95)},
        "student_read": {"p50": pct(rd, 50), "p95": pct(rd, 95)},
        "tutor_context_cold": {"p50": pct(ctx_cold, 50), "p95": pct(ctx_cold, 95)},
        "tutor_context_warm": {"p50": pct(ctx_warm, 50), "p95": pct(ctx_warm, 95)},
    }
    print(OUT["neo4j_latency_ms"])
    for s in sids:
        P.forget_student(s)

    step("concept linking with OpenAI embeddings + LLM pick from shortlist")
    from lagnever_kg.build import openai_complete
    pick = openai_complete("gpt-4o-mini")
    for name in ("concept_linking.jsonl", "concept_linking_holdout.jsonl"):
        items = [json.loads(l) for l in open(ROOT / "evals" / name) if l.strip()]
        r1 = r5 = llm = 0
        lat = []
        for it in items:
            c = P.find_concepts(it["q"], k=8)
            ids = [x["id"] for x in c]
            r1 += ids[0] == it["expect"]
            r5 += it["expect"] in ids[:5]
            t = time.perf_counter()
            ans = pick("Student said: " + it["q"] + "\nWhich concept is it about? Options:\n"
                       + "\n".join(f"{x['id']}: {x['name']}" for x in c)
                       + '\nReply JSON {"id": "<option id>"}')
            lat.append((time.perf_counter() - t) * 1000)
            try:
                llm += json.loads(ans).get("id") == it["expect"]
            except Exception:
                pass
        OUT.setdefault("concept_linking_lab", {})[name.split(".")[0]] = {
            "n": len(items), "embedding_top1": round(r1 / len(items), 3), "embedding_recall@5": round(r5 / len(items), 3),
            "llm_pick_from_8_top1": round(llm / len(items), 3), "llm_pick_p50_ms": pct(lat, 50)}
    print(OUT["concept_linking_lab"])

    step("offline evals against Neo4j")
    import subprocess
    subprocess.run([sys.executable, str(ROOT / "evals" / "run_evals.py"), "--backend", "neo4j",
                    "--embedder", a.embedder, "--extractor", a.extractor, "--n", "300",
                    "--out", str(ROOT / "evals" / "results_neo4j.json")], check=False)
    try:
        OUT["evals_neo4j"] = json.loads((ROOT / "evals" / "results_neo4j.json").read_text())
    except Exception as e:
        OUT["evals_neo4j"] = {"error": repr(e)}

    (ROOT / "evals" / "lab_results.json").write_text(json.dumps(OUT, indent=1, default=str))
    print("\nwrote evals/lab_results.json")


if __name__ == "__main__":
    main()
