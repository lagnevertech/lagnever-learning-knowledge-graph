"""Build and publish a new version of the Lagnever learning graph.

  python -m lagnever_kg.build --backend memory --extractor lexical   # offline
  python -m lagnever_kg.build --backend neo4j  --extractor llm       # production

Steps: structured plan -> validate -> unstructured plan (chunks, embeddings,
grounded mentions) -> validate the union -> write (idempotent MERGE) ->
record a Build node. Fails closed: nothing is written if validation fails.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import schema
from .construct.plan import Plan
from .construct.rules import check_rules, execute_rules, load_rules
from .construct.unstructured import (LexicalExtractor, LLMExtractor, LocalEmbedder, OpenAIEmbedder,
                                     build_unstructured_plan, catalog_from_plan)
from .construct.validate import validate

ROOT = Path(__file__).resolve().parent.parent


def openai_complete(model: str = "gpt-4o-mini"):
    from openai import OpenAI
    client = OpenAI()

    def complete(prompt: str) -> str:
        r = client.chat.completions.create(model=model, temperature=0,
                                           response_format={"type": "json_object"},
                                           messages=[{"role": "user", "content": prompt}])
        return r.choices[0].message.content
    return complete


def run_build(store, data_dir=ROOT / "data", extractor="lexical", embedder="local", log=print) -> dict:
    t0 = time.time()
    rules = load_rules(Path(data_dir) / "construction_rules.json")
    rule_errors = check_rules(rules, data_dir)
    if rule_errors:
        raise SystemExit("construction rules invalid: " + "; ".join(rule_errors))
    structured = execute_rules(rules, data_dir)
    rep = validate(structured)
    log(f"[1/4] structured plan: {structured.summary()}")
    log("      " + str(rep).replace("\n", "\n      "))
    if not rep.ok:
        raise SystemExit("structured validation failed; nothing written")

    catalog = catalog_from_plan(structured)
    ex = LLMExtractor(openai_complete()) if extractor == "llm" else LexicalExtractor()
    emb = OpenAIEmbedder() if embedder == "openai" else LocalEmbedder()
    un = build_unstructured_plan(Path(data_dir) / "notes", catalog, ex, emb)
    log(f"[2/4] unstructured: {un.stats}")

    full = Plan(source="full").extend(structured).extend(un.plan)
    rep2 = validate(full)
    log("[3/4] " + str(rep2).replace("\n", "\n      "))
    if not rep2.ok:
        raise SystemExit("full validation failed; nothing written")

    store.ensure_schema()
    build = {"id": f"build-{time.strftime('%Y%m%d-%H%M%S')}-{full.fingerprint()[:6]}",
             "schema_version": schema.SCHEMA_VERSION, "fingerprint": full.fingerprint(),
             "built_at": time.time(), "status": "published",
             "stats": json.dumps({**rep2.stats, **un.stats, "extractor": extractor, "embedder": embedder})}
    res = store.write_plan(full, build)
    review_path = ROOT / "review_queue.json"
    review_path.write_text(json.dumps(un.review_queue, indent=2))
    log(f"[4/4] written: {res}  build={build['id']}  in {time.time() - t0:.1f}s")
    log(f"      {len(un.review_queue)} proposed misconceptions waiting for review in {review_path.name}")
    return {"build": build, "write": res, "validation": rep2.stats, "unstructured": un.stats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["memory", "neo4j"], default="memory")
    ap.add_argument("--extractor", choices=["lexical", "llm"], default="lexical")
    ap.add_argument("--embedder", choices=["local", "openai"], default="local")
    a = ap.parse_args()
    if a.backend == "neo4j":
        from .store.neo4j_store import Neo4jStore
        store = Neo4jStore.from_env()
    else:
        from .store.memory import MemoryStore
        store = MemoryStore()
    run_build(store, extractor=a.extractor, embedder=a.embedder)


if __name__ == "__main__":
    main()
