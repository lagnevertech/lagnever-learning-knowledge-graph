"""HTTP API used by the Lagnever tutor backend (and the voice tutor's /query handler).

  uvicorn lagnever_kg.serve.api:app --workers 4

Env: NEO4J_URI / NEO4J_USERNAME / NEO4J_PASSWORD (omit for the in-memory dev store),
     LAGNEVER_KG_TOKEN (service bearer token), LAGNEVER_EMBEDDER=openai|local
"""
from __future__ import annotations

import logging
import os
import threading
import time

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from ..construct.unstructured import LocalEmbedder
from .personalize import Personalizer

log = logging.getLogger("lagnever_kg")


def _make_personalizer() -> Personalizer:
    emb = None
    if os.environ.get("LAGNEVER_EMBEDDER", "local") == "openai":
        from ..construct.unstructured import OpenAIEmbedder
        emb = OpenAIEmbedder()
    else:
        emb = LocalEmbedder()
    if os.environ.get("NEO4J_URI"):
        from ..store.neo4j_store import Neo4jStore
        store = Neo4jStore.from_env()
    else:
        from ..build import run_build
        from ..store.memory import MemoryStore
        store = MemoryStore()
        run_build(store, log=lambda *_: None)
    return Personalizer(store, embedder=emb)


app = FastAPI(title="Lagnever learning graph", version="1.0")
_P: Personalizer | None = None
_lock = threading.Lock()


def P() -> Personalizer:
    global _P
    if _P is None:
        with _lock:
            if _P is None:
                _P = _make_personalizer()
    return _P


def auth(authorization: str = Header(default="")):
    token = os.environ.get("LAGNEVER_KG_TOKEN")
    if token and authorization != f"Bearer {token}":
        raise HTTPException(401, "invalid token")


@app.middleware("http")
async def timing(request: Request, call_next):
    t = time.perf_counter()
    resp = await call_next(request)
    ms = (time.perf_counter() - t) * 1000
    resp.headers["Server-Timing"] = f"app;dur={ms:.1f}"
    log.info("%s %s %d %.1fms", request.method, request.url.path, resp.status_code, ms)
    return resp


class Attempt(BaseModel):
    student_id: str
    concept_ids: list[str] = Field(min_length=1, max_length=5)
    correct: bool
    misconception_id: str | None = None


class Profile(BaseModel):
    grade: int | None = Field(default=None, ge=6, le=12)
    board: str | None = None
    target_exam: str | None = None
    language: str | None = None


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/readyz")
def readyz():
    p = P()
    if not p.store.ping():
        raise HTTPException(503, "graph store unreachable")
    return {"ok": True, "graph_version": p.snap.version, **p.snap.stats()}


@app.get("/v1/context", dependencies=[Depends(auth)])
def context(student_id: str, concept_id: str | None = None, q: str | None = None):
    p = P()
    if concept_id is None:
        if not q:
            raise HTTPException(422, "give concept_id or q")
        concept_id = p.find_concepts(q, k=1)[0]["id"]
    try:
        return p.tutor_context(student_id, concept_id, q)
    except KeyError as e:
        raise HTTPException(404, str(e))


@app.post("/v1/attempt", dependencies=[Depends(auth)])
def attempt(a: Attempt):
    return P().record_attempt(a.student_id, a.concept_ids, a.correct, a.misconception_id)


@app.get("/v1/path", dependencies=[Depends(auth)])
def path(student_id: str, exam: str | None = None, k: int = 5):
    return {"path": P().learning_path(student_id, exam, k=min(k, 20))}


@app.get("/v1/concepts/search", dependencies=[Depends(auth)])
def search(q: str, k: int = 3):
    return {"matches": P().find_concepts(q, k=min(k, 10))}


@app.put("/v1/students/{student_id}", dependencies=[Depends(auth)])
def put_student(student_id: str, profile: Profile):
    p = P()
    p.store.upsert_student(student_id, profile.model_dump(exclude_none=True))
    p.cache.drop(student_id)
    return {"ok": True}


@app.delete("/v1/students/{student_id}", dependencies=[Depends(auth)])
def delete_student(student_id: str):
    P().forget_student(student_id)
    return {"ok": True}


@app.post("/v1/admin/refresh", dependencies=[Depends(auth)])
def refresh():
    changed = P().refresh_if_new_build()
    return {"reloaded": changed, "graph_version": P().snap.version}
