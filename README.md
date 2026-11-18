# Lagnever learning knowledge graph

A personalised curriculum knowledge graph for an AI maths tutor (CBSE, JEE). Agents propose the graph,
deterministic code builds it, and every student gets their own mastery map, so the tutor knows what each
learner needs **before it speaks**.

Built for [Lagnever](https://app.lagnever.ai), an AI tutor for Indian school students, after
DeepLearning.AI's *Agentic Knowledge Graph Construction* course. It plugs into the
[Lagnever voice tutor](https://github.com/BhimPrasadAdhikari/lagnever-voice-tutor).

![Architecture](docs/images/kg_1_architecture.png)

| Results on Neo4j | One student's personalised context |
| --- | --- |
| ![Lab results](docs/images/kg_2_lab_results.png) | ![Personalised](docs/images/kg_3_personalised.png) |

## How it works

```
 CSV curriculum + teaching notes
            │
            ▼
 ADK agents (authoring time)
   user intent ─► file suggestion ─► schema proposal ⇄ critic (loop)
            │   agents propose construction rules; a human approves
            ▼
 Rules executor + quality gates      fail closed: bad ids, cycles, orphans
            │
            ▼
 Idempotent MERGE into Neo4j         Chapter · Concept · Formula · Misconception
            │                        Question · Note · Exam · Student
            ▼
 Student model                       Bayesian Knowledge Tracing with forgetting,
            │                        grade-aware priors, tricky spots
            ▼
 Personaliser / GraphRAG             gaps, prerequisites, notes, learning path
            │
            ▼
 Tutor hook ─► voice tutor           before_turn(speech) · after_check(verdict)
```

- **Agents propose, code writes.** LLM agents design the schema and rules; only deterministic,
  validated code touches the database. Rebuilding changes nothing (idempotent).
- **Quality gates.** Prerequisite cycles, orphan concepts and broken references stop the build.
- **Speech to concept.** Spoken maths ("x squared minus five mod x") is normalised, then linked by
  embeddings plus aliases.
- **Student layer.** Mastery per concept, recurring slips (tricky spots) that clear after three right
  answers in a row, and a learning path that fixes gaps before new topics.

## Results (Neo4j 5.26 + OpenAI, 17 Nov 2026)

| Check | Result |
| --- | --- |
| ADK agents: intent, files, schema rules + critic | approved in 23 s |
| Graph built | 208 nodes · 488 relationships |
| Rebuild changes anything? | no (idempotent) |
| Prerequisite cycles / orphan concepts | 0 / 0 |
| Student read · write (p95) | 3.6 ms · 7.6 ms |
| Student speech → right concept (held-out) | 90% first pick |
| Right teaching note in top 2 | 14 / 14 |
| Bad recommendations (200 simulated students) | 0 in 1,000 checks |
| Unit tests | 22 / 22 pass |

Honest gap: in one run the agents' rules skipped `exams.csv`, so human sign-off on the rules stays.

## Quick start

Requires Python 3.10+.

**1. No services needed (in-memory store)**

```bash
git clone https://github.com/BhimPrasadAdhikari/lagnever-learning-knowledge-graph.git
cd lagnever-learning-knowledge-graph
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest -q tests                  # 22 tests
python -m lagnever_kg.build                # build into the in-memory store
python evals/run_evals.py                  # quality + latency report -> evals/results.json
uvicorn lagnever_kg.serve.api:app          # API on http://localhost:8000/docs
```

**2. With Neo4j and OpenAI**

```bash
cp .env.example .env                       # add your OpenAI key; the Neo4j values match docker compose
docker compose up -d                       # Neo4j 5.26 at http://localhost:7474

python -m lagnever_kg.build --backend neo4j --extractor llm --embedder openai
python run_in_lab.py                       # agents -> build -> Cypher checks -> latency -> evals
LAGNEVER_EMBEDDER=openai uvicorn lagnever_kg.serve.api:app
```

AuraDB works the same way: put its URI, user and password in `.env`.

**3. Step by step in Jupyter:** open [notebooks/KG_Walkthrough.ipynb](notebooks/KG_Walkthrough.ipynb).
Each cell sends one prompt to an agent or does one step, ending with a simulated student and the
learning coach agent.

## Configuration (`.env`)

| Variable | Required | What it is |
| --- | --- | --- |
| `NEO4J_URI` | for Neo4j | e.g. `neo4j://localhost:7687`; unset = in-memory store |
| `NEO4J_USERNAME` / `NEO4J_PASSWORD` | for Neo4j | Database login |
| `NEO4J_DATABASE` | no | Database name, default `neo4j` |
| `OPENAI_API_KEY` | for agents / openai embedder | Embeddings, grounded extraction, ADK agents |
| `LAGNEVER_EMBEDDER` | no | `local` (offline, default) or `openai` |
| `LAGNEVER_AGENT_MODEL` | no | Agent model, default `openai/gpt-4o` |
| `LAGNEVER_KG_TOKEN` | no | Bearer token for the API; empty = no auth |

## API

| Route | Purpose |
| --- | --- |
| `GET /v1/context?student_id=&q=` | Tutor context for a student turn: concept, mastery, tricky spots, notes |
| `POST /v1/attempt` | Record a checked step (right / wrong + misconception) |
| `GET /v1/path?student_id=&exam=` | Personalised learning path |
| `GET /v1/concepts/search?q=` | Link speech or text to concepts |
| `PUT /v1/students/{id}` · `DELETE /v1/students/{id}` | Create / update or forget a student |
| `POST /v1/admin/refresh` | Reload the curriculum snapshot |
| `GET /healthz` · `GET /readyz` | Liveness and readiness |

A `Dockerfile` is included for deployment (`uvicorn`, 4 workers, port 8080).

## Project layout

```
lagnever_kg/schema.py         labels, relationships, constraints, indexes
lagnever_kg/build.py          build entry point (python -m lagnever_kg.build)
lagnever_kg/construct/        rules executor, quality gates, unstructured import, ADK agents
lagnever_kg/store/            Neo4j store + in-memory twin with the same interface
lagnever_kg/serve/            student model, personaliser, API, voice-tutor hook
data/                         seed curriculum (CSV) + teaching notes (markdown)
evals/                        evaluation sets and runner
notebooks/                    step-by-step walkthrough
tests/                        offline tests (no keys needed)
docs/images/                  screenshots
```

## Using it with the voice tutor

`lagnever_kg.serve.tutor_hook.TutorKG` gives the tutor two calls per turn:

- `before_turn(speech)`: links the student's words to a concept and returns a short context block
  (mastery, the student's tricky spots, what to say, the teaching note) for the tutor's prompt.
- `after_check(concept_id, verdict, misconception_id)`: updates mastery after the sympy checker has
  judged the step, and records or clears tricky spots.

## Roadmap

- Physics and chemistry curricula
- Hindi and Hinglish concept aliases for Sarvam voices
- Teacher dashboards per class
- AuraDB in production inside Lagnever

## Credits

- [Agentic Knowledge Graph Construction](https://www.deeplearning.ai/) short course, DeepLearning.AI and Neo4j
- [Neo4j](https://neo4j.com), [Google ADK](https://google.github.io/adk-docs/)

## Related

- [lagnever-voice-tutor](https://github.com/BhimPrasadAdhikari/lagnever-voice-tutor): the real-time voice maths tutor that uses this graph through `tutor_hook`.

## License

[MIT](LICENSE)
