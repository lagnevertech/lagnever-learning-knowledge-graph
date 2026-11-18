"""Agentic construction, following the course's multi-agent design (Google ADK).

  user_intent_agent      -> agrees the kind of graph and its purpose with the curriculum lead
  file_suggestion_agent  -> picks which files in the import folder belong in this graph
  schema_proposal_loop   -> proposer drafts construction rules, critic validates them
                            (static rule checks + dry-run build + quality gates) and
                            loops until valid or the iteration budget is used
  learning_coach_agent   -> serving-side agent: tools over the personalised graph

The agents only ever produce *proposals* (state keys). The deterministic
executor in rules.py builds the graph from approved rules, so a model mistake
cannot corrupt production data.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

from google.adk.agents import Agent, LoopAgent
from google.adk.tools import ToolContext

from .. import schema
from .rules import check_rules, execute_rules
from .validate import validate

DATA_DIR = Path(os.environ.get("LAGNEVER_IMPORT_DIR", Path(__file__).resolve().parents[2] / "data"))


def _model():
    name = os.environ.get("LAGNEVER_AGENT_MODEL", "openai/gpt-4o")
    if name.startswith("gemini"):
        return name
    from google.adk.models.lite_llm import LiteLlm
    return LiteLlm(model=name)


# ------------------------------------------------------------------ intent
def set_perceived_user_goal(kind_of_graph: str, graph_description: str, tool_context: ToolContext) -> dict:
    """Record the agreed kind of graph and a one-paragraph description of what it is for."""
    tool_context.state["perceived_user_goal"] = {"kind_of_graph": kind_of_graph,
                                                 "graph_description": graph_description}
    return {"status": "success"}


def approve_perceived_user_goal(tool_context: ToolContext) -> dict:
    """Call only after the user has explicitly approved the perceived goal."""
    g = tool_context.state.get("perceived_user_goal")
    if not g:
        return {"status": "error", "error_message": "set_perceived_user_goal first"}
    tool_context.state["approved_user_goal"] = g
    return {"status": "success", "approved_user_goal": g}


user_intent_agent = Agent(
    name="user_intent_agent_v1",
    model=_model(),
    description="Agrees with the user what kind of knowledge graph to build and why.",
    instruction="""You help Lagnever's curriculum team design a knowledge graph for an AI tutor
used by Indian school students (CBSE, JEE). Find out the kind of graph (2-3 words) and a short
description of its purpose. Propose them with set_perceived_user_goal, ask the user to confirm,
and call approve_perceived_user_goal only after explicit approval.""",
    tools=[set_perceived_user_goal, approve_perceived_user_goal],
)


# ------------------------------------------------------------------ files
def list_import_files(tool_context: ToolContext) -> dict:
    """List the files available in the import folder."""
    files = sorted(str(p.relative_to(DATA_DIR)) for p in DATA_DIR.rglob("*")
                   if p.is_file() and p.suffix in (".csv", ".md"))
    tool_context.state["all_available_files"] = files
    return {"status": "success", "files": files}


def sample_file(file_path: str, tool_context: ToolContext) -> dict:
    """Return the first lines of a file in the import folder."""
    p = (DATA_DIR / file_path).resolve()
    if DATA_DIR.resolve() not in p.parents or not p.exists():
        return {"status": "error", "error_message": "file not in import folder"}
    with open(p, encoding="utf-8") as f:
        return {"status": "success", "content": "".join(f.readlines()[:12])}


def set_suggested_files(files: list[str], tool_context: ToolContext) -> dict:
    """Record the files you suggest using for the approved goal."""
    tool_context.state["suggested_files"] = files
    return {"status": "success"}


def approve_suggested_files(tool_context: ToolContext) -> dict:
    """Call only after the user approves the suggested files."""
    files = tool_context.state.get("suggested_files")
    if not files:
        return {"status": "error", "error_message": "set_suggested_files first"}
    tool_context.state["approved_files"] = files
    return {"status": "success", "approved_files": files}


file_suggestion_agent = Agent(
    name="file_suggestion_agent_v1",
    model=_model(),
    description="Suggests which import files are relevant to the approved goal.",
    instruction="""The approved goal is: {approved_user_goal}
List the import files, sample the ones that look relevant, and suggest the files that should
build this graph (structured CSVs for the curriculum, markdown notes for the lexical layer).
Explain each choice briefly, record them with set_suggested_files, and call
approve_suggested_files only after the user agrees.""",
    tools=[list_import_files, sample_file, set_suggested_files, approve_suggested_files],
)


# ------------------------------------------------------------------ schema proposal + critic
def get_schema(tool_context: ToolContext) -> dict:
    """The target schema (labels, keys, properties, relationship types)."""
    return {"status": "success", "schema": schema.describe()}


def propose_node_rule(file: str, label: str, key_column: str, property_columns: dict,
                      tool_context: ToolContext) -> dict:
    """Propose that each row of `file` becomes a `label` node keyed by `key_column`.
    property_columns maps graph property -> CSV column."""
    rules = tool_context.state.get("proposed_rules", [])
    rules = [r for r in rules if not (r["kind"] == "node" and r["label"] == label)]
    rules.append({"kind": "node", "file": file, "label": label, "key": key_column,
                  "props": property_columns})
    tool_context.state["proposed_rules"] = rules
    return {"status": "success", "rules": len(rules)}


def propose_relationship_rule(file: str, rel_type: str, from_label: str, from_column: str,
                              to_label: str, to_column: str, property_columns: dict,
                              split_on: str, tool_context: ToolContext) -> dict:
    """Propose that each row of `file` creates (from_label)-[rel_type]->(to_label).
    Use split_on=';' when a column holds several ids, otherwise ''."""
    rules = tool_context.state.get("proposed_rules", [])
    rule = {"kind": "rel", "file": file, "type": rel_type, "from": [from_label, from_column],
            "to": [to_label, to_column], "props": property_columns}
    if split_on:
        rule["split"] = split_on
    rules = [r for r in rules if r != rule]
    rules.append(rule)
    tool_context.state["proposed_rules"] = rules
    return {"status": "success", "rules": len(rules)}


def remove_rule(index: int, tool_context: ToolContext) -> dict:
    """Remove a proposed rule by its index."""
    rules = tool_context.state.get("proposed_rules", [])
    if 0 <= index < len(rules):
        rules.pop(index)
    tool_context.state["proposed_rules"] = rules
    return {"status": "success", "rules": rules}


def check_construction_rules(tool_context: ToolContext) -> dict:
    """Critic tool: static checks, then a dry-run build and the production quality gates."""
    rules = tool_context.state.get("proposed_rules", [])
    errs = check_rules(rules, DATA_DIR)
    if not errs:
        try:
            plan = execute_rules(rules, DATA_DIR)
            rep = validate(plan)
            errs = rep.errors
            stats = rep.stats
        except Exception as e:      # malformed rule that slipped past static checks
            errs, stats = [f"dry run failed: {e}"], {}
    else:
        stats = {}
    feedback = "valid" if not errs else "retry: " + "; ".join(errs[:15])
    tool_context.state["feedback"] = feedback
    if not errs:
        tool_context.state["approved_rules"] = rules
        tool_context.actions.escalate = True        # ends the LoopAgent
    return {"status": "success", "feedback": feedback, "dry_run_stats": stats}


schema_proposal_agent = Agent(
    name="schema_proposal_agent_v1",
    model=_model(),
    description="Drafts construction rules that map the approved files onto the schema.",
    instruction="""Goal: {approved_user_goal}
Approved files: {approved_files}
Critic feedback from the previous round (if any): {feedback?}

Read the schema with get_schema and sample each approved CSV. For every node label that the
files support, call propose_node_rule; then call propose_relationship_rule for every
relationship (prerequisites, chapter membership, misconceptions, formulas, questions).
Map only columns that exist. Fix every point in the critic feedback.""",
    tools=[get_schema, sample_file, propose_node_rule, propose_relationship_rule, remove_rule],
)

schema_critic_agent = Agent(
    name="schema_critic_agent_v1",
    model=_model(),
    description="Validates proposed rules with a dry-run build and quality gates.",
    instruction="""Call check_construction_rules exactly once and report its feedback verbatim.
Do not propose rules yourself.""",
    tools=[check_construction_rules],
)

schema_refinement_loop = LoopAgent(
    name="schema_refinement_loop",
    sub_agents=[schema_proposal_agent, schema_critic_agent],
    max_iterations=4,
)


# ------------------------------------------------------------------ serving agent
def make_learning_coach(personalizer) -> Agent:
    """Agent the voice tutor can delegate to for personalised planning (not on the hot path)."""

    def get_tutor_context(student_id: str, concept_id: str, question_text: str) -> dict:
        """Mastery, prerequisite gaps, misconceptions to watch for, formulas, notes and a
        practice question for this student and concept."""
        return personalizer.tutor_context(student_id, concept_id, question_text or None)

    def get_learning_path(student_id: str, exam: str) -> dict:
        """Next concepts to learn or review, ranked for the student's exam (jee_main or cbse)."""
        return {"path": personalizer.learning_path(student_id, exam or None)}

    def find_concept(text: str) -> dict:
        """Find the curriculum concept ids that best match a question or topic."""
        return {"matches": personalizer.find_concepts(text)}

    return Agent(
        name="learning_coach_v1",
        model=_model(),
        description="Plans what a Lagnever student should learn next and why.",
        instruction="""You plan study for one student using only the tool results.
Explain choices in terms of mastery, prerequisite gaps and the student's own tricky spots.
Never invent concepts or mastery numbers.""",
        tools=[get_tutor_context, get_learning_path, find_concept],
    )
