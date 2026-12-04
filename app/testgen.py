"""Test-case generator agent (LangGraph).

Turns requirement documents into reviewable test cases:

    load_context -> extract_requirements -> generate_tests -> validate --(gaps)--> generate_tests
                                                                     \--> human_review --(feedback)--> generate_tests
                                                                                       \--> finalize

Guardrails:
- Grounding: every requirement must cite a passage from the selected documents; others are dropped.
- Validation: test cases must reference a known requirement and have steps and an expected result.
- Coverage: requirements left without tests are retried a bounded number of times.
- Human in the loop: the graph pauses for review; only test cases a person approves can be exported.
- Token management: the context sent to the LLM is capped, and test cases are generated in small batches.
"""

import csv
import io
import json
import logging
import sqlite3
import uuid
from typing import Any, Literal, TypedDict

from langchain_chroma import Chroma
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from app.config import Settings
from app.rag import retrieve

logger = logging.getLogger(__name__)


# ---------------- Structured outputs (what the LLM must return) ----------------


class ExtractedRequirement(BaseModel):
    text: str = Field(description="One clear, testable requirement statement.")
    passage: int = Field(description="Number of the context passage this requirement comes from.")


class RequirementList(BaseModel):
    requirements: list[ExtractedRequirement]


class DraftTestCase(BaseModel):
    requirement_id: str = Field(description="ID of the requirement this test verifies, e.g. REQ-1.")
    title: str
    type: Literal["positive", "negative", "edge"]
    priority: Literal["high", "medium", "low"]
    preconditions: list[str] = Field(default_factory=list)
    steps: list[str]
    expected_result: str


class TestCaseBatch(BaseModel):
    test_cases: list[DraftTestCase]


# ---------------- Prompts ----------------

EXTRACT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a QA analyst. Extract the testable requirements from the numbered context passages.\n"
            "Rules:\n"
            "- Use ONLY the passages. Do not invent features, limits or behaviour.\n"
            "- Write each requirement as one clear, testable statement.\n"
            "- Set `passage` to the number of the passage it comes from.\n"
            "- Return at most {max_requirements} requirements, most important first.\n"
            "- If the passages contain no testable requirements, return an empty list.\n"
            "{focus}{format_instructions}",
        ),
        ("human", "Context passages:\n\n{context}"),
    ]
)

GENERATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a senior QA engineer. Write test cases for each requirement below.\n"
            "Rules:\n"
            "- Write 1 to {max_tests} test cases per requirement: a positive case, plus negative and edge "
            "cases where the requirement implies them.\n"
            "- Set `requirement_id` to the exact ID given below (e.g. REQ-1). The source text may print its own "
            "IDs or mention other requirements; ignore those and write tests ONLY for the requirements listed.\n"
            "- Steps must be concrete actions; the expected result must be observable.\n"
            "- Test only what the requirement and its source text say. Do not invent features.\n"
            "{feedback}{format_instructions}",
        ),
        ("human", "Requirements:\n\n{requirements}"),
    ]
)


def structured(prompt: ChatPromptTemplate, llm: BaseChatModel, schema: type[BaseModel]) -> Runnable:
    """prompt -> llm -> validated `schema` instance.

    Uses the provider's native structured output (tool/function calling) when the model supports it,
    otherwise asks for JSON and validates it against the same Pydantic schema.
    """
    try:
        native = llm.with_structured_output(schema, method="function_calling")
    except (NotImplementedError, ValueError):
        parser = PydanticOutputParser(pydantic_object=schema)
        prompt = prompt.partial(format_instructions="\n" + parser.get_format_instructions())
        return (prompt | llm | parser).with_retry(stop_after_attempt=2)
    return (prompt.partial(format_instructions="") | native).with_retry(stop_after_attempt=2)


def build_checkpointer(settings: Settings) -> SqliteSaver:
    """Store agent runs in SQLite, so a review waiting for a person survives API restarts."""
    settings.agent_runs_path.parent.mkdir(parents=True, exist_ok=True)
    # FastAPI runs sync routes in a thread pool; SqliteSaver serialises access with its own lock.
    return SqliteSaver(sqlite3.connect(settings.agent_runs_path, check_same_thread=False))


def estimate_tokens(text: str) -> int:
    # ~4 characters per token for English text; close enough for budgeting without a tokenizer download.
    return len(text) // 4 + 1


# ---------------- Graph state ----------------


class AgentState(TypedDict, total=False):
    doc_ids: list[str]
    focus: str | None
    status: Literal["drafting", "awaiting_review", "approved", "failed"]
    passages: list[dict]
    requirements: list[dict]
    test_cases: list[dict]
    pending_requirements: list[str]  # requirement IDs that still need test cases
    revision_targets: list[str]  # requirements whose tests the reviewer rejected with feedback
    feedback: str | None
    attempts: int
    revisions: int
    next_test_number: int
    issues: list[str]
    context_truncated: bool


class TestCaseAgent:
    def __init__(self, llm: BaseChatModel, store: Chroma, settings: Settings, checkpointer=None):
        self.store = store
        self.settings = settings
        self._extract = structured(EXTRACT_PROMPT, llm, RequirementList)
        self._generate = structured(GENERATE_PROMPT, llm, TestCaseBatch)
        self.graph = self._build_graph().compile(checkpointer=checkpointer or InMemorySaver())

    # ---------- nodes ----------

    def _load_context(self, state: AgentState) -> dict:
        doc_ids, focus = state["doc_ids"], state.get("focus")
        if focus:
            docs = retrieve(
                self.store, focus, k=self.settings.testgen_focus_k,
                fetch_k=self.settings.testgen_focus_k * 2, use_mmr=False, doc_ids=doc_ids,
            )
            items = [(d.page_content, d.metadata) for d in docs]
        else:
            got = self.store.get(where={"doc_id": {"$in": doc_ids}}, include=["documents", "metadatas"])
            items = list(zip(got["documents"], got["metadatas"]))

        # Read documents in order, so requirements come out in the order they are written.
        order = {doc_id: i for i, doc_id in enumerate(doc_ids)}
        items.sort(key=lambda item: (order.get(item[1]["doc_id"], 0), item[1]["page"], item[1].get("chunk", 0)))

        passages, used, truncated = [], 0, False
        for text, meta in items:
            cost = estimate_tokens(text)
            if used + cost > self.settings.testgen_max_context_tokens:
                truncated = True
                break
            used += cost
            passages.append(
                {"index": len(passages) + 1, "doc_id": meta["doc_id"], "filename": meta["source"],
                 "page": meta["page"], "text": text}
            )

        issues = list(state.get("issues", []))
        if truncated:
            issues.append(
                f"Documents exceed the {self.settings.testgen_max_context_tokens}-token context budget; "
                f"used the first {len(passages)} passages. Add a focus to target a section."
            )
        if not passages:
            issues.append("No indexed text found in the selected documents.")
            return {"passages": [], "status": "failed", "issues": issues}
        return {"passages": passages, "context_truncated": truncated, "issues": issues}

    def _extract_requirements(self, state: AgentState) -> dict:
        passages = state["passages"]
        context = "\n\n".join(
            f"[{p['index']}] (source: {p['filename']}, page {p['page']})\n{p['text']}" for p in passages
        )
        focus = f"- Only extract requirements related to: {state['focus']}\n" if state.get("focus") else ""
        # A model that skips the tool call returns None; treat that as "nothing found".
        result: RequirementList = self._extract.invoke(
            {"context": context, "focus": focus, "max_requirements": self.settings.testgen_max_requirements}
        ) or RequirementList(requirements=[])

        by_index = {p["index"]: p for p in passages}
        requirements, issues = [], list(state.get("issues", []))
        for item in result.requirements:
            source = by_index.get(item.passage)
            text = item.text.strip()
            if not source or not text:
                # Grounding guardrail: a requirement that cites no real passage may be invented.
                issues.append(f"Dropped an ungrounded requirement: {text[:80]!r}")
                continue
            if len(requirements) == self.settings.testgen_max_requirements:
                issues.append(f"Kept the first {len(requirements)} requirements (limit reached).")
                break
            requirements.append(
                {"id": f"REQ-{len(requirements) + 1}", "text": text, "doc_id": source["doc_id"],
                 "filename": source["filename"], "page": source["page"], "source_text": source["text"]}
            )

        if not requirements:
            issues.append("No testable requirements were found in the selected documents.")
            return {"requirements": [], "status": "failed", "issues": issues}
        return {
            "requirements": requirements,
            "pending_requirements": [r["id"] for r in requirements],
            "test_cases": [],
            "attempts": 0,
            "revisions": 0,
            "next_test_number": 1,
            "issues": issues,
        }

    def _generate_tests(self, state: AgentState) -> dict:
        wanted = set(state["pending_requirements"])
        targets = [r for r in state["requirements"] if r["id"] in wanted]
        feedback = (
            f"- Reviewer feedback on the previous draft, which you must address: {state['feedback']}\n"
            if state.get("feedback") else ""
        )

        drafts: list[DraftTestCase] = []
        # Small batches keep each response well inside the output-token limit. Revisions go one
        # requirement at a time, so the reviewer's feedback is applied to exactly that requirement.
        size = 1 if state.get("revision_targets") else self.settings.testgen_batch_size
        for start in range(0, len(targets), size):
            batch = targets[start : start + size]
            text = "\n\n".join(
                f"{r['id']}: {r['text']}\nSource text, for context only ({r['filename']}, page {r['page']}):\n"
                f"{r['source_text']}"
                for r in batch
            )
            result: TestCaseBatch | None = self._generate.invoke(
                {"requirements": text, "feedback": feedback, "max_tests": self.settings.testgen_max_tests_per_requirement}
            )
            # None (no tool call) leaves these requirements uncovered, so `validate` retries them.
            batch_drafts = result.test_cases if result else []
            if len(batch) == 1:
                # With one requirement in the call there is nothing to guess: the tool sets the ID,
                # so a model that copies an ID printed in the source text can't orphan the test.
                batch_drafts = [d.model_copy(update={"requirement_id": batch[0]["id"]}) for d in batch_drafts]
            drafts.extend(batch_drafts)

        number = state["next_test_number"]
        new_cases = []
        for draft in drafts:
            new_cases.append({"id": f"TC-{number:03d}", "status": "pending", **draft.model_dump()})
            number += 1
        return {
            "test_cases": state["test_cases"] + new_cases,
            "next_test_number": number,
            "attempts": state["attempts"] + 1,
        }

    def _validate(self, state: AgentState) -> dict:
        known = {r["id"] for r in state["requirements"]}
        limit = self.settings.testgen_max_tests_per_requirement
        kept, issues, seen, per_requirement = [], list(state.get("issues", [])), set(), {}

        for case in state["test_cases"]:
            if case["status"] == "approved":
                kept.append(case)
                per_requirement[case["requirement_id"]] = per_requirement.get(case["requirement_id"], 0) + 1
                seen.add((case["requirement_id"], case["title"].strip().lower()))
                continue
            key = (case["requirement_id"], case["title"].strip().lower())
            if case["requirement_id"] not in known:
                issues.append(f"Dropped {case['id']}: references unknown requirement {case['requirement_id']!r}.")
            elif not [s for s in case["steps"] if s.strip()] or not case["expected_result"].strip():
                issues.append(f"Dropped {case['id']}: missing steps or expected result.")
            elif key in seen:
                issues.append(f"Dropped {case['id']}: duplicate of another test case.")
            elif per_requirement.get(case["requirement_id"], 0) >= limit:
                issues.append(f"Dropped {case['id']}: more than {limit} test cases for {case['requirement_id']}.")
            else:
                kept.append(case)
                seen.add(key)
                per_requirement[case["requirement_id"]] = per_requirement.get(case["requirement_id"], 0) + 1

        # A requirement needs a new draft if it has no tests at all, or if the reviewer rejected its
        # tests with feedback and no rewritten (pending) test survived validation.
        redrafted = {c["requirement_id"] for c in kept if c["status"] == "pending"}
        revision_targets = set(state.get("revision_targets", []))
        uncovered = [
            r["id"] for r in state["requirements"]
            if r["id"] not in per_requirement or (r["id"] in revision_targets and r["id"] not in redrafted)
        ]
        update: dict[str, Any] = {"test_cases": kept, "issues": issues, "pending_requirements": uncovered}
        if not uncovered or state["attempts"] >= self.settings.testgen_max_attempts:
            if uncovered:
                issues.append(f"No valid test cases for {', '.join(uncovered)} after {state['attempts']} attempts.")
            update.update(status="awaiting_review", pending_requirements=[], feedback=None, revision_targets=[])
        return update

    def _human_review(self, state: AgentState) -> dict:
        decision = interrupt({"test_cases": state["test_cases"]})
        approve, reject = set(decision.get("approve", [])), set(decision.get("reject", []))
        feedback = (decision.get("feedback") or "").strip() or None

        cases = []
        for case in state["test_cases"]:
            if case["id"] in reject:
                continue
            if case["id"] in approve:
                case = {**case, "status": "approved"}
            cases.append(case)

        rejected_reqs = sorted(
            {c["requirement_id"] for c in state["test_cases"] if c["id"] in reject}
        )
        if feedback and rejected_reqs and state["revisions"] < self.settings.testgen_max_revisions:
            # Rewrite the rejected tests using the reviewer's feedback, then come back for review.
            return {
                "test_cases": cases, "feedback": feedback, "pending_requirements": rejected_reqs,
                "revision_targets": rejected_reqs, "revisions": state["revisions"] + 1, "attempts": 0,
                "status": "drafting",
            }
        return {"test_cases": cases, "status": "approved"}

    def _finalize(self, state: AgentState) -> dict:
        return {"test_cases": [c for c in state["test_cases"] if c["status"] == "approved"]}

    # ---------- wiring ----------

    def _build_graph(self) -> StateGraph:
        graph = StateGraph(AgentState)
        graph.add_node("load_context", self._load_context)
        graph.add_node("extract_requirements", self._extract_requirements)
        graph.add_node("generate_tests", self._generate_tests)
        graph.add_node("validate", self._validate)
        graph.add_node("human_review", self._human_review)
        graph.add_node("finalize", self._finalize)

        def stop_if_failed(next_node: str):
            return lambda state: END if state.get("status") == "failed" else next_node

        graph.add_edge(START, "load_context")
        graph.add_conditional_edges("load_context", stop_if_failed("extract_requirements"))
        graph.add_conditional_edges("extract_requirements", stop_if_failed("generate_tests"))
        graph.add_edge("generate_tests", "validate")
        graph.add_conditional_edges(
            "validate", lambda s: "human_review" if s["status"] == "awaiting_review" else "generate_tests"
        )
        graph.add_conditional_edges(
            "human_review", lambda s: "finalize" if s["status"] == "approved" else "generate_tests"
        )
        graph.add_edge("finalize", END)
        return graph

    # ---------- public API ----------

    @staticmethod
    def _config(run_id: str) -> dict:
        return {"configurable": {"thread_id": run_id}}

    def start(self, doc_ids: list[str], focus: str | None = None) -> dict:
        run_id = uuid.uuid4().hex[:12]
        self.graph.invoke(
            {"doc_ids": doc_ids, "focus": focus, "status": "drafting", "issues": []}, self._config(run_id)
        )
        return self.get(run_id)

    def review(self, run_id: str, approve: list[str], reject: list[str], feedback: str | None) -> dict:
        self.graph.invoke(
            Command(resume={"approve": approve, "reject": reject, "feedback": feedback}), self._config(run_id)
        )
        return self.get(run_id)

    def get(self, run_id: str) -> dict | None:
        values = self.graph.get_state(self._config(run_id)).values
        if not values:
            return None
        return {
            "run_id": run_id,
            "status": values.get("status", "drafting"),
            "requirements": [
                {k: r[k] for k in ("id", "text", "filename", "page")} for r in values.get("requirements", [])
            ],
            "test_cases": values.get("test_cases", []),
            "issues": values.get("issues", []),
            "revisions": values.get("revisions", 0),
        }


EXPORT_FIELDS = ["id", "requirement_id", "title", "type", "priority", "preconditions", "steps", "expected_result"]


# Models often write typographic hyphens (e.g. "fifteen‑minute" with U+2011) that many tools render badly.
_PLAIN_TEXT = str.maketrans({"‐": "-", "‑": "-", "‒": "-", " ": " ", " ": " "})


def _plain(value):
    if isinstance(value, str):
        return value.translate(_PLAIN_TEXT)
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value


def export_test_cases(test_cases: list[dict], fmt: Literal["csv", "json"]) -> str:
    rows = [{k: _plain(case[k]) for k in EXPORT_FIELDS} for case in test_cases]
    if fmt == "json":
        return json.dumps(rows, indent=2, ensure_ascii=False)
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=EXPORT_FIELDS)
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {**row,
             "preconditions": "\n".join(row["preconditions"]),
             "steps": "\n".join(f"{i}. {s}" for i, s in enumerate(row["steps"], start=1))}
        )
    # The byte-order mark tells Excel the file is UTF-8; without it Excel guesses the local code page.
    return "﻿" + out.getvalue()
