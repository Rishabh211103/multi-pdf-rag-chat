"""Test-case generator agent. The fake LLM returns JSON, so no API keys are needed."""

import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel, FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from app import testgen
from app.dependencies import get_registry, get_test_case_agent
from app.main import app

SPEC = [
    "Login: the account is locked after 3 failed login attempts.\n"
    "Passwords must be at least 8 characters long."
]


def extract(*items: tuple[str, int]) -> str:
    return json.dumps({"requirements": [{"text": text, "passage": p} for text, p in items]})


def case(req: str, title: str, **overrides) -> dict:
    return {
        "requirement_id": req, "title": title, "type": "positive", "priority": "high",
        "preconditions": ["A registered user exists"], "steps": ["Open the login page", "Submit the form"],
        "expected_result": "The expected outcome is shown", **overrides,
    }


def batch(*cases: dict) -> str:
    return json.dumps({"test_cases": list(cases)})


@pytest.fixture
def make_agent(settings, store):
    def _make(responses: list[str], **setting_overrides) -> testgen.TestCaseAgent:
        agent_settings = settings.model_copy(update=setting_overrides)
        return testgen.TestCaseAgent(FakeListChatModel(responses=responses), store, agent_settings)

    return _make


@pytest.fixture
def spec_id(document_service, make_pdf) -> str:
    info, _ = document_service.ingest(make_pdf(SPEC), "spec.pdf")
    return info.doc_id


def test_drafts_grounded_and_validated_tests(make_agent, spec_id):
    agent = make_agent([
        extract(("Lock the account after 3 failed logins", 1), ("Passwords need 8+ characters", 1),
                ("Supports single sign-on", 99)),
        batch(case("REQ-1", "Lock after 3 failures"),
              case("REQ-1", "No lock after 2 failures", type="negative"),
              case("REQ-9", "Test for a requirement that does not exist")),
        batch(case("REQ-2", "Reject a 7-character password", type="edge")),  # fills the coverage gap
    ])

    run = agent.start([spec_id])

    assert run["status"] == "awaiting_review"
    assert [r["id"] for r in run["requirements"]] == ["REQ-1", "REQ-2"]
    assert run["requirements"][0]["filename"] == "spec.pdf"
    assert any("ungrounded requirement" in issue for issue in run["issues"])  # passage 99 doesn't exist
    assert any("unknown requirement 'REQ-9'" in issue for issue in run["issues"])
    assert {c["requirement_id"] for c in run["test_cases"]} == {"REQ-1", "REQ-2"}
    assert all(c["status"] == "pending" for c in run["test_cases"])


def test_invalid_and_duplicate_test_cases_are_dropped(make_agent, spec_id):
    agent = make_agent([
        extract(("Lock the account after 3 failed logins", 1)),
        batch(case("REQ-1", "Lock after 3 failures"),
              case("REQ-1", "lock after 3 failures "),
              case("REQ-1", "No steps", steps=[" "])),
    ])

    run = agent.start([spec_id])

    assert [c["title"] for c in run["test_cases"]] == ["Lock after 3 failures"]
    assert any("duplicate" in issue for issue in run["issues"])
    assert any("missing steps" in issue for issue in run["issues"])


def test_feedback_rewrites_rejected_tests_until_approved(make_agent, spec_id):
    agent = make_agent([
        extract(("Lock the account after 3 failed logins", 1)),
        batch(case("REQ-1", "Lock after 3 failures"), case("REQ-1", "Vague test")),
        batch(case("REQ-1", "Unlock after the lockout period", type="edge")),
    ])
    run = agent.start([spec_id])

    run = agent.review(run["run_id"], approve=["TC-001"], reject=["TC-002"], feedback="Cover unlocking too")

    assert run["status"] == "awaiting_review"  # back for a second review
    assert run["revisions"] == 1
    assert [(c["id"], c["status"]) for c in run["test_cases"]] == [("TC-001", "approved"), ("TC-003", "pending")]

    run = agent.review(run["run_id"], approve=["TC-003"], reject=[], feedback=None)

    assert run["status"] == "approved"
    assert [c["id"] for c in run["test_cases"]] == ["TC-001", "TC-003"]


def test_rewrite_keeps_the_agent_requirement_id(make_agent, spec_id):
    # Specs often print their own IDs; the model copied one during a rewrite in a real run.
    agent = make_agent([
        extract(("Lock the account after 3 failed logins", 1)),
        batch(case("REQ-1", "Lock after 3 failures"), case("REQ-1", "Vague test")),
        batch(case("REQ-LOCK-01", "Lock exactly on the 3rd failure", type="edge")),
    ])
    run = agent.start([spec_id])

    run = agent.review(run["run_id"], approve=["TC-001"], reject=["TC-002"], feedback="Be precise")

    assert run["status"] == "awaiting_review"
    assert [(c["id"], c["requirement_id"], c["status"]) for c in run["test_cases"]] == [
        ("TC-001", "REQ-1", "approved"), ("TC-003", "REQ-1", "pending"),
    ]


def test_rewrite_is_retried_when_nothing_valid_comes_back(make_agent, spec_id):
    agent = make_agent([
        extract(("Lock the account after 3 failed logins", 1)),
        batch(case("REQ-1", "Lock after 3 failures"), case("REQ-1", "Vague test")),
        batch(),  # first rewrite attempt returns nothing
        batch(case("REQ-1", "Lock exactly on the 3rd failure", type="edge")),
    ])
    run = agent.start([spec_id])

    run = agent.review(run["run_id"], approve=["TC-001"], reject=["TC-002"], feedback="Be precise")

    assert [c["title"] for c in run["test_cases"] if c["status"] == "pending"] == ["Lock exactly on the 3rd failure"]


def test_only_approved_tests_survive_the_review(make_agent, spec_id):
    agent = make_agent([
        extract(("Lock the account after 3 failed logins", 1)),
        batch(case("REQ-1", "Lock after 3 failures"), case("REQ-1", "Not reviewed")),
    ])
    run = agent.start([spec_id])

    run = agent.review(run["run_id"], approve=["TC-001"], reject=[], feedback=None)

    assert run["status"] == "approved"
    assert [c["id"] for c in run["test_cases"]] == ["TC-001"]


def test_review_survives_api_restart(settings, store, spec_id):
    responses = [extract(("Lock the account after 3 failed logins", 1)), batch(case("REQ-1", "Lock after 3 failures"))]
    first = testgen.TestCaseAgent(FakeListChatModel(responses=responses), store, settings,
                                  checkpointer=testgen.build_checkpointer(settings))
    run = first.start([spec_id])

    # A new agent with a new connection to the same file stands in for a restarted API process.
    restarted = testgen.TestCaseAgent(FakeListChatModel(responses=["unused"]), store, settings,
                                      checkpointer=testgen.build_checkpointer(settings))
    assert restarted.get(run["run_id"])["status"] == "awaiting_review"

    run = restarted.review(run["run_id"], approve=["TC-001"], reject=[], feedback=None)
    assert run["status"] == "approved"


def test_context_is_capped_by_token_budget(make_agent, document_service, make_pdf):
    info, _ = document_service.ingest(make_pdf([f"Requirement {i}: the system shall do task {i}." for i in range(6)]), "big.pdf")
    agent = make_agent(
        [extract(("The system shall do task 0", 1)), batch(case("REQ-1", "Task 0 works"))],
        testgen_max_context_tokens=30,
    )

    run = agent.start([info.doc_id])

    passages = agent.graph.get_state({"configurable": {"thread_id": run["run_id"]}}).values["passages"]
    assert 0 < len(passages) < 6
    assert any("token context budget" in issue for issue in run["issues"])


def test_no_requirements_fails_without_generating(make_agent, spec_id):
    agent = make_agent([extract()])

    run = agent.start([spec_id])

    assert run["status"] == "failed"
    assert run["test_cases"] == []
    assert any("No testable requirements" in issue for issue in run["issues"])


class ToolCallingFakeModel(FakeMessagesListChatModel):
    """Fake model that supports tool calling, like Claude, OpenAI, Groq and Ollama do."""

    def bind_tools(self, tools, **kwargs):
        return self


def test_native_structured_output_uses_tool_calls():
    tool_call = {"name": "RequirementList", "args": {"requirements": [{"text": "Lock after 3", "passage": 1}]}, "id": "1"}
    llm = ToolCallingFakeModel(responses=[AIMessage(content="", tool_calls=[tool_call])])

    result = testgen.structured(testgen.EXTRACT_PROMPT, llm, testgen.RequirementList).invoke(
        {"context": "[1] spec", "focus": "", "max_requirements": 5}
    )

    assert result == testgen.RequirementList(requirements=[testgen.ExtractedRequirement(text="Lock after 3", passage=1)])


def test_export_formats():
    cases = [{**case("REQ-1", "Lock after 3 failures", expected_result="Unlocks after the fifteen‑minute lock"),
              "id": "TC-001", "status": "approved"}]

    as_csv = testgen.export_test_cases(cases, "csv")
    as_json = json.loads(testgen.export_test_cases(cases, "json"))

    assert as_csv.startswith("﻿id,requirement_id,title")  # BOM so Excel reads UTF-8
    assert "fifteen-minute" in as_csv and "fifteen-minute" in as_json[0]["expected_result"]
    assert "1. Open the login page\n2. Submit the form" in as_csv
    assert as_json[0]["id"] == "TC-001" and "status" not in as_json[0]


@pytest.fixture
def client(document_service, make_agent):
    agent = make_agent([
        extract(("Lock the account after 3 failed logins", 1)),
        batch(case("REQ-1", "Lock after 3 failures"), case("REQ-1", "No lock after 2 failures")),
    ])
    app.dependency_overrides[get_registry] = lambda: document_service.registry
    app.dependency_overrides[get_test_case_agent] = lambda: agent
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_api_review_gate(client, spec_id):
    assert client.post("/agents/test-cases", json={"doc_ids": ["missing"]}).status_code == 404
    assert client.post("/agents/test-cases", json={"doc_ids": []}).status_code == 422

    run = client.post("/agents/test-cases", json={"doc_ids": [spec_id]}).json()
    run_id = run["run_id"]
    assert run["status"] == "awaiting_review"

    # Nothing can be exported until a person has reviewed the draft.
    assert client.get(f"/agents/test-cases/{run_id}/export").status_code == 409
    bad = client.post(f"/agents/test-cases/{run_id}/review", json={"approve": ["TC-999"]})
    assert bad.status_code == 422
    clash = client.post(f"/agents/test-cases/{run_id}/review", json={"approve": ["TC-001"], "reject": ["TC-001"]})
    assert clash.status_code == 422

    done = client.post(f"/agents/test-cases/{run_id}/review", json={"approve": ["TC-001", "TC-002"]}).json()
    assert done["status"] == "approved"
    assert client.post(f"/agents/test-cases/{run_id}/review", json={}).status_code == 409

    export = client.get(f"/agents/test-cases/{run_id}/export", params={"format": "json"})
    assert export.status_code == 200
    assert [c["id"] for c in export.json()] == ["TC-001", "TC-002"]
    assert client.get("/agents/test-cases/unknown").status_code == 404
