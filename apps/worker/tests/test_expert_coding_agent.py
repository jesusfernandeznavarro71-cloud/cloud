"""Tests for the expert coding agent workflow with a fake parse-model activity."""

import asyncio
from datetime import timedelta

from mistralai.client.models import (
    AssistantMessage,
    ChatCompletionChoice,
    ChatCompletionResponse,
    UsageInfo,
)
from mistralai.workflows import activity
from mistralai.workflows.plugins.mistralai import ChatCompletionRequest, ResponseFormat
from mistralai.workflows.testing import create_test_worker
from worker.workflows.expert_coding_agent import (
    CodeFile,
    CodeReview,
    CodeSolution,
    ExpertCodingAgent,
    ExpertCodingAgentInput,
    ImplementationPlan,
    ReviewIssue,
)

WORKFLOW_EXECUTION_TIMEOUT = timedelta(seconds=30)
WAIT_TIMEOUT = 40

PLAN = ImplementationPlan(
    summary="Add a slugify helper",
    steps=[],
    files=["slugify.py"],
    risks=[],
)

SOLUTION = CodeSolution(
    summary="A slugify module",
    files=[
        CodeFile(
            path="slugify.py",
            content="def slugify(text: str) -> str:\n    return text.lower().replace(' ', '-')\n",
            explanation="Lowercases and dashes the input.",
        )
    ],
    dependencies=[],
    run_instructions="python slugify.py",
)

BLOCKING_REVIEW = CodeReview(
    approved=False,
    issues=[
        ReviewIssue(
            file="slugify.py",
            severity="blocker",
            description="Keeps punctuation instead of stripping it.",
            suggestion="Strip non-alphanumerics.",
        )
    ],
)

APPROVED_REVIEW = CodeReview(approved=True, issues=[])


class FakeModel:
    """Scripted stand-in for the structured-output model, dispatched per schema name."""

    def __init__(
        self,
        reviews: list[CodeReview] | None = None,
        solutions: list[CodeSolution] | None = None,
    ) -> None:
        self.reviews = reviews or []
        self.solutions = solutions or []
        self.revision_prompts: list[str] = []
        self.calls: list[str] = []

    def payload_for(self, schema_name: str) -> str:
        if schema_name == "ImplementationPlan":
            return PLAN.model_dump_json()
        if schema_name == "CodeReview":
            return self.reviews.pop(0).model_dump_json()
        if schema_name == "CodeSolution":
            return self.solutions.pop(0).model_dump_json()
        raise AssertionError(f"unexpected schema {schema_name}")

    async def parse(
        self, params: ChatCompletionRequest, response_format: ResponseFormat
    ) -> ChatCompletionResponse:
        schema = response_format.json_schema
        schema_name = schema["name"] if isinstance(schema, dict) else schema.name
        self.calls.append(schema_name)
        if schema_name == "CodeSolution" and len(self.calls) > 2:
            self.revision_prompts.append(params.messages[-1].content)
        return ChatCompletionResponse(
            id="fake",
            object="chat.completion",
            model="fake-model",
            usage=UsageInfo(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            created=0,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    finish_reason="stop",
                    message=AssistantMessage(content=self.payload_for(schema_name)),
                )
            ],
        )


def _input(**overrides) -> ExpertCodingAgentInput:
    defaults = {"task": "Write a slugify helper", "max_review_rounds": 2}
    defaults.update(overrides)
    return ExpertCodingAgentInput(**defaults)


async def _run_workflow(
    temporal_env, fake_model: FakeModel, data: ExpertCodingAgentInput
) -> dict:
    @activity()
    async def mistralai_chat_parse(
        params: ChatCompletionRequest, response_format: ResponseFormat
    ) -> ChatCompletionResponse:
        return await fake_model.parse(params, response_format)

    async with create_test_worker(
        temporal_env,
        workflows=[ExpertCodingAgent],
        activities=[mistralai_chat_parse],
    ):
        handle = await temporal_env.client.start_workflow(
            "expert_coding_agent",
            data.model_dump(),
            id="test-expert-coding-agent",
            task_queue="test-task-queue",
            execution_timeout=WORKFLOW_EXECUTION_TIMEOUT,
        )
        return await asyncio.wait_for(handle.result(), timeout=WAIT_TIMEOUT)


async def test_approved_on_first_review(temporal_env) -> None:
    fake = FakeModel(reviews=[APPROVED_REVIEW], solutions=[SOLUTION])

    result = await _run_workflow(temporal_env, fake, _input())

    assert fake.calls == ["ImplementationPlan", "CodeSolution", "CodeReview"]
    assert result["plan"]["summary"] == PLAN.summary
    assert result["solution"]["files"][0]["path"] == "slugify.py"
    assert result["review_rounds"] == 1
    assert result["open_issues"] == []


async def test_revises_once_then_approved(temporal_env) -> None:
    fake = FakeModel(
        reviews=[BLOCKING_REVIEW, APPROVED_REVIEW],
        solutions=[SOLUTION, SOLUTION.model_copy(deep=True)],
    )

    result = await _run_workflow(temporal_env, fake, _input())

    assert fake.calls == [
        "ImplementationPlan",
        "CodeSolution",
        "CodeReview",
        "CodeSolution",
        "CodeReview",
    ]
    assert result["review_rounds"] == 2
    assert result["open_issues"] == []
    assert "blocker" in fake.revision_prompts[0]


async def test_stops_after_max_rounds_with_open_issues(temporal_env) -> None:
    fake = FakeModel(
        reviews=[BLOCKING_REVIEW, BLOCKING_REVIEW], solutions=[SOLUTION, SOLUTION]
    )

    result = await _run_workflow(temporal_env, fake, _input(max_review_rounds=2))

    assert result["review_rounds"] == 2
    assert result["open_issues"][0]["severity"] == "blocker"


async def test_zero_review_rounds_skips_review(temporal_env) -> None:
    fake = FakeModel(solutions=[SOLUTION])

    result = await _run_workflow(temporal_env, fake, _input(max_review_rounds=0))

    assert fake.calls == ["ImplementationPlan", "CodeSolution"]
    assert result["review_rounds"] == 0
    assert result["open_issues"] == []
