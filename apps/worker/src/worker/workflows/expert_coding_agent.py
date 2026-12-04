"""Expert coding agent: plans, implements, and self-reviews code for a task.

The workflow runs a planner -> implementer -> reviewer loop on Mistral models.
Each stage is a structured-output model call backed by a retryable activity, so
a long or failed generation never loses the workflow's progress.
"""

from typing import Literal

from mistralai import workflows
from mistralai.client.models import SystemMessage, UserMessage
from mistralai.workflows.plugins.mistralai import (
    ChatCompletionRequest,
    chat_parse_to_model,
)
from pydantic import BaseModel, Field

MODEL = "mistral-medium-latest"

MAX_PARSE_ATTEMPTS = 5
RETRY_BACKOFF_SECONDS = 20.0

PLANNER_SYSTEM_PROMPT = """You are a principal software engineer planning an implementation.

Produce a precise, minimal plan for the task:
- Decide the smallest set of files that fully solves the task.
- Order the steps so each one is independently verifiable.
- Name concrete functions, classes, and modules instead of vague goals.
- List the real technical risks (edge cases, concurrency, error handling), not generic warnings."""

IMPLEMENTER_SYSTEM_PROMPT = """You are a staff-level software engineer writing production code.

Requirements:
- Write complete, runnable code. Never use placeholders, TODOs, or "..." elisions.
- Follow the language's dominant style guide and idioms; use type hints where the language supports them.
- Handle errors explicitly and fail with clear messages.
- Keep modules small and single-purpose; no dead code and no speculative features beyond the task.
- Prefer the standard library; list only dependencies the code genuinely needs.
- Every file must be complete from its first to its last line."""

REVIEWER_SYSTEM_PROMPT = """You are a harsh, senior code reviewer performing the final review before merge.

Review the solution as a pull request from a colleague:
- blocker: bugs, broken logic, security issues, or code that would not run.
- major: design problems, missing error handling, serious style violations, unclear naming.
- minor: polish, wording, small duplication.
Set approved=true only when there are no blockers and no major issues. Be specific: name the exact file and the exact problem, and give a concrete fix."""


class PlanStep(BaseModel):
    title: str
    detail: str


class ImplementationPlan(BaseModel):
    summary: str
    steps: list[PlanStep]
    files: list[str]
    risks: list[str]


class CodeFile(BaseModel):
    path: str
    content: str
    explanation: str


class CodeSolution(BaseModel):
    summary: str
    files: list[CodeFile]
    dependencies: list[str]
    run_instructions: str


class ReviewIssue(BaseModel):
    file: str
    severity: Literal["blocker", "major", "minor"]
    description: str
    suggestion: str


class CodeReview(BaseModel):
    approved: bool
    issues: list[ReviewIssue]


class ExpertCodingAgentInput(BaseModel):
    task: str
    language: str = "python"
    context: str = ""
    max_review_rounds: int = Field(default=2, ge=0, le=5)


class ExpertCodingAgentOutput(BaseModel):
    plan: ImplementationPlan
    solution: CodeSolution
    review_rounds: int
    open_issues: list[ReviewIssue]


def _request(system: str, user: str, temperature: float) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model=MODEL,
        temperature=temperature,
        messages=[
            SystemMessage(content=system),
            UserMessage(content=user),
        ],
    )


def _planner_user_prompt(data: ExpertCodingAgentInput) -> str:
    parts = [f"Language: {data.language}", f"Task:\n{data.task}"]
    if data.context.strip():
        parts.append(f"Existing code and context:\n{data.context}")
    return "\n\n".join(parts)


def _implementer_user_prompt(
    data: ExpertCodingAgentInput, plan: ImplementationPlan
) -> str:
    parts = [
        f"Language: {data.language}",
        f"Task:\n{data.task}",
        f"Approved plan:\n{plan.model_dump_json(indent=2)}",
    ]
    if data.context.strip():
        parts.append(f"Existing code and context:\n{data.context}")
    parts.append("Write the complete solution now.")
    return "\n\n".join(parts)


def _reviewer_user_prompt(data: ExpertCodingAgentInput, solution: CodeSolution) -> str:
    return "\n\n".join(
        [
            f"Language: {data.language}",
            f"Original task:\n{data.task}",
            f"Solution under review:\n{solution.model_dump_json(indent=2)}",
        ]
    )


def _revision_user_prompt(
    data: ExpertCodingAgentInput, solution: CodeSolution, review: CodeReview
) -> str:
    return "\n\n".join(
        [
            f"Language: {data.language}",
            f"Original task:\n{data.task}",
            f"Current solution:\n{solution.model_dump_json(indent=2)}",
            f"Review findings to address:\n{review.model_dump_json(indent=2)}",
            (
                "Rewrite the complete solution with every blocker and major issue fixed. "
                "Return all files again, changed or not."
            ),
        ]
    )


async def _parse_model(model_class: type, request: ChatCompletionRequest):
    """Call the model, riding out rate limits with workflow-level backoff."""
    for attempt in range(1, MAX_PARSE_ATTEMPTS + 1):
        try:
            return await chat_parse_to_model(model_class, request)
        except workflows.ActivityError:
            if attempt == MAX_PARSE_ATTEMPTS:
                raise
            await workflows.workflow.sleep(RETRY_BACKOFF_SECONDS * attempt)


@workflows.workflow.define(name="expert_coding_agent")
class ExpertCodingAgent:
    """Plan, implement, and iteratively review code for a coding task."""

    @workflows.workflow.entrypoint
    async def run(self, data: ExpertCodingAgentInput) -> ExpertCodingAgentOutput:
        plan = await _parse_model(
            ImplementationPlan,
            _request(
                PLANNER_SYSTEM_PROMPT, _planner_user_prompt(data), temperature=0.2
            ),
        )

        solution = await _parse_model(
            CodeSolution,
            _request(
                IMPLEMENTER_SYSTEM_PROMPT,
                _implementer_user_prompt(data, plan),
                temperature=0.2,
            ),
        )

        open_issues: list[ReviewIssue] = []
        for review_round in range(1, data.max_review_rounds + 1):
            review = await _parse_model(
                CodeReview,
                _request(
                    REVIEWER_SYSTEM_PROMPT,
                    _reviewer_user_prompt(data, solution),
                    temperature=0.0,
                ),
            )
            if review.approved:
                return ExpertCodingAgentOutput(
                    plan=plan,
                    solution=solution,
                    review_rounds=review_round,
                    open_issues=[],
                )
            open_issues = review.issues
            if review_round == data.max_review_rounds:
                break
            solution = await _parse_model(
                CodeSolution,
                _request(
                    IMPLEMENTER_SYSTEM_PROMPT,
                    _revision_user_prompt(data, solution, review),
                    temperature=0.2,
                ),
            )

        return ExpertCodingAgentOutput(
            plan=plan,
            solution=solution,
            review_rounds=data.max_review_rounds,
            open_issues=open_issues,
        )
