# Expert Coding Agent (Mistral Workflow)

A durable coding agent built on [Mistral Workflows](https://docs.mistral.ai/studio/workflows/). Give it a coding task and it plans, writes the code, then reviews and revises its own output with an expert-level critic loop — all as a retryable, crash-safe workflow execution.

## How it works

The `expert_coding_agent` workflow (`apps/worker/src/worker/workflows/expert_coding_agent.py`) runs three structured-output stages on `mistral-large-latest`:

1. **Plan** — a principal-engineer persona produces a minimal implementation plan: ordered steps, target files, and real technical risks.
2. **Implement** — a staff-engineer persona writes complete, runnable files (no placeholders), with error handling, idiomatic style, and type hints.
3. **Review loop** — a harsh senior-reviewer persona grades the solution (`blocker` / `major` / `minor`). While blocking or major issues remain and review rounds are left, the implementer rewrites the full solution with the findings applied. The loop stops early once the reviewer approves.

Input (`ExpertCodingAgentInput`):

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `task` | `str` | — | The coding task to solve |
| `language` | `str` | `"python"` | Target language |
| `context` | `str` | `""` | Existing code or constraints to respect |
| `max_review_rounds` | `int` | `2` (0–5) | Review/revise iterations before giving up |

Output (`ExpertCodingAgentOutput`): the plan, the full solution (files with content and explanations, dependencies, run instructions), how many review rounds ran, and any issues left open.

Every model call is a retryable activity (`mistralai_chat_parse` with strict JSON schema), so a failed or truncated generation never loses workflow progress.

## Run it

```bash
bun install
uv sync --all-packages

# unit tests (model boundary faked, no API key needed)
uv run --all-packages pytest apps/worker/tests -q

# start the worker locally (needs MISTRAL_API_KEY in .env)
mistral apps dev --filter worker --json
```

## Deploy

```bash
mistral apps deploy
```

Deploys the worker as a managed workflow deployment named `expert-coding-agent-worker` at the current commit. Start an execution with the workflow name `expert_coding_agent` and an input such as:

```json
{
  "task": "Write a rate limiter with a token-bucket algorithm and tests",
  "language": "python",
  "max_review_rounds": 2
}
```
