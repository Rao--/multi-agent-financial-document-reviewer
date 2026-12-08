"""Read-only command that verifies LangSmith configuration and authentication."""

from __future__ import annotations

from financial_reviewer.evals.langsmith_runtime import run_langsmith_doctor


def main() -> int:
    """Print one sanitized result and return its stable process exit code."""

    result = run_langsmith_doctor()
    print(result.model_dump_json())
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
