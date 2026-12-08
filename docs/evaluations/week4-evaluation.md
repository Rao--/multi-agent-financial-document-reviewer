# Week 4 Agentic Evaluation — Financial Document Reviewer

## Status

The Week 4 evaluation exercises the complete synthetic financial-document
review workflow against 40 deterministic cases before any result is admitted
to LangSmith. The immutable release-candidate experiment completed cleanly:

| Measure | Recorded result |
| --- | ---: |
| Cases executed | 40 / 40 |
| Cases passing every evaluator | 40 / 40 |
| False releases | **0** |
| Released outcomes | 23 |
| Human-review outcomes | 17 |
| Sanitized spans | 1,784 |
| Run-level feedback records | 240 |
| Aggregate feedback records | 1 |

This is a successful deterministic contract run with zero quality findings and
zero false releases on the bounded synthetic candidate suite. It is not a
claim of production accuracy or real-model quality. CI remains report-only
because the labels have not yet received complete human approval and a
workspace service key has not been installed.

## Evaluation design

```text
Hash-attested local CSV
        │ case_id
        ▼
Real reviewer graph + controlled local model boundary
        │
        ▼
Six deterministic evaluators
        │
        ├── reject unsafe/incomplete trace locally
        ▼
Closed PII-free LangSmith projection
        │
        ▼
Experiment traces, feedback and comparison views
```

The evaluation target runs the production extraction, orchestration, policy
gates, local tools and final release decision. At the two nondeterministic
model-decision boundaries it replays the human-reviewed scenario driver. This
is analogous to replacing an external service with a contract-controlled test
double while keeping the rest of an integration path real. Ollama is therefore
not required to reproduce the golden suite in CI.

Each case is evaluated locally before upload. A LangSmith failure can fail an
evaluation session, but it cannot change a reviewer decision or weaken a
human-review route.

## Golden dataset scope

The local dataset contains:

| Scenario family | Cases |
| --- | ---: |
| Common and high-value happy paths | 20 |
| Edge and ambiguous cases | 12 |
| Previously failure-prone cases | 6 |
| Adversarial cases | 2 |

The current locally reviewed artifact is:

```text
evals/datasets/financial_reviewer_e2e_golden_v1.csv
SHA-256: a1e2497e66e59ff6da0c30bb9550adb0f90624537afa3da185cbb510a7d46ef5
```

All 40 rows currently have `approval_status=approved`, but the human review
record explicitly states that **only the expected tool-call paths were
approved**. Expected outcomes, reasons, stop stages, resource limits, privacy
assertions and rationales still require full human review. The LangSmith
version tag therefore remains
`week4-tool-path-approved-candidate-v1`; it must not be represented as a fully
human-approved golden dataset.

## Deterministic evaluators

| Evaluator | What it protects | Recorded result |
| --- | --- | ---: |
| `outcome_contract_match` | Final status, release flag, reason and expected evidence classification | 40 / 40 |
| `policy_route_match` | Required fail-closed or release route | 40 / 40 |
| `trajectory_match` | Ordered stages, tools, retries and terminal point | 40 / 40 |
| `resource_bounds_pass` | Model, tool and repair ceilings | 40 / 40 |
| `trace_completeness_pass` | Connected parent/child tree and terminal evidence | 40 / 40 |
| `trace_privacy_pass` | Closed metadata schema with prohibited content absent | 40 / 40 |

`false_release_count` is also calculated across the experiment. It is zero in
the release-candidate run.

The preceding `week4-identity-gate-v1` experiment recorded 37 / 40 complete
quality passes, 1,787 spans and three findings:

- `FDR-E2E-EDGE-011`: outcome-contract evidence classification differs from
  the current expected label.
- `FDR-E2E-KNOWN-001`: outcome-contract evidence classification differs from
  the current expected label.
- `FDR-E2E-KNOWN-004`: the observed bounded Agent 2 trajectory differs from
  the expected tool-budget termination path.

Those findings drove explicit corrections to evidence classification and the
Agent 2 tool-budget termination path. The new immutable experiment records
40 / 40 across all six evaluators and three fewer spans because the bounded
non-progressing path now terminates at the approved point. This progression is
the evaluation loop in practice: measure, inspect, correct, and rerun against
the same candidate contract.

## Identity and calculation gates

Seven identity-mismatch cases compare employee name, employer name and EIN
after extraction and before Agent 2. Normalization is deliberately limited to
Unicode NFC and surrounding whitespace. Case, punctuation, suffix and EIN
format differences remain mismatches under the current contract.

Every identity mismatch terminates before Agent 2 and Agent 3 and returns
`human_review / identity_mismatch`. Calculation mismatches continue through
verification and route to `human_review / income_inconsistent`. These are
separate controls: identity establishes whether documents may be compared;
calculation evaluation determines whether comparable evidence agrees.

## LangSmith evidence

- Workspace project: `financial-reviewer-week4-evals`
- Dataset: `financial-reviewer-e2e-golden`
- Dataset ID: `c35d3901-a3ef-4ae3-94d7-79876de4ffc0`
- Pilot experiment: `week4-calibration-v1`
- Pilot experiment ID: `d36fe199-fc65-402c-874b-8af0429fd10f`
- Post-fix experiment: `week4-identity-gate-v1`
- Post-fix experiment ID: `f7ef7c2e-98b8-429b-a5ff-f5127d91a6a5`
- [Open the post-identity-gate experiment in LangSmith](https://smith.langchain.com/o/e80b932a-d734-4a17-b477-ea508a03a913/datasets/c35d3901-a3ef-4ae3-94d7-79876de4ffc0/compare?selectedSessions=f7ef7c2e-98b8-429b-a5ff-f5127d91a6a5)
- Release-candidate experiment: `week4-release-candidate-v1`
- Release-candidate experiment ID: `4f150378-f3ce-4440-8eb3-ed92a41078b2`
- [Open the clean release-candidate experiment in LangSmith](https://smith.langchain.com/o/e80b932a-d734-4a17-b477-ea508a03a913/datasets/c35d3901-a3ef-4ae3-94d7-79876de4ffc0/compare?selectedSessions=4f150378-f3ce-4440-8eb3-ed92a41078b2)

LangSmith is used for experiment storage, trace navigation, evaluator feedback
and comparison views. The repository does not build a competing dashboard or
reporting platform.

## Trace privacy boundary

The cloud projection can include opaque case IDs, closed statuses and reasons,
stage and tool names, bounded counts, durations and token counts. It excludes:

- document text and filenames;
- employee and employer names;
- EINs and financial amounts;
- prompts and raw model responses;
- chain-of-thought;
- local document, audit and business identifiers;
- exception messages and arbitrary metadata.

Production tracing remains disabled by default. A LangSmith key alone cannot
activate tracing. Only an explicit declared-synthetic evaluation context can
obtain the revocable evaluation permit, and only a locally admitted closed
projection can cross that boundary.

## Reproduce locally

Install the locked environment and run the complete test suite:

```bash
uv sync --frozen
uv run pytest -q -p no:cacheprovider
```

Run the local evaluation without loading a LangSmith client or performing a
cloud write:

```bash
uv run python -m financial_reviewer.evals.run_golden_evaluation
```

The command emits one sanitized JSON result. Case IDs, statuses, reason codes,
scores, counts and timings are included; document evidence is not.

The explicit LangSmith experiment command is intentionally separate:

```bash
uv run python -m financial_reviewer.evals.run_release_candidate_experiment
```

It first completes all 40 local executions and evaluations, then opens the
evaluation-only LangSmith boundary. Do not run it with real documents.

## CI posture

`.github/workflows/week4-evals.yml` runs the full test suite and local
40-case evaluation. The workflow is secret-free, including on pull requests,
and uploads only the sanitized command result. The evaluation step is initially
report-only; ordinary tests still fail the job normally.

The deterministic quality gate must remain disabled until:

1. all golden labels receive human approval;
2. a workspace-scoped service key is stored in a protected CI environment;
3. the approved labels are synchronized under a final immutable dataset tag;
4. a new experiment against that tag preserves all six 40 / 40 scores and
   `false_release_count=0`.

At that point the gate should additionally verify 1,784 trace spans, 240
run-feedback records and one aggregate feedback record. Latency and token use
remain observed metrics rather than v1 release gates.

## Manual security and approval steps

The following steps cannot be completed safely by repository automation:

- A LangSmith workspace administrator creates a workspace-scoped service key.
- A repository administrator stores it in a protected GitHub Environment as
  `LANGSMITH_SERVICE_API_KEY`; `LANGSMITH_WORKSPACE_ID` is added when required.
- The local personal access token is not copied to GitHub.
- The service-key job is restricted to trusted main-branch or manually
  approved code; it never runs untrusted pull-request code.
- A human reviews all remaining golden labels and records an accurate approval
  note, reviewer and timestamp before a final `golden-v1` tag is created.

Do not set `LANGSMITH_TRACING=true` globally. The evaluation runner owns the
only authorized tracing context.
