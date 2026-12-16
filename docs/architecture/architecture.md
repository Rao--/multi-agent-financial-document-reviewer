# Multi-Agent Financial Document Reviewer — Architecture

## Scope

This project reviews synthetic local financial documents and releases only a
validated, evidence-grounded review result. It does not approve credit, claims,
or other financial decisions. Model inference goes to one provider chosen at
startup: loopback Ollama, or Amazon Bedrock (ADR-001). Run storage is `local` by
default; with the `s3` backend each finished income review is uploaded to AWS in
`us-east-1`, and a release requires that upload to succeed (ADR-001 section 12).
There is no silent fallback between providers or storage backends.

## High-level flow

```mermaid
flowchart LR
    INPUT["Synthetic local documents"] --> VALIDATE["Secure input validation"]
    VALIDATE --> EXTRACT["Extractor Agent"]
    EXTRACT --> IDENTITY{"Cross-document identity gate"}
    IDENTITY -->|match| VH["Verification handoff guard"]
    VH --> VERIFY["Verification Agent"]
    VERIFY --> CH["Critic handoff guard"]
    CH --> CRITIC["Critic Agent"]
    CRITIC --> GATE{"Deterministic final gate"}
    GATE -->|consistent and grounded| RELEASED["Released"]
    GATE -->|failed, unsupported, or uncertain| HUMAN["Human review"]

    EXTRACT -. failure .-> GATE
    IDENTITY -->|mismatch| HUMAN
    VH -. failure .-> GATE
    VERIFY -. failure .-> GATE
    CH -. failure .-> GATE
```

The final gate is the only release authority. Agents produce bounded findings;
they cannot release a result directly.

## Compiled LangGraph views

These topology images are derived from the compiled graphs exercised by the
synthetic workflow tests. Solid lines show the primary execution path; dashed
lines show conditional, repair, or fail-closed routing.

### Main orchestrator

![Compiled main LangGraph orchestrator](graphs/main-orchestrator.svg)

### Extractor Agent

![Compiled Extractor Agent LangGraph](graphs/extractor-agent.svg)

### Verification Agent

![Compiled Verification Agent LangGraph](graphs/verification-agent.svg)

The Critic Agent is intentionally not shown as a separate compiled graph. It is
a bounded node in the main orchestrator and does not own an internal LangGraph.

## Workflow boundaries

| Component | Responsibility | Control model |
| --- | --- | --- |
| Secure intake | Validate synthetic marker, type, size, and encoding | Deterministic |
| Extractor Agent | Classify and extract fields with source provenance | Five-node deterministic LangGraph |
| Identity gate | Compare employee, employer and EIN evidence before Agent 2 | Deterministic and fail closed |
| Verification handoff | Assemble an evidence-guarded pay-stub/W-2 request | Deterministic |
| Verification Agent | Normalize and compare income evidence | Bounded five-node LangGraph with local tools |
| Critic handoff | Link the verification result to supporting evidence | Deterministic |
| Critic Agent | Challenge the result and return a grounded disposition | Bounded local model call; no tools |
| Final gate | Apply the release decision table | Deterministic, fail closed |

## State and sensitive artifacts

LangGraph state carries only callback-safe control information: opaque run
tokens, readiness flags, bounded counters, closed statuses, and cause codes.
Document text, extracted values, provenance, model decisions, handoff requests,
and agent results remain in private run-scoped artifact maps. Those artifacts
are removed on every terminal path.

This separation prevents sensitive financial content from entering graph
callbacks, logs, traces, or routing state.

## Agent limits

- Extractor: no model calls, tools, or retries.
- Identity gate: Unicode NFC and surrounding-whitespace normalization only;
  any other identity representation mismatch stops before Agents 2 and 3.
- Verification: at most five model decisions, four local tool calls, and one
  invalid-decision retry.
- Critic: at most one initial decision and one schema-repair attempt; no tools.
- Orchestrator: seven application nodes with conditional failure routes to the
  final gate.

## Local trust boundary

- Only synthetic UTF-8 text fixtures are accepted in this increment.
- Documents are stored in an owner-restricted local directory.
- Ollama endpoints must resolve to loopback and the model must be allowlisted.
- Cloud fallback and ambient cloud tracing fail closed.
- Logs, audit records, and optional OTLP spans contain only sanitized,
  allowlisted operational metadata.

## Evaluation-only LangSmith boundary

The production reviewer keeps document content local and cannot enable LangSmith tracing.
The separate `financial_reviewer/evals/` package runs a hash-attested 40-case
synthetic dataset through the real workflow, applies deterministic outcome,
route, trajectory, resource, trace-completeness and trace-privacy evaluators,
and then considers a trace for export.

Only an explicit declared-synthetic evaluation context can obtain the
revocable LangSmith permit. The exported projection contains closed stages,
tool names, statuses, reason codes, counts and timings. Document text, names,
EINs, amounts, prompts, model responses, chain-of-thought and local identifiers
remain outside the cloud boundary.

The report-only CI path calls the local evaluator and has no LangSmith secret.
The cloud publisher is a separate command and cannot alter the local financial
review decision. See the [Week 4 evaluation report](../evaluations/week4-evaluation.md)
for dataset status, measured results and promotion criteria.

## Code navigation

```text
financial_reviewer/
├── workflow.py                     # Secure single-document review facade
├── orchestration/income_review.py # Multi-agent orchestration and final gate
├── agents/
│   ├── agent1_extraction.py        # Deterministic extraction behavior
│   ├── agent2_verification.py      # Bounded verification loop and local tools
│   └── agent3_critic.py            # Bounded critic decision boundary
├── evals/                          # Local evaluation and opt-in LangSmith boundary
├── foundation/                    # Schemas, intake, configuration, handoffs
└── local/                         # Model, storage, audit, and trace adapters
```

The test suite uses only synthetic documents and covers each agent contract,
handoff boundary, failure route, release rule, and observability safety policy.
