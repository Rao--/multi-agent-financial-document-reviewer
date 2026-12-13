# ADR-001: Move model inference from local Ollama to Amazon Bedrock

| Field | Value |
|---|---|
| Status | Proposed |
| Date | 2026-12-01 |
| Deciders | Project owner |
| Supersedes | The "local Ollama only, no cloud fallback" rule (README, architecture.md) |
| Affects | Agent 2 (verification), Agent 3 (critic), startup configuration, deployment |

## 1. Context

Today, Agent 2 and Agent 3 call a local Ollama model (`qwen2.5:3b`) on loopback only.
Startup validation rejects any non-loopback endpoint and requires
`FINANCIAL_REVIEWER_ALLOW_CLOUD_FALLBACK=false`.

*State at decision time (2026-12-01). Step 1.4 removed `FINANCIAL_REVIEWER_ALLOW_CLOUD_FALLBACK`, which now fails startup if set, and replaced it with the provider selector `FINANCIAL_REVIEWER_MODEL_PROVIDER` (`ollama` or `bedrock`).*

The goal behind that rule was never "no cloud". The goal was:

1. No model vendor can see the document data.
2. Nothing trains on the data.
3. The data stays inside a boundary that we control or contract for.

"Local only" was the cheapest way to meet that goal in a prototype.

For production, we do not have the GPU or CPU capacity to run, patch, scale and
monitor a model stack. A managed service removes that work.

Agent 1 (extraction), the cross-document identity gate and the final gate make no
model calls. This ADR does not change them.

## 2. Decision

We move inference for Agent 2 and Agent 3 to Amazon Bedrock.

| Item | Decision |
|---|---|
| Source region | `us-east-1` (N. Virginia) |
| Model family | Anthropic Claude Haiku. The exact version is chosen in Phase 3 from eval results. |
| Invocation path | `bedrock-runtime` Converse API, through the **US geographic** cross-region inference profile (`us.` prefix). Never the `global.` profile. |
| Local development and tests | `OllamaProvider` stays for offline tests and local development. |
| Provider selection | One explicit setting. No default provider. No fallback between providers. |
| Model invocation logging | On. Encrypted with a customer-managed KMS key. Short retention (period: open item O-3). |

### 2.1 Region fact that changes the data boundary

On `bedrock-runtime`, Claude Haiku models in `us-east-1` do not support in-region
invocation. They require an inference profile. The US geographic profile, called
from `us-east-1`, can route a request to `us-east-1`, `us-east-2` or `us-west-2`.

Consequences:

- The data boundary is "the AWS US geography", not "one region".
- The `global.` profile can route outside the US. We do not allow it.
- IAM must allow the inference profile ARN **and** the foundation-model ARNs in all
  three destination regions, with a condition on `bedrock:InferenceProfileArn`.
- A service control policy (SCP) that denies `us-east-2` or `us-west-2` will break
  inference. Check this before Phase 2.

## 3. What we keep (non-negotiable)

- Deterministic extraction (Agent 1 makes no model call).
- The cross-document identity gate runs before any model call. A mismatch goes to human review.
- Bounded agents: Agent 2 has at most 5 model decisions, 4 tool calls and 1 invalid-decision retry. It uses only 3 closed tools.
- Agent 3 (critic) has no tools. It has one schema repair.
- Schema validation of every model output, in code.
- The final gate is the only release authority. It reads a fixed policy table. It fails closed.
- Sensitive values stay out of LangGraph state, in private run-scoped maps.
- No silent fallback between providers.

## 4. What we give up

| Before | After |
|---|---|
| Data never leaves our own machine or account. | Data is processed inside the AWS US geography under contract. Model providers have no access to prompts or outputs. Bedrock does not train on them. |
| No vendor dependency at run time. | Run time depends on Bedrock availability and quotas. |
| Inference cost is hardware only. | Inference cost is per token. A budget alarm is required. |

## 5. Controls that replace "local only"

| Goal | Control |
|---|---|
| No public network path | VPC interface endpoint (AWS PrivateLink) for `bedrock-runtime`. |
| Only approved models | IAM policy names the inference profile ARN and the foundation-model ARNs. No wildcards. |
| No silent provider change | Startup fails if the provider setting is missing, unknown or inconsistent. |
| Prompts in logs are protected | Invocation logs encrypted with a customer-managed KMS key. Short retention. Restricted read access. |
| Audit | CloudTrail for Bedrock API calls. |
| Secrets | AWS Secrets Manager. No secrets in environment files. |
| Cost | AWS Budgets alarm. |
| Data minimization | Unchanged. The model sees only the minimized evidence it sees today. |

## 6. Implementation plan

| Phase | Work |
|---|---|
| 0 | This ADR. Reword the "local only" claims in README and architecture.md to "local Ollama today, Bedrock planned (ADR-001)". Do not delete claims that the code still enforces. |
| 1 | `InferenceProvider` interface. `OllamaProvider` and `BedrockProvider` (Converse API). Replace the cloud-fallback check with a fail-closed provider setting. Keep schema validation and retry limits in code. Update README and architecture.md to "supported" only after the code and tests are done. |
| 2 | PrivateLink endpoint, IAM, invocation logging with KMS, Secrets Manager, CloudTrail, budget alarm. |
| 3 | Re-run the 324 offline tests. Re-run the OWASP LLM Top 10 suite on Bedrock and record the new baseline. Compare decision agreement, escalation rate, latency and cost with the Ollama baseline. Choose the Haiku version. |
| 4 | IaC, ECS Fargate (or Lambda), CI/CD with tests and evals as a release gate, CloudWatch metrics. |

## 7. Validation (how we know the decision works)

- All 324 offline tests pass with `OllamaProvider`.
- The OWASP suite on Bedrock has no new FAIL rows compared to the Ollama baseline.
- Decision agreement with the Ollama baseline is measured and recorded. Every disagreement is explained.
- Startup fails closed in each of these cases: provider missing, provider unknown, Bedrock selected without a model allowlist.

## 8. When to reverse this decision

Reverse when a contract or regulation requires on-premises or air-gapped inference.
Then use the on-prem deployment profile: the same code, a self-hosted open-weight
model (vLLM, TGI or NVIDIA NIM), no internet egress, signed weights and the same eval gate.

## 9. Phase 1 design decisions

| # | Question | Decision |
|---|---|---|
| D-1 | Which methods does `InferenceProvider` expose? | `generate_structured` only. Agent 1 is deterministic and calls no model. Nothing in production calls `extract`. |
| D-2 | How is `response_schema` enforced on Bedrock? | Converse forced tool use: the response schema is the tool's input schema, and tool choice names that tool. Code validation still runs on every output. |
| D-3 | Duplicate JSON keys in Bedrock responses | Rejected by a `before-parse` guard on the raw body (`financial_reviewer/local/bedrock_guard.py`). botocore's JSON parser keeps the last duplicate silently, so the guard is required. |
| D-4 | What may Bedrock calls record in telemetry? | Input and output token counts, caller task name (closed set), attempt number, model ID (allowlisted profile) and stop reason. No prompt, document text, model output or extracted values. |
| D-5 | Which Claude Haiku version is on the allowlist? | No default. Startup requires an explicit model ID in configuration. The version is chosen in Phase 3 from eval results (O-1). |
| D-6 | Where do the provider and its approved types live? | `financial_reviewer/local/providers.py` holds `APPROVED_PROVIDER_TYPES = {OllamaModel, BedrockProvider}`. Moving it out of `model.py` avoids a circular import with `bedrock.py`. |
| D-7 | What Bedrock call details reach the trace? | Token counts, `task_name` (closed set), `model_id` (must match `us.` profile pattern) and `stop_reason` (Converse closed set). Telemetry and OTLP projection accept these; the LangSmith evaluation projection is handled separately. |
| D-8 | Is `strict` set on the Bedrock tool spec? | **Not set.** Tested 2026-12-13 on Claude Haiku 4.5 (`evals/bedrock_probe/d8_probe.py`, four synthetic calls). With `strict` set, a minimal schema was accepted and returned valid output. The production Agent 2 decision envelope was rejected: `Schema type 'oneOf' is not supported`. With `strict` unset, the production envelope returned valid output. Keep `strict` unset. Code validation still runs on every output. Turning `strict` on would need a flattened schema without `oneOf`, which is an optional later change. Claude Haiku 5.5 is not yet tested (model agreement pending). |

## 10. Open items

| ID | Item | Decision |
|---|---|---|
| O-1 | Claude Haiku version: no default (D-5). The version is chosen in Phase 3 from eval results. | **Closed.** Confirmed: no default; version chosen in Phase 3 from eval results. |
| O-2 | Same model for Agent 2 and Agent 3, or different models. | **Closed.** Same model for both for now. Can be split later if evals show a benefit. |
| O-3 | Invocation log retention period and log destination (CloudWatch Logs, S3 or both). | **Closed.** CloudWatch Logs only, 14-day retention, metadata only (no prompt or output text). Live in `infra/logging/`. |
| O-4 | Monthly AWS budget. | **Closed.** $20 USD monthly alarm at 80% actual and 100% forecasted. Live in `infra/budgets/`. |
| O-5 | Synthetic data only, or add a redaction / PII layer before real documents. | **Open.** Revisit before any real document is processed. |
| O-6 | Is the US geography boundary acceptable, or must inference stay in one region? | **Closed.** US geography boundary accepted, via the `us.` inference profile. No single-region requirement. The one-region option (Haiku 4.5 on `bedrock-mantle`, Messages API, second adapter) is not needed. The profile's US-only routing set should be confirmed in AWS docs before real documents are processed. (Earlier note: Haiku 5.5 has no in-region option in `us-east-1`, checked against AWS model cards, Dec 3, 2026.) |
| O-7 | Do any SCPs in the target account deny `us-east-2` or `us-west-2`? | **Closed, not applicable.** The account is not in an AWS Organization, so no SCPs apply. Also moot now that O-6 is closed. |

## 11. References

- [Claude Haiku 5.5 model card, Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-haiku-5-5.html)
- [Claude Haiku 4.5 model card, Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-haiku-4-5.html)
- [Claude 3 Haiku model card, Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-3-haiku.html) (end of life in most regions since Sep 10, 2026)
- [Supported Regions and models for inference profiles](https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles-support.html)
