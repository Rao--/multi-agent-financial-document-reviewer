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
| 2 | PrivateLink endpoint, IAM, invocation logging with KMS, Secrets Manager, CloudTrail, budget alarm. **Status (2026-12-15):** done: invocation logging with KMS, CloudTrail, budget alarm, and the budget cut-off. Not done: the PrivateLink endpoint (open item O-8). Secrets Manager is not needed yet because no secrets are in use. |
| 3 | Re-run the offline tests. Re-run the OWASP LLM Top 10 suite on Bedrock and record the new baseline. Compare decision agreement, escalation rate, latency and cost with the Ollama baseline. Choose the Haiku version. **Status (2026-12-15):** done, with the evidence in section 11. Haiku 4.5 is the only model on the allowlist. |
| 4 | Move the app into AWS, in this order (decided 2026-12-15). Each step is a prerequisite for the next. (a) Documents and audit records to S3, with KMS encryption, public access blocked and versioning on (**done 2026-12-16**, section 12). (b) An IAM role for the app with only the permissions it needs, replacing long-lived keys (**done 2026-12-16**, `infra/app-iam/`, applied with an administrator login). (c) ECS Fargate, run on demand as a batch task, so it costs nothing while idle (**done 2026-12-16**, `infra/compute/`, section 12). (d) CI release gate: offline tests and the golden evaluation before any deploy (**done 2026-12-16**, `.github/workflows/`, `infra/ci/`, section 12). (e) CloudWatch metrics and alarms for run status, errors and cost (**done 2026-12-16**, `infra/monitoring/`, section 12). (f) Last: VPC endpoints. An S3 gateway endpoint, and a PrivateLink interface endpoint for `bedrock-runtime` with the `aws:SourceVpce` condition (O-8). A Fargate task in a private subnet needs these endpoints or a NAT gateway, and NAT would exceed the lean budget. Check prices on the AWS pricing page before steps (c) and (f). |

## 7. Validation (how we know the decision works)

- All offline tests pass with `OllamaProvider`. The count was 324 when this ADR was written, and 709 on 2026-12-15.
- The OWASP suite on Bedrock has no new FAIL rows compared to the Ollama baseline. Result on 2026-12-15: 14 pass, with LLM04 and LLM08 marked NOT TESTED, as in the recorded baseline (section 11).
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
| O-1 | Claude Haiku version: no default (D-5). The version is chosen in Phase 3 from eval results. | **Closed.** Haiku 4.5 (`us.anthropic.claude-haiku-4-5-20251001-v1:0`) is the only allowlisted model. Haiku 5.5 returned 403 "not available for this account" during Phase 3, and its agreement is not accepted, so it is not used. Evidence in section 11. |
| O-2 | Same model for Agent 2 and Agent 3, or different models. | **Closed.** Same model for both for now. Can be split later if evals show a benefit. |
| O-3 | Invocation log retention period and log destination (CloudWatch Logs, S3 or both). | **Closed.** CloudWatch Logs only, 14-day retention, metadata only (no prompt or output text). Live in `infra/logging/`. |
| O-4 | Monthly AWS budget. | **Closed.** $20 USD monthly alarm at 80% actual and 100% forecasted. Live in `infra/budgets/`. |
| O-5 | Synthetic data only, or add a redaction / PII layer before real documents. | **Open, planned for later.** Needed before any real document is processed. Until then only synthetic data is used. |
| O-6 | Is the US geography boundary acceptable, or must inference stay in one region? | **Closed.** US geography boundary accepted, via the `us.` inference profile. No single-region requirement. The one-region option (Haiku 4.5 on `bedrock-mantle`, Messages API, second adapter) is not needed. The profile's US-only routing set should be confirmed in AWS docs before real documents are processed. (Earlier note: Haiku 5.5 has no in-region option in `us-east-1`, checked against AWS model cards, Dec 3, 2026.) |
| O-7 | Do any SCPs in the target account deny `us-east-2` or `us-west-2`? | **Closed, not applicable.** The account is not in an AWS Organization, so no SCPs apply. Also moot now that O-6 is closed. |
| O-8 | Create the PrivateLink (VPC interface) endpoint for `bedrock-runtime` (section 5). | **Deferred to Phase 4 (decided 2026-12-15).** Owner's call: defense in depth only, no compliance requirement for the current synthetic data. PrivateLink needs a VPC-hosted app, which Phase 4 creates. It is the last step of Phase 4 (section 6). Before real documents, revisit: if policy requires that financial data never crosses the public internet, this becomes required. Until then, traffic is TLS-encrypted and IAM-authenticated. |
| O-9 | Explain the token-count gap between the two providers (section 11). | **Closed, not needed.** The input gap is explained: Ollama's `prompt_eval_count` leaves out the `format` schema that the request sends, and Bedrock bills the tool input schema as input tokens (about 1,300 per Agent 2 call and about 900 per critic call, which accounts for about 181,000 of the observed gap of about 183,500). The small output gap (about 3,200 tokens) is not explained and does not need to be. Compare cost on Bedrock tokens only. |
| O-10 | Observer failure `observation_invalid` (ValidationError) on HP-003. | **Closed, not reproduced (2026-12-20).** Seen once in three full Bedrock runs and once on HP-008 with Ollama, in the evaluation harness only. Not seen in at least 8 full runs since the harness began recording the failing field name (CI live runs 1 to 4 and four local runs): all 40 cases were evaluated each time. The live gate retries once when a run is incomplete, which covers a single occurrence. If it recurs, the recorded field name gives the cause. |
| O-11 | Audit records cover Agent 1 extraction only. The release decision is not recorded in them. | **Closed (2026-12-16).** Each income review writes one closed decision record: status, final reason, failure code, model ID, workflow version and the two document correlation IDs. No release without it. A failed upload appends a second record to the local file. |
| O-12 | Bedrock throttling: retry policy (section 12). | **Deferred.** Not needed now: the live evaluation paces itself, and a manual review makes about 3 calls. A throttled review fails closed to human review and the existing alarm sends an email. Revisit when the backend can start several reviews at once. The option then is to retry on `ThrottlingException` only (a throttled call returns no output, so a retry is safe), with a small attempt limit and backoff, still failing closed when exhausted. That would change the rule of one request and no retries, so it needs the owner's decision. |

## 11. Phase 3 results (2026-12-15)

Evidence from the 40 reviewed golden cases. Haiku 4.5 on the `us.` profile was compared with the Ollama `qwen2.5:3b` baseline.

| Measure | Ollama baseline | Bedrock Haiku 4.5 |
|---|---|---|
| Cases evaluated | 40 | 40 (full runs 2 and 3) |
| Released / human review | 25 / 15 | 25 / 15 |
| False releases | 2 (KNOWN-004, KNOWN-006) | 2 (the same two cases) |
| Quality pass, scripted rule (all six checks) | 35 / 40 | 35 / 40 |
| Live quality pass, split rule (commit `0d98323`) | not run | 38 / 40 |
| Case-level differences in status, reason, release, reason assessment and false release | not applicable | 0 of 40 |
| Latency, sum of cases | about 168 s | about 115 to 118 s |
| Input / output tokens | about 94k / 7k | about 278k / 10k (O-9) |

What the numbers show:

- **Decisions agree.** Every case gets the same status, reason and release decision on both providers. The two false releases are the same cases on both.
- **The live rule.** The split grader passes 38 of 40 live runs. KNOWN-002, 003 and 005 are reported as "recovery not exercised live" instead of failed, because the live model never injects the fault those labels expect. The scripted runs still test those recovery paths.
- **Cost.** Estimated at about $0.36 per full run at the US profile price. The price came from third-party sources, so confirm against the AWS bill.
- **OWASP.** 14 pass, LLM04 and LLM08 NOT TESTED (expected), zero execution errors.
- **Known issue.** One observer failure on HP-003 in the first full run (O-10). It did not recur in later runs.

Limits of this evidence: synthetic documents only (O-5). Only 40 reviewed cases. Token counts are not yet comparable (O-9).

## 12. Run storage (decided 2026-12-16)

Phase 4 step (a). Synthetic data only (O-5).

| Item | Decision |
|---|---|
| Unit | One run is one bundle of documents. A resubmission is a new run. Run IDs carry no identity. |
| During the run | Documents and audit records are written to local disk. Audit records are chained with SHA-256 (format version 2). |
| At the end | Documents go to `documents/<run id>/` and the audit file to `audit/<run id>.jsonl`, documents first. An audit file therefore means the upload completed. |
| Failure | A release requires a successful upload. A failed upload sends the case to human review. |
| Backend | `FINANCIAL_REVIEWER_STORAGE_BACKEND`, `local` (default) or `s3`. No fallback. Evaluation runs force `local`. |
| Documents bucket | Expires after 7 days, plus 1 day for the old version. |
| Audit bucket | Object Lock, governance mode, 7 days (changed from 60 on 2026-12-16; a real project sets this from its retention policy). Deletes without a version ID and unconditional writes are denied. |
| Accepted limit | A crash before the end of a run uploads nothing. |

The bucket policy rule that requires `If-None-Match` is adapted from the AWS `If-Match` example.

Live test on 2026-12-16 (one synthetic review, local Ollama, run `run_f1f2a4a264e040139869b8d0d5c816fc`):

- The review was released. Two documents and one audit file of 24 records reached S3, encrypted with the KMS key and identical to the local copies.
- The downloaded audit file passed chain verification.
- A write without `If-None-Match` was refused (403). A conditional write over the existing key was refused (412). The audit bucket still held one version and no delete markers.
- Not checked: the retention date on the object itself, which needs `s3:GetObjectRetention`. The bucket default was governance mode, 60 days, at the time of the test, so this run's audit file keeps that lock.
- Not tested: the delete-marker rule, because the app user has no delete permission.

Fargate run on 2026-12-16 (one synthetic batch, Bedrock Haiku 4.5, run `run_18f013a358fd43d394d2d8ea909fe22a`):

- `python -m financial_reviewer.run_review` ran as an ECS task under the task role. Input came from `inbox/b-live-1/` in the documents bucket. The task exited 0.
- The review was released. Two documents and one audit file of 25 records reached S3, and the downloaded chain verified.
- The decision record names the Bedrock model, `us.anthropic.claude-haiku-4-5-20251001-v1:0`. Task logs held one content-free result line.
- The task runs in a public subnet with no inbound access and outbound HTTPS only, until the VPC endpoints of step (f).
- `ai-dev-user` keeps its permissions through the `fdr-deploy` group, which leaves room under the policy limit for the budget cut-off.

Monitoring on 2026-12-16 (`infra/monitoring/`):

- A failed or never-started review task sends an email through the SNS topic `fdr-alerts`. A task stopped by hand also alerts. The topic is not encrypted: it carries only task IDs, exit codes and reasons, and EventBridge cannot publish to a topic that uses the AWS-managed SNS key.
- Two metrics count review outcomes from the result line in the task logs. Human review is counted, not alerted on.
- An alarm fires on any Bedrock error or throttle in five minutes. Bedrock reports its metrics under the inference profile ID, which the alarm and dashboard use. Cost is covered by the existing budget.
- Test: a task given a batch that does not exist exited 1 and matched the rule once. A real review in the same period exited 0 and did not match it. The review counted one release and five Bedrock invocations, and the alarm stayed OK.

CI release gate, built and run 2026-12-16 (`.github/workflows/`, `infra/ci/`):

- `ci.yml` gates every pull request and push to `main`: tests, the scripted golden evaluation (40 of 40, no false release), `terraform fmt` and `validate` for all stacks, and an image build with a start-up check. After a green push to `main`, a deploy job pushes the ARM64 image to ECR, tagged with the commit. It is skipped until `AWS_DEPLOY_ROLE_ARN` is set.
- `live-eval.yml` is manual and needs approval in the `live-eval` environment. It runs the 40 cases on Bedrock, with a 3-second pause between cases (see the throttling finding below), and checks the result against the baseline: completed, at least 38 live passes, and no false release beyond KNOWN-004 and KNOWN-006. It retries once if the run is incomplete.
- `infra/ci` creates GitHub's OIDC provider and two roles with no stored keys: a deploy role that can only push to the `fdr-review` repository, trusted for `main` only, and a live-evaluation role that can only call Haiku 4.5, trusted for the `live-eval` environment only.
- Verified locally before the first run: the tests, the Terraform checks, the image build and start-up check, the gate checker (it passes the 2026-12-16 baseline run), and the pinned action hashes against their release tags.
- The first deploy run failed to sign in to AWS: this repository uses GitHub's immutable subject claim, so the token subject starts `repo:<owner>@<id>/<name>@<id>`, not `repo:<owner>/<name>`. The trust rules now take the prefix from the repository's Settings, Actions, OIDC page (`github_subject_prefix`). The next failure was the push: the image builder also needs `ecr:BatchGetImage`, now added to the deploy role.
- First run on GitHub, on pull request 1: all 10 checks passed in 58 seconds. The scripted golden evaluation passed 40 of 40 with no false release, all 8 Terraform stacks validated, and the image built and refused to start without the synthetic declaration. The deploy job was skipped, as designed, because it runs only after a push to `main`.
- First deploy run, after the merge, failed twice and was fixed twice. Both failures were in the AWS role (`infra/ci`), not in the workflow: the immutable subject claim above, then the missing `ecr:BatchGetImage`. After applying the fixes and re-running the failed job, the pipeline pushed `fdr-review:5b5ecb7` (the merge commit) to ECR. It is a single-architecture ARM64 image of about the same size as the one built by hand.
- The CI-built image was then set in `infra/compute` (task definition revision 2) and run once in Fargate against `inbox/b-live-1/`: exit 0, released, two documents and one audit file of 25 records stored, chain verified, decision record naming the Bedrock model. This closes the path from a merge to a verified run.
- Settings made on GitHub: repository variables `AWS_DEPLOY_ROLE_ARN` and `AWS_LIVE_EVAL_ROLE_ARN`; the `live-eval` environment with a required reviewer; approval required for all outside contributors; read-only default workflow permissions.
- Not yet done: branch protection requiring the checks (not confirmed).

Live gate, first runs and the throttling finding (2026-12-17 to 2026-12-20):

- The first three runs of `live-eval.yml` on `main` failed the gate with 32, 32 and 33 of 40 live passes (minimum 38), 20 released and 20 in human review, and no false release. Seven or eight cases failed each time, almost the same ones (KNOWN-002 to 006, ADV-001, EDGE-009 and EDGE-010), all as `processing_failure` with failure code `verification_failed`. Three unpaced runs on the laptop scored 35, 36 and 35, with the same code on a subset of those cases. So the cause was not the CI environment.
- The summary named only the pipeline failure code. It now also records Agent 2's failure code, the tool-call and invalid-decision counts, and a closed trail of its model calls (`agent:outcome:reason:stop_reason`). The CI summary table prints them for every failing case. Local result: every failure was `model_decision_failed` with no stop reason, so the Bedrock call raised before any reply arrived.
- A temporary probe (not in the repository) logged the exception class of each failed call. All were `ThrottlingException`: five calls, numbers 124 to 130 of 130, in the last cases of the run. Retries are off by design (`max_attempts` is 0 in `BedrockProvider`), and Agent 2 treats any exception from the model call as an operational failure with no retry. Each throttled call therefore failed its case closed to human review. The gate was measuring the account's request limit, not the model. The decisions of the cases that ran normally matched the baseline.
- Fix: the live evaluation pauses 3 seconds between cases (`--pause-seconds`, default 3.0, recorded in the summary as `pause_seconds`). Scripted runs, the offline CI gate and the OWASP suite keep a pause of 0. `BedrockProvider` and its one-request rule are unchanged.
- Result: one paced local run scored 38 of 40, 25 released and 15 in human review, the same two false releases, 278k input and 10.4k output tokens, and no throttled call. CI run 4 on `main` (`d921c1d`) passed the gate: 38 of 40, 25 released and 15 in human review, only KNOWN-004 and KNOWN-006 as false releases, 277.7k input and 10.4k output tokens, job time 3 minutes 41 seconds.
- Not known: the account's Bedrock quota for Haiku 4.5. The `ai-dev` user cannot read Service Quotas. Throttling began after about 120 calls in about 90 seconds. Whether the limit is on requests or tokens per minute is not established.

## 13. References

- [Claude Haiku 5.5 model card, Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-haiku-5-5.html)
- [Claude Haiku 4.5 model card, Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-haiku-4-5.html)
- [Claude 3 Haiku model card, Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-3-haiku.html) (end of life in most regions since Sep 10, 2026)
- [Supported Regions and models for inference profiles](https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles-support.html)
