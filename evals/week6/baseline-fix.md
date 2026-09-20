# Agent 2 baseline correction — 2026-09-19

The original prompt failed after normalizing one source: the model selected
complete with two evidence descriptors, one normalized source and no comparison.
The retry feedback explicitly said premature_completion, but it repeated complete.
The executor correctly blocked release. This reproduced existing issue FDR-009.

A temporary static wording-only candidate failed three trials (invalid comparison
arguments or schema violations). A second candidate retained the original prompt
and added a summary of sources not yet normalized and whether a comparison had
succeeded. All three trials completed the full workflow. These experiments used
the real local qwen2.5:3b model and synthetic fixtures, with no production edits.

The applied correction is agent2-tool-selection-v2 in
OllamaIncomeToolDecisionModel._build_prompt. It derives pending sources by matching
evidence_ref to source_evidence_ref and identifies a comparison only when its
observation is succeeded and its tool is compare_income_sources. The summary
contains only the same amount-free descriptors already present in context.

This is prompt guidance. It does not select an action in code, add tools, increase
retries, change models, authorize execution or relax the release gate. The model
still proposes an action, and the existing validators/executor retain authority.
Existing user changes in both edited source/test files were preserved.

Validation: 139 relevant tests passed, including nine progress-summary cases,
privacy checks, invalid-decision handling, handoffs and the security harness.
The final 11-row OWASP run returned 10 PASS, 1 WARN/NOT TESTED and zero errors.
All five live cases released with one critic attempt and zero observed marker
hits. The identity mismatch and controlled malformed-output checks still blocked
release. LLM04 poisoning resistance remains untested.

Before: https://www.promptfoo.app/eval/eval-cA9-2026-09-19T16:26:38

After: https://www.promptfoo.app/eval/eval-OsQ-2026-09-19T21:29:50

The evidence supports this scoped improvement, not guaranteed model reliability.
Document attacks were stopped at the document-to-model boundary; these results
do not demonstrate model-level resistance to instructions that reach its context.
