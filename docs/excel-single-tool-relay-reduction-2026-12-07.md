# Minimal-client Excel relay reduction — December 7, 2026

## Measured proxy contribution

The FreeHand prompt-plus-bash payload previously included 740 locally tokenized
relay/catalog tokens and a separate 80-token relay reminder. These counts include
the caller's full tool definition, not just proxy-authored prose. The proxy also
supplies a synthetic local action catalog needed to identify its native transport.
Neither that action catalog nor the server's approximately 17.6k base context was
removed by this change.

For a single function tool in the lean external profile, the relay now uses a
self-contained JSON definition instead of requiring the compact-schema notation
legend. It omits instructions about unrelated custom tools, optional-tool discovery,
Codex planning, and a separate duplicate reminder. All original caller tool descriptions
and parameter constraints remain present. The relay prohibition on native Office,
workbook, web, or connector execution remains explicit, including `run_officejs`.

Local protocol-plus-reminder estimates fell from **820 to 507 tokens**, a reduction
of 313 tokens (38.2%). Multiple-tool, custom-tool, no-tool, and legacy-profile paths
retain their existing behavior. Authentication, native relay decoding, parameter
validation, schema disclosure, and replay logic are unchanged.

## Live Luna verification

Direct authenticated requests to the Excel Responses endpoint used the same account,
external/default profile, model `gpt-6-luna`, FreeHand prompt template, bash definition,
and short user message before and after the change. Responses reported:

| Payload | Input tokens | Cached input |
| --- | ---: | ---: |
| Original single-tool relay | 18,791 | 0 |
| Reduced single-tool relay | 18,474 | 0 |

The upstream-measured saving is **317 context tokens** (1.7% of the original total).
The four-token difference from the local 313-token estimate reflects removing a
separate message and its framing, rather than just removing visible prose.

A separate live request returned a valid bash client-tool call through the native
connector transport. The original parameter schema validated its arguments. A follow-up
request consumed simulated stdout and returned the expected assistant text. No generated
shell command or Office action was executed in this verification. This demonstrates
basic routing and replay, not exhaustive model reliability across arbitrary tasks.

## Validation and rollout

- Repository-virtualenv syntax checks passed for the edited module and new checks.
- 58 targeted unittest checks passed across single-tool prompts, lean-profile behavior,
  deferred tool disclosure, and token-budget behavior.
- Aggregate measurements are in `excel-single-tool-relay-reduction-2026-12-07.json`.
- No FreeHand source/prompt was changed. Existing unrelated worktree changes were preserved.
- The running localhost proxy was not restarted; restart it to load this implementation.
  Live probes constructed requests using the edited module directly.
