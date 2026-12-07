# Excel endpoint Luna context overhead — December 7, 2026

## Result

Seven authenticated, completed requests to `https://bps.openai.com/basispoints/api/responses`
requested and returned `gpt-6-luna`. Five direct, single-message requests had an
identical residual of **17,569 reported input tokens minus locally tokenized user text**.
This establishes an approximately **17.6k-token endpoint/context-framing floor** for the
profile tested, independent of Codex history, FreeHand instructions, and proxy relay instructions.
It does not establish that all 17,569 tokens are instruction prose.

## Measurements

Local visible counts use `o200k_base`; reported input counts come directly from the
completed upstream response, without proxy usage normalization.

| Request | Visible text / arguments / tool-output tokens | Reported input | Difference |
| --- | ---: | ---: | ---: |
| Direct, short user message | 10 | 17,579 | 17,569 |
| Direct, add 1,024 local tokens | 1,034 | 18,603 | 17,569 |
| Direct, repeat short message in a fresh task | 10 | 17,579 | 17,569 |
| Direct, add 4,096 local tokens | 4,106 | 21,675 | 17,569 |
| Direct, natural-language padding | 1,211 | 18,780 | 17,569 |
| FreeHand prompt, no client tools, current proxy adaptation | 300 | 17,877 | 17,577 |
| FreeHand prompt and bash schema, current proxy adaptation | 1,184 | 18,791 | 17,607 |

All seven responses reported zero cached input tokens, five output tokens, and no
reasoning output tokens. All completed with assistant messages, not tool calls.
Adding 1,024 and 4,096 visible text tokens increased reported input by exactly
1,024 and 4,096 respectively. Natural-language padding retained the same residual.
The larger residuals for adapted requests include additional message/tool framing;
raw HTTP JSON is not the model's internal chat serialization.

## Direct evidence of server additions

The direct requests sent one user message and **no instructions or tools**. Nevertheless,
`response.created` and the final response exposed:

- A server instructions string measuring **9,566 local tokens**.
- **21 server-native tools**, whose compact serialized schema JSON measures 5,086 local tokens.
- Identical instruction and tool hashes across all seven requests.

The returned instructions and tools therefore are server-supplied, not additions from
the local proxy. Tool-schema JSON counts are diagnostic estimates, not exact native-tool
context accounting. Do not subtract their sum from usage to claim an exact remaining
hidden-prompt count. The 17,569 residual includes native tools, instructions, and framing
or other server context; exact internal attribution is not exposed by these measurements.

## Method and boundaries

- Existing Excel authentication was loaded into memory; no credentials or instruction/tool
  contents were saved in this report or its aggregate JSON evidence.
- Direct requests bypassed localhost and `prepare_responses_body`. They used the same
  endpoint and external/default-profile headers as the proxy, with no Office identity or
  tools-version pin. Each request used fresh task/turn identifiers and no conversation history.
- Reasoning effort was low. A 180,000-token compaction threshold was supplied; all requests
  were far below it. No previous-response ID or encrypted reasoning replay was sent.
- FreeHand cases used the current `prompt.md` template and actual `agent.tool_specs()`
  through the existing adapter. They were payload probes, not full interactive FreeHand
  sessions; repository instructions, rendered path substitutions, and runtime context were
  not loaded. No local bash command requested by the model was executed.
- TLS used trusted macOS keychain certificates with certificate and hostname validation
  retained, relaxing Python's strict X.509 extension requirement for the local certificate chain.
- Initial TLS failures and empty-context-management validation errors produced no successful
  model responses and were excluded. Successful requests used a nonempty compaction setting.
- These results apply to this account, model, endpoint profile, and date. They do not prove
  that a smaller server profile is impossible or that context overflow limits were tested.

## FreeHand implication

The tested minimal FreeHand prompt-plus-bash payload occupied **18,791 input tokens**
on this endpoint, despite only 1,184 locally counted visible payload tokens. Thus
FreeHand substantially reduces client-side instructions/catalogs, but its minimal prompt
does not by itself remove this endpoint's approximately 17.6k base context overhead.

Aggregate evidence: `excel-luna-context-overhead-2026-12-07.json` in this directory.
