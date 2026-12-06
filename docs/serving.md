# HTTP serving

`ninfer-serve` exposes OpenAI- and Anthropic-compatible HTTP endpoints over one NInfer Engine.
The Engine can execute locally or across a configured pair of Sparks; clients use the same HTTP
endpoint and request formats. Supported models and deployments are listed in the
[README](../README.md#supported-models-and-deployments).

## Start the server

Choose a [deployment configuration](../examples/configs/), edit its paths and network settings,
and launch it on the coordinator:

```bash
./build/rtx5090-release/apps/ninfer-serve --config ninfer.local.toml
```

Use `build/dgx-spark-release/apps/ninfer-serve` on Spark. Dual-node deployments automatically start
local and remote workers; see [distributed launch](startup-configuration.md#distributed-deployment).
A minimal command without a file is:

```bash
./build/rtx5090-release/apps/ninfer-serve models/qwen3_8_27b_nvfp4.ninfer \
  --host 127.0.0.1 --port 8080 --max-context 8192 --kv-dtype fp8
```

`max_context` limits each request. The separate Context byte pool is shared by KV and continuation
state, with capacity reported at startup. See [resource controls](startup-configuration.md#context-and-memory).

The public model ID defaults to the artifact's `metadata.name`, falling back to its architecture
name. `--model-id` overrides that HTTP alias without changing model execution. Use the advertised
ID in requests; `GET /v1/models` returns it.

Enable `--vision` at startup for image/video requests. Without it, media generation and media
counting requests return HTTP 400 `vision_disabled`. Select a speculative backend with
`--spec mtp|dflash|dflash2|dspark` and `--draft-tokens`; `--proposal-head optimized` loads the additional
head when available (DSpark uses `--proposal-head full`). Serve defaults to adaptive verification length. Use `--spec-length-policy fixed`
to skip speculative cost calibration and use the fixed window subject to request and capacity limits.
Components omitted at startup cannot be enabled by a later HTTP request.
The [CLI guide](cli.md#speculative-decoding) describes backend and head differences across models.

Qwen, GLM and Inkling-2-Mini use the same protocol surfaces with their own templates and output decoders.
In particular, GLM supports `low/high/max` reasoning effort and requires thinking to remain enabled,
while Inkling-2-Mini supports `none/minimal/low/medium/high/xhigh/max` (or numeric `[0.0, 0.99]` in
`chat_template_kwargs`) and image-only Vision.
See [thinking options](cli.md#thinking-and-sampling) before copying model-specific request settings.

## Endpoints

| Method and path | Behavior |
|---|---|
| `POST /v1/decision` (`/decision`) | finite-schema decisions; registered only with `--jev` |
| `POST /v1/systemone` | TypeSafe-shaped questions over the same decision engine; requires `--jev` |
| `GET /health` | Engine readiness |
| `GET /metrics` | Prometheus counters, gauges and latency histograms |
| `GET /monitor/info` | Instance identity, effective configuration, topology and startup resources |
| `GET /monitor/snapshot` | Published Engine/Service counters, resources and current request observations |
| `GET /monitor/events` | Live monitoring events over SSE |
| `GET /v1/models` | configured OpenAI model alias and effective `max_model_len` |
| `GET /v1/models/{id}` | lookup of the configured alias and effective `max_model_len` |
| `POST /v1/chat/completions` | OpenAI-style chat generation |
| `POST /v1/responses` | OpenAI Responses Core generation, state, typed Items, and SSE |
| `POST /v1/responses/input_tokens` | Responses prompt-token count without generation |
| `GET /v1/responses/{id}` | retrieve a locally stored terminal Response |
| `DELETE /v1/responses/{id}` | delete a locally stored Response |
| `GET /v1/responses/{id}/input_items` | list that Response's normalized input Items |
| `POST /v1/messages` | Anthropic-style message generation |
| `POST /v1/messages/count_tokens` | checkpoint-native expanded input-token count |

`GET /health` returns HTTP 200 with `{"status":"ok"}` while the Engine can accept work. After an
Engine-wide failure it returns HTTP 503 with `{"status":"unavailable"}`. Temporary queue
saturation does not make the Engine unavailable. The endpoint remains unauthenticated.

Every OpenAI-compatible response carries a unique `x-request-id` header, including streaming and
error responses. Anthropic endpoints use their separate `request-id` contract.

All three generation SSE endpoints emit the standard `: keep-alive` comment after five seconds
without a protocol event. The comment is transport-only: SSE clients ignore it, and it does not
change generated text, event ordering, usage, stored Responses, or request logs. On Linux, accepted
connections also use TCP keepalive and a 15-second `TCP_USER_TIMEOUT`; together with the heartbeat,
a dead or unacknowledging peer is normally cancelled within about 20 seconds, including while the
request is waiting or prefilling. A peer whose TCP stack remains connected and acknowledges data
cannot be distinguished from a reading application; proxies must close their upstream NInfer
connection when the downstream client disappears.

## Parallel decisions: Jev

The decision backend supports Qwen3.5 Dense/MoE architectures, including Qwen3.8-27B.
Qwen4Exp inference currently runs without `--jev`.

Add `--jev` to the existing serving command to register `/v1/decision`, `/decision`
and `/v1/systemone`. The normal build/Docker image contains these routes; no separate
service or model is needed. Without the flag the routes are absent. Authentication,
CORS, request IDs, payload bounds and disconnect handling follow the existing server.
Responses use `Cache-Control: no-store`. These endpoints accept text, not images.
Decision StateImages and KV pages use the shared `--context-capacity` allocator on demand.
Branch scratch and private execution tables fit inside the existing workspace; `--jev`
leaves the native Device reservation unchanged.

```bash
curl http://127.0.0.1:8080/v1/decision \
  -H 'Content-Type: application/json' --data-binary @examples/decision/support.json
```

### Request and response

| Member | Contract |
|---|---|
| `model` | Optional resident model alias |
| `instructions` | Optional text policy; at most 1 MiB |
| `contexts` | 1–256 strings, at most 1 MiB combined; results preserve order |
| `schema` | 1–32 independent fields, compact or JSON Schema `properties` |
| `mode` | `auto` (default), `tree`, or `greedy` |
| `tree_max` | Auto-mode exhaustive-domain threshold, 1–255; default 128 |
| `cache_prompt` | Reuse a retained exact root; false rebuilds it once, preserving within-request sharing; default true |

Compact fields require a description; JSON Schema descriptions are optional. All declared
fields are returned regardless of `required`. Field names and choice labels are limited
to 4096 bytes; the compiled catalogue is limited to 1 MiB.

| Field | Finite domain |
|---|---|
| `boolean` | true / false |
| `enum` (`choice`, `selection`) | `choices` or `enum`, 1–255 distinct strings; JSON Schema string enums also work |
| `integer` | Inclusive signed-64-bit minimum/maximum, at most 255 values |
| `number` | Inclusive minimum/maximum and positive step, both endpoints on the grid, at most 255 values and nine decimal places; integer inputs must convert to double without loss |

JSON Schema `multipleOf` additionally requires a zero-aligned grid. Numeric fields accept
`aggregate` (or `x-aggregate`): mode, median or mean. Mean is projected to the nearest
allowed value, ties to the earlier/lower value. Mean/median require exhaustive tree mode;
explicit greedy aggregation is rejected. Unsupported keywords, conflicting aliases, nested
domains, arbitrary strings and integer strides are rejected rather than approximated.

Responses contain `object: "decision"`, `results[]`, `usage` and `timings`. Each result
contains the typed `decision`, per-field `value/probability/scored_nodes/tree`, and usage.
Tree-scored numeric fields also include `interval_p10_p90`.

The artifact template/tokenizer encodes complete field/value continuations. Tree scoring
normalizes logits over allowed next tokens and multiplies path probabilities; greedy mode
follows the best edge and need not find the highest-probability leaf. Singleton fields need
no scoring. Fields cannot see sibling answers. Probabilities are conditional on the supplied
options, not calibrated truth estimates. Applications own thresholds and follow-up actions.

### Execution and accounting

Decisions use the resident target head, not MTP/DFlash proposal heads. Startup reservation,
chat lanes, automatic KV sizing and graph budgets are unchanged. Temporary execution buffers
overlay existing general workspace; free native state slots and shared KV pages bound batch
capacity. Occupied chat/checkpoint state is not evicted. Up to eight contexts and finite-trie
divergences are compiled together; actual row batches may be smaller. This is bounded
shared-prefix execution, not one kernel for an arbitrary request.

An exact-root cache retains decision-owned pages/state until reuse or the next chat boundary.
`cache_prompt: false` discards the previous root at the first scoring call, then shares the
fresh prefix across this request's branches and later rounds. The rebuilt root may be retained
for a subsequent request. `--no-prefix-reuse` disables retained reads and writes for both chat
and decisions, but branches within a scoring call still share work. Optional retention is
dropped under pressure before rejecting work.
No input truncation or request-time Device allocation is used. Insufficient workspace, fewer
than three free state slots, or insufficient shared KV capacity returns `429 server_overloaded`.

HTTP decision admission permits 17 outstanding requests including response delivery; the GPU
queue permits 16 waiting scoring transactions. Decisions do not consume chat's admission
budget or lanes, but an admitted scoring transaction is nonpreemptive and can delay chat.
With `--jev`, the bounded HTTP transport queue covers both admission budgets, with one
additional worker for health checks and admission errors. Without it, transport sizing is unchanged.
`--pending-timeout-ms` bounds each preparation/admission, not total admitted GPU runtime.
Disconnect cancellation is checked between bounded prefix/branch units.

`prompt_tokens` sums scored-branch prompt lengths and equals `cached_tokens + computed_tokens`.
Here `cached_tokens` includes within-request sharing, even with `cache_prompt: false`.
Physical padding is excluded. `context_tokens` measures the shared-static-to-field-trunk span;
`scored_rows` counts divergent prompts. Timing `rounds` counts logical rounds,
`forward_batches` counts backbone traversals including prefix chunks, and `largest_batch`
reports actual row width. `prefill_ms` includes native projection/readback;
`scoring_ms` is the remaining wall time including preparation, queueing and assembly.
`total_ms` and `per_decision_ms` cover the native decision call, not HTTP or isolated kernels.
Generation throughput logs do not measure decision throughput; use response/client timings.

## System One compatibility

`POST /v1/systemone` accepts `state`, `questions` and optional resident `model`.
See [example request](../examples/decision/systemone.json).

| Question | Criteria | Answer |
|---|---|---|
| `noul` | Optional true/false descriptions | `noul = P(true)`, no confidence field |
| `choice` | 1–255 named options | Argmax choice, full probabilities, confidence |
| `score` | 1–10 ordered levels | Unrounded probability-weighted level, legend, probabilities, confidence |

State, optional instructions and descriptions accept string/object/array/null entries.
SystemOne accepts a single gzip (also x-gzip), zstd or deflate content coding. The smaller of
32 MiB and the configured HTTP body limit applies to both transmitted and decoded bytes.
An array is one state, not a request batch. Requests allow 1–32 questions and 1 MiB combined
serialized state/rubrics; IDs and labels must be nonempty and at most 4096 bytes.
Invalid shapes return 422; malformed JSON and runtime errors use NInfer's existing errors.
The normal model context ceiling still applies without silent splitting.

Caller IDs and sibling questions are excluded from a question's model input. One question
puts the stable rubric before state for cross-request reuse; multiple questions share a
state prefix followed by isolated rubrics. Changing layouts can change scores. This caches
prefix state, not answers or API-shape conversions. SystemOne always scores full distributions.

Confidence follows [TypeSafe's formulas](https://docs.typesafe.ai/confidence): Choice uses
`(max(p)*n-1)/(n-1)` (singleton 1); Score uses
`max(0,1-sum(p[i]*abs(i-mode))/mean(abs(i-(n-1)/2)))`, selecting the first maximum as mode.
These measure concentration, not the accuracy/calibration of the hosted Jev model.

Responses contain `model`, named `answers`, and `usage`. Input tokens use native
scored-branch accounting; output tokens are zero because no completion is generated.
Use the server origin as the SDK base URL and its resident alias as the model. The SDK's
timeouts/retries remain client features. `x-typesafe-request-id` accompanies `x-request-id`.
This adapts inference shapes, not hosted model discovery, billing, quotas or unknown options;
`/v1/models` remains OpenAI-shaped. Some SDKs reject nullable entries before sending.
Qualification commands and limitations are in [Tests](../tests/README.md#decision-engine).

## OpenAI Chat Completions

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [
      {"role": "system", "content": "Answer concisely."},
      {"role": "user", "content": "What is speculative decoding?"}
    ],
    "max_tokens": 128
  }'
```

The endpoint supports:

- `system`, `developer`, `user`, `assistant`, and `tool` history, plus legacy `function` history;
- string content and ordered text/refusal parts; adjacent parts are preserved without inserted
  separators, and empty wire content remains an empty turn;
- User `image_url` parts, tool-result `image_url` parts used by compatible clients, and the User
  `video_url` extension using HTTP(S) or data URIs; image detail is omitted or `auto`;
- nonnegative `max_completion_tokens` and the legacy `max_tokens` spelling; zero performs prompt
  processing without generation;
- `temperature`, `top_p`, presence/frequency penalties, and signed integer `seed`;
- the compatible `top_k` (`0..20`) and `min_p` (`0..1`) sampler extensions;
- up to four non-empty stop strings, applied to both reasoning and answer output;
- `n:1`, text-only `modalities`, and `response_format: {"type":"text"}`;
- non-streaming responses and server-sent event streams;
- `stream_options.include_usage`;
- llama.cpp-compatible terminal `timings`, plus opt-in `timings_per_token` and
  streaming `return_progress` observations;
- function tools, optional `strict:true` argument schemas, `tool_choice` `auto`/`none`/`required`,
  named selection, `allowed_tools`, and `parallel_tool_calls`; assistant tool-call history,
  tool-result messages, and legacy function-call history;
- the top-level `reasoning_effort` field;
- `enable_thinking` and `preserve_thinking`, either at top level or in
  `chat_template_kwargs`;
- Assistant `reasoning_content` and `reasoning` history aliases.

Options whose observable behavior the Engine cannot provide are rejected when they request that
behavior. This includes nonzero `logit_bias`, requested log probabilities,
audio/file input or audio output, explicit low/high image detail, web search,
moderation, low/high verbosity, stored Chat Completions, and non-empty legacy `functions`.
Each capability rejection identifies the affected field and the guarantee NInfer cannot provide.

JSON mode and JSON Schema use the standard protocol fields:

| Endpoint | Field |
|---|---|
| Chat Completions | `response_format: {"type":"json_object"}` or `{"type":"json_schema","json_schema":{"name":"answer","schema":{...},"strict":true}}` |
| Responses | `text.format: {"type":"json_object"}` or `{"type":"json_schema","name":"answer","schema":{...},"strict":true}` |
| Anthropic Messages | `output_config.format: {"type":"json_schema","schema":{...}}` |

`json_object` requires an object root. Schema mode follows the supplied root type and enforces the
[supported assertions](../src/text/json_schema.cpp), including when
`strict` is omitted or false. Unsupported assertions return HTTP 400 before generation. OpenAI
errors distinguish `invalid_json_schema`, `unsupported_json_schema` and `unsatisfiable_json_schema`;
`param` identifies the request field followed by the schema JSON Pointer. Anthropic uses its
`invalid_request_error` envelope with the schema location in the message. Responses echoes the
selected `text.format` in aggregate responses and SSE response objects.

JSON output permits whitespace and emits declared properties in schema order. State the desired content in the
prompt; the schema is not inserted into it. Only one output constraint may be supplied.

Schemas support positional arrays (`prefixItems` plus tail `items`) and inclusive/exclusive
`number` ranges. Bounded numbers use exact int64 integers or finite binary64-compatible decimal
and scientific notation with up to 17 significant digits. Bounds must retain their value when the
schema is parsed; numbers requiring greater precision receive `unsupported_json_schema`.
These capabilities also apply to strict tool parameters.

GBNF, choice and regex are available through the NInfer extension `structured_outputs`
on Chat Completions, Responses and Anthropic Messages. Supply exactly one member:

```json
{"structured_outputs": {"grammar": "root ::= \"yes\" | \"no\""}}
```

```json
{"structured_outputs": {"choice": ["positive", "neutral", "negative"]}}
```

```json
{"structured_outputs": {"regex": "(BUG|TASK)-[0-9]{4}"}}
```

Choice returns one literal string, preserving case and whitespace. The list must be nonempty;
duplicate entries have no extra weight, and an empty-string entry permits empty content.
Regex matches the complete content. It supports character classes, groups, alternatives and
repetition; `.` excludes line terminators, `\d`/`\w` use ASCII ranges, and `\s` includes Unicode
whitespace. Empty regex permits only empty content. Anchors are supported at the ends of top-level
alternatives. Lookaround, backreferences, word boundaries, Unicode properties, flags and unknown
escapes return HTTP 400. See the [language implementation](../src/text/grammar.cpp).
Invalid choices and regexes use `invalid_choice` and `invalid_regex`, with the request field in `param`.

These constraints apply to answer content; thinking is separate. GBNF supports recursive rules,
Unicode and repetition. All modes support streaming and all speculative backends. For assistant
continuation, the grammar covers the existing assistant content plus the generated suffix.
Completion uses the model's EOS tokens; output limits and cancellation can produce an incomplete answer. JSON modes can be combined with
active tools; GBNF, choice and regex require no active tools or `tool_choice:"none"`.
Output constraints reject custom stops. OpenAI errors use
`invalid_grammar` for invalid grammars and `constraint_dead_end` for a reachable prefix without a
legal next token. Anthropic reports these through its `invalid_request_error` envelope.
The `grammar` and `guided_*` aliases are not accepted.

Constrained responses include a NInfer `constraint` observation. `branch` is `undecided`, `content`,
or `tools`; `complete` means the committed language can end, and `terminated` means it accepted EOS.
A complete JSON value can therefore have `complete:true`, `terminated:false` and a length finish
reason. The observation also includes `cache` (`hit`, `built`, `waited`), `mask_positions`,
`mask_upload_bytes`, and `timings_seconds` for preparation, CPU mask work and matcher work.
These times are parts of existing request time and can overlap GPU execution.
Streaming sends the observation once: the Chat finish/usage chunk, the Responses terminal response
object, or Anthropic `message_delta`. Unconstrained responses omit it.

Semantically neutral fields do not make an otherwise executable request fail. All-zero
`logit_bias`, `logprobs:false`, `top_logprobs:0`, `verbosity:"medium"`, empty legacy tool controls,
text-only `audio` configuration, and `prediction` are accepted without changing Engine execution.
Metadata, user/safety identifiers, service-tier and prompt-cache hints are likewise advisory.
Unknown top-level fields are ignored.

A string `name` on a `tool` message is accepted as an ignored, output-neutral compatibility
extension for clients that mirror the function name onto tool results. It does not participate in
tool identity, prompt rendering, or output. Non-string values are malformed; non-empty names on
other message roles remain unsupported because they carry participant identity that the loaded chat
template cannot represent.

For commonly generated OpenAI-compatible payloads, `repetition_penalty` is accepted only at its
neutral value `1`, and `mm_processor_kwargs` when empty or containing only null values. String-form
image/video URLs are also accepted.

Malformed protocol values return field-specific HTTP 400 errors. Invalid media sources, bytes, or
decoded content use `invalid_media`; remote fetch and timeout failures retain their dedicated
server-error codes. Failures in the normalized prompt contract use `invalid_prompt`; typed capacity
and availability failures retain their dedicated codes. Internal invariant failures are not
relabeled as client input errors.

The request `model` must equal the public model ID: the artifact `metadata.name` by default
(falling back to its architecture name when absent), or the explicit `--model-id` override.
Reasoning is returned separately as `reasoning_content`; answer text remains in `content`.

For non-strict tools, a direct parameter `type`, or an `anyOf`/`oneOf` composed entirely of
explicit primitive types, selects the parameter encoding before generation. String-admitting hints
use raw text, including empty strings, with incremental JSON escaping. Explicit non-string hints
use JSON value text and stream without changing numeric lexemes or object member order. The JSON
codec uses the existing tool representation domain, including finite numbers and Unicode scalars. Basic
constraints enforce JSON syntax, not the hinted type: an integer hint can produce `"tomorrow"`,
which remains a string with a schema-mismatch diagnostic. Bare non-JSON text, empty JSON blocks,
and non-JSON booleans such as `True` are not repaired or omitted.

Unknown names and unsupported type hints use parameter-buffered inference: trim outer format
whitespace, retain valid JSON text, otherwise encode it as a string. An opening `{`, `[` or `"`
does not commit an inferred parameter to JSON before its delimiter. These ambiguous parameters can
still have parameter-sized output delays. NInfer does not apply defaults, enforce required fields,
or perform recursive JSON Schema validation on this non-strict route.

On Qwen's unconstrained route, string parameters preserve function/tool-call markers and balanced nested
`<parameter=...>...</parameter>` text as value bytes. The Qwen wire format has no delimiter escape,
so an unmatched nested parameter opener or a standalone `</parameter>` cannot be represented
unambiguously. After a declared function header has started, malformed structure fails that request
with `invalid_tool_output`; earlier tool events are never retracted into ordinary content.
An unrecognized Qwen header on the free-generation route can still be returned as text.
GLM uses `<tool_call>`, `<arg_key>` and `<arg_value>` framing. Its raw argument values end at
`</arg_value>`. Inkling-2-Mini uses `<|content_invoke_tool_json|>` JSON blocks terminated by
`<|end_message|>`. Clients continue to send and receive protocol tool objects, not these model markers.

### Tool constraints

The three protocols share these tool-selection semantics; each model supplies its own framing and argument codec:

| Choice | Generated calls |
|---|---|
| `auto` | Text or calls; zero to many |
| `none` | No tool calls; declarations remain in the prompt |
| OpenAI `required` / Anthropic `any` | One or more calls |
| OpenAI named function | Exactly one call to that function |
| Anthropic named `tool` | One or more calls to that tool |
| OpenAI `parallel_tool_calls:false` / Anthropic `disable_parallel_tool_use:true` | At most one call; exactly one when a call is required |

OpenAI `allowed_tools` supports `auto` and `required`. Selection changes generation permissions,
while all declarations retain their original order in the prompt. Requests with tools enable
**basic structural constraints by default**, including ordinary `auto` calls without `strict`.
The model can answer normally or start a tool call; a call must use the model's tool framing and a
declared function name.

Non-strict parameter names and order remain open. Encoding hints do not enable strict schema
assertions, so open objects, root unions, and unsupported assertions remain usable. Each call's
top-level parameter names are unique: repeated names are excluded during sampling, including
speculative lookahead. Different calls can reuse the same names. Previously published values are
never overwritten.
`strict:true` additionally enforces the parameter contract below.

Top-level `tool_constraints:"auto"` opts into request-driven constraints: ordinary non-strict
`tool_choice:"auto"` then uses free generation. Strict tools, selection/count restrictions, and
`tool_choice:"none"` still enforce their requirements. `tool_constraints:"basic"` is the default.

With JSON object/schema output, `auto` permits either a JSON answer or a complete tool-call sequence.
Required/named choices permit calls for that turn; after supplying the tool result, use `auto` for
the final JSON answer. `none` permits only JSON. The JSON schema is validated on every turn.
This combination enforces tool framing even with `tool_constraints:"auto"`; `strict` continues to
control argument-value validation. Tool markers inside JSON strings remain ordinary string data.

A function's `strict:true` also constrains its argument values against its schema. Its parameter
root must reduce to a `type:"object"` schema with `additionalProperties:false`, including supported
`allOf` and local-reference combinations.
Properties are emitted in declaration order; optional properties may be omitted. Root
const/enum/unions are not supported. Values use the supported JSON Schema subset described above.
Top-level pure string parameters use raw text and preserve whitespace. Other values use JSON;
a top-level string/non-string union (such as string/null) is rejected because the model parameter
codec must select one representation. Such unions inside JSON objects or arrays are supported.
Raw values cannot contain the model's terminating delimiter: `\n</parameter>` for Qwen or
`</arg_value>` for GLM. Unsatisfiable required values are rejected.
Integer arguments use signed 64-bit values; number arguments use finite binary64-compatible
representations. Unsupported schemas fail with HTTP 400 before generation.

For `auto` without JSON output, text can precede the first call. Required/named choices start directly with calls
(after thinking, if enabled). Once a constrained call starts, the suffix consists of complete calls
and model EOS. Active tool constraints require model EOS and reject custom stop strings.
For ordinary non-strict auto calls that need custom stops, select `tool_constraints:"auto"`.
Tool names are published as soon as their complete declared header is recognized. Parameters are
JSON-encoded incrementally, including within long strings and JSON containers; concatenating a
call's argument deltas produces its final `arguments_json`. Each call has stable wire identifiers
from start through completion. A completed call is closed immediately, before the request terminal.

Token and context limits retain `length`/`max_tokens`/Responses `incomplete` and preserve the exact
published parameter prefix. No missing JSON punctuation is invented. Custom stops retain Chat
`finish_reason:"stop"` even when an earlier call completed. Chat aggregate responses can contain
partial argument strings; Responses retain incomplete function Items, including in stored
responses. Only complete calls enter Responses conversation history; a result referencing an
incomplete call is rejected as invalid tool history. Anthropic aggregate `tool_use.input` remains a
complete object, so incomplete calls are omitted there. Cancellation closes transport without a
successful terminal. Malformed free output fails only its request with `invalid_tool_output`
(HTTP 500, or a protocol error event after SSE starts). A constrained output/decoder disagreement
is an internal contract error. Responses failure snapshots retain already-published item IDs and
argument text; partial calls never become executable history.

Assistant continuation may finish a partial call; a prefix containing a completed call is rejected.
The resumed call emits its seeded arguments once as initialization, followed by newly generated
deltas. Ordinary text continuation still emits only its new suffix; seeded bytes are not billed as
newly generated tokens.

Messages enter the selected template in their input order. Qwen retains system/developer positions;
GLM and Inkling-2-Mini render developer turns as system turns in place.

Prompt-bearing JSON objects retain their received member order through request parsing and prompt
rendering, including tool schemas and historical tool inputs. Canonical model-origin tool arguments
retain that member order in aggregate and streaming responses, so an unmodified replay reconstructs
the same ordered tool call. NInfer does not canonicalize semantically equivalent JSON: if a client
reorders members, inserts defaults, or otherwise rewrites a tool object, the changed rendered input
does not match the model-held endpoint and can reuse only an earlier exact checkpoint.
Generated token segmentation can also differ from re-encoding the same text, limiting prefix reuse.

`--chat-template FILE` selects a local Jinja template; by default, the server uses the template
stored in the artifact. See the [CLI guide](cli.md#text-input) for an example.

Control-token spellings quoted in message content, tool data or ordinary template kwargs are
encoded as text. Media placeholders come from the template and bind to actual image/video inputs.

`chat_template_kwargs` passes a JSON object to the template in Chat Completions, Responses and
Anthropic Messages. Values duplicated in typed request fields must agree. Null standard options
mean unspecified; other null values remain `none`. Messages, tools, generation mode and tokenizer
special tokens cannot be overridden through kwargs.

`--thinking-budget N` sets a positive default thinking-token cap for requests that start
in thinking mode. Non-thinking requests receive no cap. It may coexist with `--no-thinking`
because requests can explicitly enable thinking. Anthropic
`thinking:{"type":"enabled","budget_tokens":N}` overrides this default for that request.

Add `--thinking-budget 512` to the startup command to cap model-origin thinking at 512
tokens for every thinking-enabled request.

At the cap boundary, Engine first honors a natural thinking close, stop condition, cancellation, or
total output/context limit. If thinking remains open, it commits the model's closing suffix to the
same sequence without sampling and continues normal content or tool-call generation. Qwen inserts
early-close guidance plus `</think>` and streams the guidance as reasoning; GLM inserts `</think>`;
Inkling-2-Mini inserts `<|end_message|><|message_model|><|content_text|>` (or
`<|end_message|><|message_model|>` when a tool call is required).
Inserted tokens count in completion usage and the request's `max_tokens`/`max_output_tokens` budget. If the effective output
capacity extends past the cap but cannot fit the complete tokenizer-derived control suffix plus one
post-close model token, preparation is rejected with HTTP 400 code
`thinking_budget_capacity_insufficient` rather than partially inserting control. The server does
not promise that the model will emit nonempty content or a tool call after the marker.

For Chat Completions, `reasoning_effort: "none"` (or `chat_template_kwargs.reasoning_effort: "off"`
for Qwen4) requests disabled thinking on Qwen and Inkling-2-Mini. When sampling fields are omitted,
Qwen4 automatically selects its official thinking preset (`T=1.0, top_p=0.95, top_k=20,
presence_penalty=0.0`) when thinking is active and its non-thinking preset (`T=0.7, top_p=0.80,
top_k=20, presence_penalty=1.5`) when thinking is disabled. GLM rejects disabled thinking and
accepts only `low`, `high` and `max`. Other effort values depend on the selected template; see the
[model table](cli.md#thinking-and-sampling).
Conflicting explicit `enable_thinking` and effort values return `conflicting_template_option`.

`preserve_thinking` controls reasoning retention according to the selected template. Request
options override server defaults set with `--no-thinking` and `--preserve-thinking`. Unspecified
thinking, effort and preservation options use the template's defaults.

Streaming begins with an assistant-role chunk, sends separate reasoning and content deltas, then a
finish-reason chunk and `[DONE]`. When `stream_options.include_usage` is true, a final empty
`choices` chunk contains completed usage. Aggregate and streamed usage include cached prompt tokens
and reasoning-token details; choices carry `logprobs: null` when log probabilities were not
requested, and aggregate assistant messages carry `refusal: null` because refusal output is not
supported.

### llama.cpp-compatible request observations

Every successful Chat Completions response includes a top-level `timings` object. This is a
llama.cpp-compatible response extension, not an OpenAI field. In a stream it is attached to the
last JSON chunk before `[DONE]`: the empty `choices` usage chunk when
`stream_options.include_usage` is true, otherwise the finish-reason chunk.

```json
{
  "timings": {
    "cache_n": 4096,
    "prompt_n": 4096,
    "prompt_ms": 83.0,
    "prompt_per_token_ms": 0.020263671875,
    "prompt_per_second": 49349.39759036145,
    "predicted_n": 129,
    "predicted_ms": 1140.0,
    "predicted_per_token_ms": 8.90625,
    "predicted_per_second": 112.28070175438596
  }
}
```

`cache_n` is the exact Engine-proven reused prompt prefix and `prompt_n` is the remaining prompt
suffix, so `cache_n + prompt_n` equals `usage.prompt_tokens`. Prompt time starts when admission
commits that exact reuse choice and ends when the first output token is committed. Generation time
starts at that first token and ends at the last committed output token. Accordingly, generation
speed uses `max(predicted_n - 1, 0)` token intervals; the first token belongs to prompt latency and
is not counted again as a decode interval. Zero-token, one-token, zero-duration, and exact-cache-hit
cases report finite zero rates rather than `NaN` or infinity. Speculative requests additionally
include terminal `draft_n` and `draft_n_accepted` when draft work occurred.

Set top-level `timings_per_token: true` on a streaming request to attach the latest cumulative
timing snapshot to each visible reasoning or content chunk. This does not enable terminal timings,
which are always present. A model commit that is temporarily hidden by UTF-8, stop-string,
reasoning, or tool-call buffering still advances the cumulative token count; the next visible chunk
observes that committed frontier. The option increases response serialization and transport volume
and is off by default.

Set top-level `return_progress: true` together with `stream: true` to receive prompt-processing
chunks:

```json
{
  "prompt_progress": {
    "total": 8192,
    "cache": 4096,
    "processed": 6144,
    "time_ms": 41
  }
}
```

The initial event has `processed == cache`. Later cumulative events are published only after the
corresponding prefill unit commits, may be coalesced when the consumer is slower than prefill, and
never move backwards. The final event has `processed == total` and precedes the first output delta.
For an exact full-prefix hit, the initial event already has `cache == processed == total` and no
synthetic prompt work is reported. `time_ms` is elapsed wall time since committed admission;
clients may calculate actual suffix progress as `(processed-cache)/(total-cache)` when the
denominator is nonzero.

### Multimodal request

Start the server with `--vision` before sending media:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
        {"type": "text", "text": "Describe this image."}
      ]
    }],
    "max_tokens": 128
  }'
```

OpenAI image and video sources may be HTTP(S) URLs or base64 data URLs.

Text and media requests use one complete-prompt context contract. After chat-template rendering and
media-token expansion, the result must fit Engine `--max-context`. Qwen additionally limits prompt
Vision input to 32,768 merged tokens (131,072 raw patches), bounded by the context limit. GLM uses its
processor geometry, context limit and live-payload budget. Inkling-2-Mini accepts image media only (in
user and tool messages, rejecting video) and expands each image into 40×40-pixel merged cells (20×20
native patches with 2×2 merge) within the context and live-payload budgets. Media admission also checks source bytes
and decoded image/video sizes. These request limits are separate from the bounded GPU encoder/output
window selected by `--vision-memory-budget`.

Media cache misses run as independent decode → resize → BF16-pack tasks on a bounded host worker
pool. Prepared payloads are keyed by SHA-256 of the acquired bytes plus modality, so repeated media
in later requests reuses the exact immutable BF16 patch input; concurrent identical misses use one
single-flight build. `--media-cache-capacity` bounds LRU-retained payloads, while
`--media-live-capacity` bounds every cache-, request-, or runtime-referenced payload. Cache eviction does
not invalidate a request reference, and live bytes are returned only when the final reference is
released. A request-level preparation gate derived from the live limit prevents concurrent partial
builds from deadlocking the memory account.

An expanded prompt beyond `--max-context` returns HTTP 400 `context_length_exceeded`, including
the prepared token count and configured context ceiling. A media preprocessing resource rejection
returns HTTP 400 `media_budget_exceeded`. HTTP 413 `request_too_large` is reserved for a raw request
body that exceeds `--max-request-size` before JSON parsing; it is not used for model-context or media
resource errors.

## OpenAI prompt caching

Chat Completions and Responses translate OpenAI cache hints into optional shared-prefix write
candidates:

- omitted `prompt_cache_options` creates a default implicit candidate at the end of the latest
  cacheable content part;
- `mode:"implicit"` requests the same automatic candidate explicitly;
- `mode:"explicit"` disables that implicit write for the request;
- `prompt_cache_breakpoint:{"mode":"explicit"}` on supported content creates an explicit
  candidate.

The automatic candidate precedes the message closing tokens, allowing reuse when the same message
body grows and its previous tokens remain an exact prefix. An explicit marker keeps its requested
location. Responses applies this policy after expanding stored history.

One request carries at most four writes. Explicit markers take precedence: four explicit candidates
leave no extra slot for an automatic candidate. If more explicit markers appear in the history, the
latest four remain write candidates. Exact reads of already-published prefixes do not require the
request to repeat a marker.

These fields are optimization hints. A legal boundary that cannot be represented as an exact
rendered-token frontier is ignored without changing prompt content. `prompt_cache_key` is not an
Engine session key or prefix identity. Valid TTL/retention values are accepted, but NInfer does not
promise their wall-clock residency; physical retention follows the resource scheduler.

## OpenAI Responses Core

NInfer implements the typed-Item and semantic-event core of the OpenAI
[Responses API](https://developers.openai.com/api/reference/resources/responses/overview). All
supported model instances use this same adapter and Engine route. It is intentionally not
advertised as full parity with OpenAI-hosted tools, durable cloud storage, background jobs,
Conversations, or compaction.

### Create a Response

```bash
curl http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "instructions": "Answer concisely.",
    "input": "What is speculative decoding?",
    "max_output_tokens": 128,
    "store": true
  }'
```

The same endpoint works with OpenAI SDKs by replacing their base URL:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local-secret")
response = client.responses.create(
    model="qwen3.8-27b",
    instructions="Answer concisely.",
    input="What is speculative decoding?",
    max_output_tokens=128,
)
print(response.output_text)  # SDK helper derived from response.output
```

`output_text` is an SDK convenience property. It is not emitted as a top-level wire field; the
wire response contains typed `output` Items.

### Create request fields

| Field | NInfer Responses Core contract |
|---|---|
| `model` | required non-empty string; must equal the artifact-derived public model ID or explicit `--model-id` override |
| `input` | string or typed Item array; it may be omitted or empty only when `previous_response_id` already supplies a user query |
| `instructions` | optional string, inserted before the reconstructed conversation for this request only |
| `previous_response_id` | optional ID of a retained local Response |
| `max_output_tokens` | non-negative integer; omission executes with `--max-tokens` but remains `null` in the Response object |
| `stream` | boolean; `true` selects Responses SSE rather than a JSON body |
| `store` | boolean, default `true`; controls local retrieval and continuation state |
| `temperature` | finite number in `[0,2]` |
| `top_p` | finite number in `[0,1]` |
| `metadata` | at most 16 string pairs; keys at most 64 characters and values at most 512 |
| `client_metadata` | Codex client extension; an object or `null`, accepted as opaque tracing metadata with no generation effect |
| `reasoning.effort` | `none` requests disabled thinking; other standard effort values pass to the selected template |
| `chat_template_kwargs` | template parameters as a JSON object; standard options merge with typed fields |
| `preserve_thinking` | alias for `chat_template_kwargs.preserve_thinking`; conflicting values are rejected |
| `text.format` | `text` (default), `json_object`, or `json_schema`; see output constraints above |
| `tools` | direct function definitions or namespace groups containing function definitions; see below |
| `tool_choice` | `auto`, `none`, `required`, a named function, or function-only `allowed_tools` with mode `auto`/`required`; namespaced selection carries both `namespace` and `name` |
| `parallel_tool_calls` | `true` by default; `false` enforces at most one call |
| `max_tool_calls` | non-negative integer accepted as a hosted-tool no-op; NInfer does not execute hosted tools |
| `truncation` | omitted or `disabled`; overlong input fails instead of silently dropping Items |
| `top_logprobs` | omitted or `0` |
| `service_tier` | omitted, `auto`, or `default`; the response reports `default` |
| `background` | omitted or `false` |
| `include` | omitted or an empty array |
| `stream_options.include_obfuscation` | optional boolean; accepted as a transport hint, but this local server emits no padding |
| cache and client hints | `prompt_cache_key`, `prompt_cache_options`, `prompt_cache_retention`, and explicit breakpoints follow [OpenAI prompt caching](#openai-prompt-caching); `safety_identifier` and `user` are accepted as client hints |

Unknown top-level fields fail with `unknown_parameter`. Recognized but unsupported features fail
with a field-specific 400 error instead of being silently ignored.

### Input Item contract

String `input` is normalized to one user `message` with an `input_text` part. Array input accepts:

| Item | Supported form |
|---|---|
| `message` | roles `user`, `assistant`, `system`, and `developer`; string content or typed content array |
| `input_text` | message content part containing string `text` |
| `output_text` | assistant-message replay part containing string `text` |
| `refusal` | assistant-message replay part; its text enters assistant history |
| `input_image` | user- or assistant-message part with HTTP(S) or data-URI `image_url`; detail omitted or `auto`; requires server `--vision` |
| `input_video` | NInfer extension with HTTP(S) or data-URI `video_url`; requires server `--vision` |
| `reasoning` | raw replay Item with `reasoning_text` content; summary/encrypted metadata may accompany raw text but cannot replace it |
| `function_call` | completed assistant call with optional `id` and namespace, plus required `call_id`, `name`, and JSON-object string `arguments` |
| `function_call_output` | completed result with required `call_id` and optional matching name/namespace assertion; `output` may be a string or a non-empty array of `input_text`/`input_image` parts |

Contiguous assistant-owned Items form one assistant history turn in the representable order
`reasoning` -> assistant message content -> `function_call`. Multiple message Items append their
content parts, multiple calls retain declaration order, and a reasoning-only turn is retained. A
user, system, developer, or `function_call_output` Item ends the group; an order that would require
rearranging assistant content fails with `invalid_assistant_history`. Results are validated by
`call_id` and reordered to call declaration order before prompt rendering; unknown, duplicate, or
unrepresentable partial result sets fail with `invalid_tool_history`. Canonical input Items retain
client order. Input Item IDs are preserved when supplied and generated otherwise; duplicate IDs
fail.

System and developer message Items retain their positions in the input array. Top-level
`instructions` is represented as a leading developer turn for the current request; target-specific
role rendering is handled by the model frontend. GLM and Inkling-2-Mini render developer turns as system turns.

An `input_text`, `input_image`, or tool-result part may carry
`prompt_cache_breakpoint:{"mode":"explicit"}`. Write selection follows
[OpenAI prompt caching](#openai-prompt-caching); boundaries affect reuse opportunities, not prompt
identity or output semantics. String message status/phase metadata is accepted but does not alter the model prompt.

`input_file`, `input_audio`, image `file_id`, non-`auto` image detail, reasoning metadata without raw
reasoning text, partial tool Items, and other Item/content types are not supported. HTTP media URLs
stored in a response chain are fetched again when that chain is continued; use data URIs when the
historical media bytes must be immutable.

### Function tools

Responses function definitions may be declared directly rather than inside Chat Completions'
nested `function` object:

```json
{
  "type": "function",
  "name": "get_weather",
  "description": "Get current weather",
  "parameters": {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
    "additionalProperties": false
  },
  "strict": true
}
```

They may also be grouped in a Responses namespace:

```json
{
  "type": "namespace",
  "name": "mcp__weather",
  "description": "Weather service",
  "tools": [{"type": "function", "name": "get_current"}]
}
```

NInfer gives each namespace/function pair a distinct internal Engine identity and restores the
separate `namespace` and `name` fields in aggregate output, SSE events, and replayed Items. The same
function name may therefore appear in different namespaces. Namespace members remain ordinary
client-executed functions; this does not add a remote MCP executor.

NInfer renders these definitions through the model template and parses model output into separate
`function_call` output Items. Each output has a protocol Item `id` (`fc_...`) and a distinct
`call_id` (`call_...`). The client executes the function and sends a `function_call_output` Item in
a later request. Selection and strict argument enforcement follow the common tool contract above.

Hosted tools, remote MCP tools, custom free-form tools, deferred loading, output schemas, and
caller restrictions that exclude direct invocation remain unsupported.

### Response object and usage

A terminal wire response has `object: "response"`, one of `completed`, `incomplete`, or
`cancelled` in `status`, and a typed `output` array. NInfer may emit:

- a `reasoning` Item containing raw `reasoning_text` and an empty summary;
- an assistant `message` containing an `output_text` part;
- one or more `function_call` Items.

Ordinary model/string stops produce `completed`. Output-token or context-capacity exhaustion
produces `incomplete` with `incomplete_details.reason: "max_output_tokens"`. Errors accepted after
an SSE response has started produce `response.failed`; validation and preparation errors remain
normal HTTP error responses. `completed_at` is populated only for completed Responses. A
reasoning-only incomplete result contains no invented empty assistant message.
An already closed reasoning or message Item retains `completed` when a later tool call is
interrupted. Item completion is independent of the enclosing Response's terminal status.

Usage is checkpoint-native:

```json
{
  "input_tokens": 42,
  "input_tokens_details": {"cached_tokens": 17},
  "output_tokens": 12,
  "output_tokens_details": {"reasoning_tokens": 5},
  "total_tokens": 54
}
```

`input_tokens` includes the chat template and expanded media tokens. `cached_tokens` is the exact
checkpoint-proven prompt prefix reused by Engine. `output_tokens` is the count of accepted generated token
IDs, including a withheld stop token when applicable. `reasoning_tokens` is counted in the model
output decoder while accepted tokens are still in the reasoning channel; it is not estimated by
re-tokenizing decoded text.

### Responses streaming

Set `stream:true` for semantic Server-Sent Events. Every frame uses both the SSE event name and a
matching JSON `type`, and every JSON event has a monotonically increasing `sequence_number`:

```text
event: response.output_text.delta
data: {"type":"response.output_text.delta","sequence_number":7,...}

```

The normal lifecycle is:

1. `response.created`, then `response.in_progress`;
2. `response.output_item.added` and `response.content_part.added`;
3. zero or more `response.reasoning_text.delta` or `response.output_text.delta` events;
4. matching `*.done`, `response.content_part.done`, and `response.output_item.done` events;
5. exactly one `response.completed`, `response.incomplete`, or `response.failed` terminal event.

Function arguments use `response.function_call_arguments.delta` and `.done`. IDs, output indices,
and content indices remain stable, and concatenated deltas equal the terminal Item. Responses SSE
does not emit the Chat Completions `[DONE]` sentinel. With tools enabled, ordinary answer text and
recognized tool arguments both stream incrementally. Only undecided framing and value-normalization
bytes are held. An unrecognized free-generation tool header is returned as text; errors after a
recognized header produce `response.failed` without retracting earlier events.

### Local response state and resources

`store` defaults to `true`. Stored Responses live only in this server process and are bounded by an
LRU store. They are lost on restart and are not OpenAI's durable cloud retention service.

`previous_response_id` reconstructs the complete stored input/output Item history before the new
input. The current `instructions` value is placed first but is not saved into the continuation
context, matching the Responses rule that previous top-level instructions do not carry forward.
Function definitions are request configuration rather than conversation Items and must be sent
again on tool-result turns. The reconstructed prompt follows the ordinary Engine path, so compatible
checkpoint reuse applies naturally.

A stored Response also retains its resolved `preserve_thinking` value. A child which omits the
field inherits the parent value. An explicit different value creates a new semantic branch; prompt
rendering and identity still determine reuse. Changing the boolean alone never invalidates an exact
checkpoint already proved compatible by the model runtime.

For Engine-local reuse, a stored root Response receives one bounded session key derived from its
response ID, and every `previous_response_id` child inherits that key. `store:false` roots remain
anonymous; a `store:false` child may read its inherited session checkpoint but does not replace the
stored chain's latest endpoint. Response-store eviction or deletion removes the HTTP object, not an
independently retained Engine checkpoint; the latter remains bounded by the Engine's own retention
and pressure policy. No session key or cache marker is added to the HTTP schema.

Resource behavior:

| Endpoint | Contract |
|---|---|
| `GET /v1/responses/{id}` | returns the stored terminal object, or 404 `response_not_found`; stream recovery and non-empty `include` are rejected rather than ignored |
| `DELETE /v1/responses/{id}` | removes public retrieval and returns `response.deleted`; descendant contexts already retained by other Responses remain usable |
| `GET /v1/responses/{id}/input_items` | returns normalized Items supplied to that request; supports `after`, `limit` `1..100` (default `20`), and `order` `asc|desc` (default `desc`); image URLs are redacted unless `include=message.input_image.image_url` |
| `POST /v1/responses/{id}/cancel` | explicitly fails because background execution is unsupported |
| `POST /v1/responses/compact` | explicitly fails with `compaction_not_supported` |

`store:false` Responses cannot be retrieved or used as `previous_response_id`. LRU eviction and
explicit deletion also make an ID unavailable. A single Response larger than the configured store
capacity fails with `response_store_capacity_exceeded` rather than silently pretending it was
stored.

### Responses input token count

`POST /v1/responses/input_tokens` uses the same prompt path as Create and does not run generation.
It accepts `model`, `input`, `instructions`, `previous_response_id`, reasoning, function tools and
tool choice, supported text/truncation values, and the `preserve_thinking` extension. Parent lookup,
call-ID normalization, template rendering, and media expansion are therefore identical to the
corresponding Create request:

```bash
curl http://127.0.0.1:8080/v1/responses/input_tokens \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b","input":"Count this prompt."}'
```

```json
{"object":"response.input_tokens","input_tokens":11}
```

Unsupported Create fields include Conversations, prompt templates, context management, hosted
moderation, non-empty `include`, background execution, compaction,
files/audio, and OpenAI-hosted/MCP/custom tools. These are compatibility boundaries, not silently
accepted placeholders.

## Anthropic Messages

```bash
curl http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "max_tokens": 128,
    "messages": [
      {"role": "user", "content": "Explain prefix reuse in one sentence."}
    ]
  }'
```

The endpoint accepts top-level System text, ordered User/Assistant/System history, text and image
blocks, Thinking history, tool-use history, tool results, user-defined tools, aggregate responses,
and Anthropic SSE. Consecutive User or Assistant messages are joined without adding separators.
Mid-conversation System messages retain their input position. A final text-only Assistant message
is an Assistant prefill: generation continues its existing text instead of opening another turn.
Assistant prefill cannot contain media, Thinking, or tool calls and cannot start with Thinking
enabled.

Claude Code may place its attribution metadata in the first block of a top-level System array. If
that block is a text block beginning exactly with `x-anthropic-billing-header:`, NInfer consumes the
whole block before token counting, prompt preparation, and cache identity construction. The rule is
positional: a string-form System value, a later array block, or an inline System message with the
same text remains ordinary prompt content. A `cache_control` marker attached to the consumed block
is consumed with it rather than moved to adjacent content.

`max_tokens` is optional for local clients and otherwise uses `--max-tokens`; a positive
value is the complete output budget. `max_tokens:0` is rejected because NInfer does not expose a
completed zero-output cache-prewarm lifecycle. `temperature`, `top_p`, `top_k`, and
`stop_sequences` enter Engine execution. A matched custom stop is returned as
`stop_reason:"stop_sequence"` together with the actual `stop_sequence`; context exhaustion returns
`model_context_window_exceeded`.

The protocol accepts `disabled`, `adaptive`, and `enabled`; GLM rejects disabled thinking.
Enabled Thinking requires
`budget_tokens >= 1024` and less than `max_tokens`, and that budget is passed to Engine. Visible
Thinking is returned with an opaque compatibility signature; SSE emits its `signature_delta`
before closing the block. Request lowering reconstructs the local prompt from the visible
`thinking` text and treats `signature` as non-semantic transport metadata, so retained history
remains usable across serve restarts.
`display:"omitted"` is rejected because NInfer cannot provide Anthropic's
encrypted hidden-reasoning restore semantics. `preserve_thinking` remains a NInfer extension for
closed-turn reasoning history. `output_config.effort` passes its protocol-validated value to the
selected template. `output_config.format` accepts JSON Schema output as described above.

User-defined tools support `name`, `description`, object `input_schema`, `input_examples`, and
`strict`. `tool_choice` accepts `auto`, `none`, `any`, or named `tool`; `disable_parallel_tool_use`
enforces a single-call limit. See the common tool contract above for schema and framing details.
Deferred tools, tools that exclude direct model calls, Anthropic-provided/server tools, toolsets,
MCP, and containers remain unsupported. `tool_result` preserves text/image order and marks
`is_error:true` explicitly in the model prompt. For a visible Assistant tool-use turn, the next
User turn must provide exactly one leading result for every declared ID; valid results are matched
by ID and normalized to call order. A history that begins with results remains valid as a truncated
or imported conversation.

Anthropic `content_block_start` publishes a tool's ID and name before its input. Set the per-tool
`eager_input_streaming:true` to receive `input_json_delta.partial_json` fragments within parameter
values. With the field omitted or false, the adapter buffers each parameter until its value has
been decoded, then flushes it. Both policies use the same Engine events and final argument values.
An eager stream can end with incomplete JSON at an output limit; inspect the terminal stop reason.

Block-level ephemeral `cache_control` on tools and supported System/User/Assistant/tool-history
blocks creates explicit shared-prefix candidates. At most four distinct block-level breakpoints are
accepted. Request-level `cache_control` targets the last cacheable block: it merges with an explicit
breakpoint at the same target and TTL, conflicts at the same target with a different TTL, and needs
an available fifth slot when four different explicit targets already exist. TTL must be `5m` or
`1h`; it is a protocol hint, not a wall-clock residency guarantee.

NInfer maps representable boundaries to exact prompt frontiers and ignores a legal but
unrepresentable advisory boundary without changing the prompt. Reuse still requires exact rendered
identity and can read an existing owner without another `cache_control`. Aggregate usage reports
verified reused tokens in `cache_read_input_tokens` and leaves cache creation unknown. Streaming
emits `message_start` after Engine admission commits the prefix selection and before
transfer/prefill output, so its uncached/cache-read split is already exact; terminal cumulative
usage matches the aggregate response.

Document, search-result, file, server-tool-result and container-upload content blocks are rejected
with the missing capability identified. Metadata,
service tier, inference geography, protocol-version/beta headers, cache TTL, and unknown advisory
fields do not block an otherwise executable request. The request `model` is any non-empty local
proxy label and is echoed in the response; it does not select the resident artifact.

Every Messages response carries a `request-id` header; error bodies also carry `request_id` and use
Anthropic error categories. Local admission overload maps to HTTP 529 and queue/media timeouts to
HTTP 504. Streaming owns the full Anthropic block lifecycle for Thinking, text, and tool use.

`POST /v1/messages/count_tokens` uses the artifact's tokenizer, chat template, and media expansion
without generation. It shares the same prompt normalization, tools, Thinking mode, Assistant
prefill, media processing, and cache-marker interpretation as Messages; output-only sampling and
streaming fields do not affect the count:

```bash
curl http://127.0.0.1:8080/v1/messages/count_tokens \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{"role": "user", "content": "Count this prompt."}]
  }'
```

## Authentication and CORS

Pass `--api-key VALUE` to require the same value as an OpenAI bearer token or Anthropic
`x-api-key` header. `GET /health` and CORS preflight requests remain unauthenticated.

```bash
curl http://127.0.0.1:8080/v1/models \
  -H 'Authorization: Bearer local-secret'
```

`--cors` adds permissive browser CORS headers. It is disabled by default.

## Server options

The shared [startup configuration reference](startup-configuration.md) owns every field, CLI
spelling, default and override rule. `ninfer-serve --config FILE` reads TOML; explicit command-line
settings override the file. The root [ninfer.example.toml](../ninfer.example.toml) includes all
settings and can also be used by the CLI. Local TOML files are ignored by Git.

Startup configuration is logged at INFO before binding the port or loading the model. The log
includes defaults, effective overrides and their sources. Model-dependent resource values are
reported after Engine preparation. API keys are represented only as disabled/configured.

Sampling defaults follow the loaded model and request thinking mode. Process settings override model
values; request fields override process settings. See [sampling defaults](cli.md#common-options).
Cache capacity and optional context-cost presets are described in the
[startup reference](startup-configuration.md#context-and-memory).

Run `./build/rtx5090-release/apps/ninfer-serve --help` for the exact option contract.

Serve writes human-readable operational records to stderr using
`YYYY-MM-DD HH:MM:SS.mmm  LEVEL  message`. Normal output covers material startup milestones,
readiness, request lifecycle, fixed-interval throughput, and shutdown; `--log-level debug` exposes
internal startup and resource-planning detail. A terminal may use one transient line during startup,
but Serve throughput is always a persistent record. Redirected stderr contains no terminal control
sequences. Pretty values use readable units and rounded rates; use the independent request JSONL for
complete fields and full precision. Operational records never contain prompts, generated text,
request bodies, credentials, or arbitrary client error messages.
If a tool marker is returned to text because its structure or tool identity cannot be represented,
Serve emits one warning with only the failure classification, never the generated markup.

## Monitoring API

`/monitor/info`, `/monitor/snapshot` and `/monitor/events` are read-only endpoints on the same
listener and follow the server's API-key authentication. The first two return JSON; events use SSE.
They expose observations without submitting model work or resetting counters.

- Info describes the instance, selected model/backend, effective configuration, rank/placement
  topology and startup resources. Credentials are redacted. With a speculative backend,
  `resources.speculative` contains `backend`, `length_policy`, `draft_window`, `calibrated`,
  `calibration_anchors`, `calibration_contexts`, `calibration_seconds`, and `target_widths`.
- Snapshot contains `engine` and `service` observations, including execution samples, per-rank
  resources and current requests. Each `engine.in_flight` entry has a `speculative` field with
  `verify_width`, `valid_target_tokens`, `mtp_steps`, and `head_columns` when verification geometry
  is available. Otherwise the field is `null`. Missing timing samples remain unmeasured.
- Events describe live request/service transitions. Subscribers are bounded; capacity exhaustion
  returns HTTP 503. The stream has no historical replay.

Use `server_instance_id` to separate engine runs. Rates come from counter deltas over observed time;
decode timings are grouped by actual batch. Context `live` bytes split into `in_use` and `cached`:
request/execution references take precedence over cache ownership, and shared records count once.
Reservations, pending retirement and layout overhead are separate occupancies.

The independent [Dashboard](../dashboard/README.md) collects these endpoints and owns its SQLite
history. Historical storage and window aggregation belong to the observer. Monitoring payloads do
not include prompts, generated text or media. Metric boundaries are defined in
[observability](maintainer/observability.md).

## Live metrics

`GET /metrics` serves Prometheus text format 0.0.4 on the same port. It follows the server's
API-key authentication and works independently of `--request-log-jsonl` and
`--stats-interval`. Engine failure leaves the endpoint readable with
`ninfer_engine_ready 0`. Counters start after startup warmup and reset when the server restarts.

```bash
curl http://127.0.0.1:8080/metrics
```

| Metrics | Meaning |
|---|---|
| `ninfer_model_info{model_name,speculative_backend,speculative_length_policy}` | Resident model, backend, and effective length policy |
| `ninfer_max_concurrency`, `ninfer_max_context_tokens`, `ninfer_spec_decode_draft_window` | Startup limits for active requests, per-request context, and draft window |
| `ninfer_requests_{running,waiting,paused,prefilling,decode_ready,replaying,materializing}` | Current Engine gauges. Prefill, decode, and replay are subsets of resident requests |
| `ninfer_prompt_tokens_total`, `ninfer_prompt_tokens_cached_total` | Full input and reused tokens counted once on initial binding |
| `ninfer_prefill_tokens_total`, `ninfer_replayed_tokens_total` | Actual initial prefill and separate recovery recomputation |
| `ninfer_generation_tokens_total`, `ninfer_decode_tokens_total` | All committed outputs, or decode/control outputs excluding the first token; include thinking and injected control tokens |
| `ninfer_spec_decode_{rounds,proposed_tokens,draft_tokens,accepted_tokens,bypass_steps,fallback_steps}_total` | Row-level verification rounds, drafts generated before narrowing, drafts evaluated by verification, accepted drafts, steps with a grant and zero verified drafts (bypass), and steps without a grant (fallback) |
| `ninfer_spec_decode_committed_draft_tokens_total` | Accepted drafts retained after output limits, stops, and cancellation |
| `ninfer_spec_decode_position_tokens_total{kind,position}` | Attempted and accepted draft tokens at each zero-based position |
| `ninfer_{preemptions,snapshot_restores,replay_restores}_total` | Pressure pauses and recovery routes |
| `ninfer_context_pool_bytes{rank,domain,kind}` | Per-rank Device/Host capacity, live, reserved, pending retirement, padding, assigned/unassigned free and tail bytes |
| `ninfer_context_pool_live_bytes{rank,domain,kind}` | Disjoint `in_use` and `cached` portions of live records |
| `ninfer_context_pool_reserved_detail_bytes{rank,domain,kind}`, `ninfer_context_pool_peak_bytes{rank,domain}` | Relocation subset, future reservations and peak physical occupancy |
| `ninfer_context_{state,history}_objects`, `ninfer_context_kv_page_groups{pool_id}` | Logical object counts, without independent capacity quotas |
| `ninfer_context_metadata_{budget,allocated,reserved}_bytes` | Coordinator Context metadata budget and usage |
| `ninfer_context_transfer_bytes_total{resource,pool_id,direction}` | Completed State or KV payload transfers; `pool_id` is present for KV |
| `ninfer_host_work_seconds_total{phase}`, `ninfer_scheduler_yield_seconds_total`, `ninfer_executor_flush_seconds_total` | Worker call wall time by phase, scheduler yield/relock wall time, and executor flush wall time. The flush counter reports the `executor_flush` Host phase separately |
| `ninfer_constraint_requests_total{outcome}`, `ninfer_constraint_cache_total{result}` | Settled constrained requests by completion state and compilation-cache access |
| `ninfer_constraint_{prepare,mask,matcher}_seconds_total`, `ninfer_constraint_mask_{positions,upload_bytes}_total` | Constraint work aggregated at request settlement, including truncated/cancelled results |
| `ninfer_requests_total{outcome}`, `ninfer_response_failures_total` | Generation attempts entering preparation and subsequent response failures; protocol/model validation failures and token-count requests are excluded |
| `ninfer_rank_gpu_interval_seconds_total`, `ninfer_rank_gpu_interval_samples_total` | Per-rank CUDA stream totals and sample counts; require GPU timing |
| `ninfer_execution_units_total`, `ninfer_execution_rows_total`, `ninfer_execution_positions_total`, `ninfer_execution_elapsed_seconds_total` | Completed work and all-rank retirement time by execution kind |
| `ninfer_memory_allocation_bytes{rank,node,resource,location}` | Explicit per-rank allocations, separate from physical-memory snapshots |
| `ninfer_communication_calls_total`, `ninfer_communication_payload_bytes_total` | Collectives by rank/group/path/operation; API payload bytes, not NIC traffic |
| `ninfer_time_to_first_token_seconds` | Histogram updated once at the first committed token, including preparation, queueing and binding |
| `ninfer_request_duration_seconds`, `ninfer_request_queue_seconds` | Histograms for settled generation outcomes, including cancellation; exceptional failures have separate counts |

Histograms expose `_bucket`, `_sum` and `_count`. Metrics have bounded labels; they do not retain
request IDs or request text. Rates are calculated by the consumer, for example:

```promql
rate(ninfer_generation_tokens_total[1m])

rate(ninfer_spec_decode_accepted_tokens_total[1m])
/ rate(ninfer_spec_decode_draft_tokens_total[1m])
```

The handler copies published snapshots and formats them outside the Engine worker. Scraping does
not reset counters or initiate device work. Detailed per-request records remain available through
the JSONL log. Monitoring tools with engine-specific metric names need an NInfer adapter.

## Structured request log

`--request-log-jsonl FILE` enables the machine-readable measurement log. The server opens `FILE`
in append mode and flushes every event, so successive model or speculation blocks may share one campaign
file. The parent directory must already exist. Failure to open the file aborts startup; the log path
is also rejected if it resolves to the model artifact.

Every line is one `ninfer_serve_request_log` JSON object with a `schema_version` identifying its
field contract. The current version is 33. See [request_log.h](../src/serve/request_log.h).
All events carry
`timestamp_unix_ms` and a process-unique `server_instance_id`; request IDs are monotonic only within
that server instance. Successful request-start records include request-scoped acquisition,
media-preprocessing wall/work, tokenizer, cache hit/miss/single-flight, and payload-size fields;
they do not infer request behavior from process-global counter deltas.

| Event | Contents |
|---|---|
| `startup_config` | before model loading: active entry, configuration path, merged values, per-field default/file/argv sources, environment controls and redacted argv |
| `server_start` | artifact identity, model/configuration including `engine.speculative_length_policy`, effective sampling defaults, resource budgets and observations, optional `resources.speculative`, environment and redacted argv |
| `request_start` | protocol, resolved sampler and seed, requested reasoning effort, actual initial thinking mode and optional budget, Responses semantic-change flag, output budget, stream/message/tool shape |
| `request_rejected` | parsed request shape, requested reasoning effort, media-item count, `phase: "prepare"`, and the exact HTTP status/type/code/parameter/message for a synchronous preparation rejection |
| `request_done` | finish reason, prompt/completion/cache/computed-prefill tokens, prefix reuse path, tool-call parse diagnostics, preemption/recovery counters, thinking-budget application counters, unrounded request-stage seconds, per-request Engine Host exposure, and complete speculative-decoding counters |
| `request_scheduling` | request identity, pause/restore/recovery transitions, Snapshot revocation, Engine observation time and cumulative global/request work counters |
| `request_error` | the resolved request configuration and the generation, cancellation, or pre-outcome transport terminal message |
| `throughput` | interval token/decode/context-cache pressure counter deltas, authoritative worker Host-work deltas, current scheduler/resource gauges, and decode-round batch statistics |

`requested_reasoning_effort` and `preserve_thinking` record the explicit options, or `null` when
unspecified. `enable_thinking` records whether the response starts in thinking mode.

`request_done.result.tool_call_parse` records whether a complete marker was seen, the structured
call count, schema-mismatched arguments
preserved for consumer validation, and a stable text-fallback reason. Fallback reasons are `none`,
`malformed_structure`, `invalid_tool_name`, and `undeclared_tool`. `tool_call_count` and
`structured_call_count` count complete calls, excluding an interrupted call's parameter prefix.
Free-generation format errors after a recognized header use `request_error` with `invalid_tool_output`
instead of text fallback; constrained decoder disagreements are internal errors. These counters
contain no tool arguments or generated text.

`request_done.constraint` carries the same constraint observation as the HTTP terminal result,
or `null` for unconstrained requests. Preparation failures and execution errors use the existing
rejection/error records rather than successful constraint outcomes.

`request_done.timings_seconds` contains `prepare`, `ttft`, `vision_stream`, `prefill`, `decode`, and `total`
as full-precision JSON numbers, with `ttft` set to `null` if no first token was committed.
`request_done.speculative` contains `backend`, `draft_window`, `rounds`, `proposed_tokens`,
`drafted_tokens`, `accepted_tokens`, `committed_draft_tokens`, `bypass_steps`, `fallback_steps`,
`attempted_per_position`, and `accepted_per_position`. Derive rates from raw token counts and seconds.
`generation.scheduling` records preemptions, snapshot/replay restores, replayed tokens, paused time
and request-owned transfer bytes. Replay rebuilds committed state without adding new output usage.

`generation.admission` records the initial `preferred_reused_tokens`, `source_wait_seconds`,
`revoked_checkpoints`, and `fallback_reason`. Source waiting is a subset of initial queue time;
selecting or retaining a checkpoint does not itself count as a cache hit. Revocations count retained
checkpoint references removed under resource pressure. Fallback reasons are `none`, `source_invalid`,
`source_revoked`, `cost_changed`, `capacity_limit`, and `isolated_capacity`.

`request_scheduling` records `pause_started`, `paused`, `restore_started`, `restored`,
`replay_complete`, `recovery_complete`, `snapshot_revoked`, and a `terminal` boundary for preempted
requests. `preemption_index` identifies each pause cycle; `route` is `snapshot`, `replay`, or `null`
while pause preparation has not yet selected the saved representation. `steady_ns` is captured on
the Engine worker, and `elapsed_ns` starts at Engine submission; JSONL writes happen on the request
consumer thread. Compare `steady_ns` rather than delivery order across requests. `restored` ends
binding; `recovery_complete` marks the first fresh committed unit or normal terminal progress,
not merely rebuilding the old frontier. Cancellation can end the cycle without that event.

Each event's `progress` carries global and request-owned prefill, decode/control and replay token
counters. Between two boundaries, subtract the request delta from the global delta to measure
other requests' completed work. In particular, `restored` to `replay_complete` establishes whether
other work advanced during Replay without relying on periodic scheduler gauges. Events are enabled
only with request logging and add no per-token records.

`server_start.resources.ranks[]` identifies rank, node, device, hardware and shared-memory status,
then provides `budget` and sampled `resources`. Each resource observation separates explicit
`allocations`, workspace usage, optional Vision/expert/PLE observations, communication storage and
`physical_memory`. `resources.total_allocations` sums explicit rank allocations. CUDA free memory,
planning allowances and workspace usage are different observations and must not be added to that sum.
On Spark, CUDA and Host memory use the same physical memory; those physical totals are not additive.
`server_start.resources.speculative`, when present, uses the same fields as
[`/monitor/info`](#monitoring-api).

Vision's `budget_bytes`, `max_window_features`, encoder workspace, output and staging capacities
are reported in each rank's `resources.vision`, or `null` when disabled. Encoder workspace is shared
with compute; output and staging have their own allocations. These detail fields describe resources
already represented in allocation totals.

`request_done.execution` reports prefill/decode/replay/control/score/context execution exposure,
separating `result`, `resolution`, `retirement` and `total`. Each has `count`, `total_ns` and
`maximum_ns`. `request_done.execution.max_rank_gpu_intervals` contains counters for
`draft_stream`, `target_stream`, `result_stream`, `commit_stream`, `prefill_stream`, and `vision_stream`.
Enable `--gpu-timing` to collect these samples. A zero sample count means unmeasured, not a measured
zero duration. Stream intervals may overlap Host work and each other; do not sum them into TTFT.
`timings_seconds.ttft` is the server's first-token boundary, including service preparation. Client
network TTFT and `first_output_timing` have their own boundaries.

`request_done.engine_timing` reports `queue_wait_seconds`, `scheduler_yield_exposed_seconds`, and
`host_exposed_seconds`. Host exposure has six mutually exclusive phases (`engine_boundary`,
`session_call`, `executor_poll`, `executor_flush`, `engine_commit_output`, and `engine_maintenance`),
with `total` equal to their sum. The nested `decode` object contains `host_exposed_seconds`,
`scheduler_yield_exposed_seconds`, and `rounds`. The `units` object counts `prefill` and `control`
units. Each participating request sees the batch's exposure, so use interval Host-work deltas
for aggregation across concurrent requests.

`request_done.first_output_timing` freezes observations immediately before Engine publishes its
first nonempty text or tool-argument delta; call metadata does not count. It is `null` when no such
output exists. This boundary differs from the first committed model token and the client's first
HTTP output. Engine elapsed time begins at submission. Initial queue time ends when the successful
binding attempt starts, initial binding ends when the binding is installed, and paused time
includes pause preparation, waiting, and restoration. The `engine` object uses the
`engine_timing` fields with observations up to first output, including Host and scheduler-yield
exposure. The `prefill` and `replay` objects report execution exposure, and `pending_execution`
describes work still in flight when available. Terminal `engine_timing` covers the whole request.

`context_transfers` contains `state` and a `kv_pools` array indexed by startup `pool_id`. Each
resource reports `d2h`, `h2d`, `d2d`, `h2h`, and `peer_d2d` entries with `images`, `page_groups`,
`bytes`, `copy_operations`, and transfer-event `seconds`. Completed request-owned copies are
included even if the request is later cancelled. Engine interval records expose
`context_cache.state_transfers` and
`context_cache.kv_pools`; each KV entry carries its diagnostic `label`, `occupied_page_groups`
and transfers. `context_cache.occupancy` reports shared pool bytes and logical object counts.
GPU intervals overlap Host submission and waits, so they are separate evidence, not additional
wall-time stages. Background reclamation remains Engine-wide.

`result.generated_token_ids` records committed output token IDs for exact prefix analysis.
The JSONL file never records an API-key value; `argv` replaces it with `<redacted>`.
Operational stderr summaries are rounded and are not the
aggregation source. OpenAI Responses, OpenAI Chat, and Anthropic generation requests receive a
request ID when they enter synchronous preparation. Successful preparation produces
`request_start`; a preparation failure produces `request_rejected` without a matching start. Each
started generation transaction then has exactly one machine terminal: `request_done` when Engine
returns its outcome, or `request_error` when generation fails before an outcome exists. Later
response rendering, Responses storage, or terminal transport failures are operational response
events only and do not add a second JSONL terminal. Schema/model validation rejections before
preparation and token-count-only calls are not measurement requests and do not receive request IDs.

`throughput.execution` reports interval counts and elapsed/mean times for prefill, decode, replay
and control work. `throughput.speculative` reports interval deltas for `proposed_tokens`,
`drafted_tokens`, `accepted_tokens`, `rounds`, `bypass_steps`, and `fallback_steps`. Its `acceptance`
is accepted tokens divided by verified drafts, or `null` when no drafts were verified. Aggregate
token/s also depends on speculative acceptance. For decode cost at a particular actual batch size,
use [ninfer_bench](../bench/README.md#engine-微测).

By default the server persistently reports aggregate activity every five seconds. `prefill` counts
prompt suffix tokens actually computed during the interval, excluding prefix-cache hits; `decode`
counts tokens finally committed by decode rounds, excluding the first token produced by prefill.
For MTP, DFlash and DFlash2 this is the accepted committed output, not draft or rejected tokens.
Pretty `batch` and JSONL `average_size` are decode row-rounds divided by decode rounds during the
same interval. The
`running`, `prefilling`, `decode_ready`, `waiting`, `paused`, `replaying`, `materializing`,
`capture_pending`, and `terminal_pending` fields are the Engine scheduler snapshot at the end of the
interval. The JSONL `context_cache` object reports selections, captures, StateImage operations,
transfers, tail-page COW and pressure spills as interval deltas; `occupancy` and `last_selection` are
end-of-interval gauges. The separate `scheduling` object reports preemptions, restores and replayed
tokens. Occupancy includes Host reservations while transfers are in flight.

Use the JSONL `throughput.host_work` object for aggregation. The Engine worker counts each
wall-time segment once, independent of batch size. `elapsed_seconds` contains the same six
mutually exclusive Host phases as `engine_timing.host_exposed_seconds` and their `total`.
`scheduler_yield_seconds` counts yield/relock time separately. `executor_flush_seconds` repeats
the `executor_flush` phase already included in `total`. `work_class_seconds` reports Host and
scheduler-yield times for decode, prefill, and control.
`detail_subset_seconds` and `detail_invocations` expose stats-publication work; these detail values
are already contained in a top-level Host phase and must not be added to `total`.
Per-round, per-row-round, and per-invocation normalized values are
`null` when their denominator is zero. Pretty throughput contains nonzero token rates and counts,
the current running/prefill/decode-ready composition, nonzero waiting/materialization/terminal
states, average decode batch, and Host-active time plus its fraction of the interval. Use JSONL for
complete measurement analysis.
Intervals with context materialization or retention activity are retained even when they contain no
token execution; only fully idle intervals are omitted. Downstream measurement should prefer the
raw counters and seconds over rounded stderr rates.

## Execution behavior

The server owns one Engine with `max_concurrency` resident request lanes fixed at startup, locally
or across its configured ranks. Decode-ready requests are batched at execution boundaries, and
concurrent text prefill requests can likewise be packed into one eager prefill step within the
configured `prefill_chunk` budget (Vision prefill and Replay remain single-request steps). A request
becomes decode-ready after prefill; completed or cancelled requests leave subsequent work. CUDA
Graph execution follows the model's compute and commit boundaries, including owner-local attention
for GLM attention DP.

`--max-pending-requests` bounds the requests waiting behind the active set. The total generation
request lifetime capacity is `max_concurrency + max_pending_requests`, including requests still in
CPU/media preparation and completed model results whose response has not yet been released. A full
capacity returns HTTP 429 with code `server_overloaded`. The absolute
`--pending-timeout` deadline starts before preparation, covers media acquisition and Engine FIFO
waiting, and returns HTTP 503 with code `request_queue_timeout` if admission does not occur in time.
Once admitted, a request may pause for resource pressure without restarting this initial-admission
deadline. Fresh requests enter in FIFO order with a bounded bypass allowance when an earlier request
cannot fit. There is no admission ETA or unbounded overflow queue.

Input memory is bounded by the outstanding-request count and the per-request
`--max-request-size` limit. Media preparation uses a shared permit pool sized from `--media-live-capacity`
and the maximum supported prepared-payload size per request. Waiting media requests retain the same
cancellation and timeout deadline. Model output is bounded by the same finite request count and
each request's effective output-token limit; output callbacks and network serialization run
outside the GPU executor and do not delay formation of the next batch.

Context capacity is fixed at startup and shared by active and retained KV/State records. Before
advancing, the scheduler reserves the required growth. Under pressure it can reclaim retained
prefixes or pause active requests, allowing executable work to proceed. See
[resource controls](startup-configuration.md#context-and-memory).

A paused request keeps its committed output and protocol state. Recovery restores a retained
snapshot when available or rebuilds model state from retained input and committed tokens.
Replay does not resample or republish those tokens, but it consumes compute and can increase gaps in
the output stream. The policy and ownership rules are defined in
[Resource scheduling and context cache](maintainer/context-management.md).

Compatible prefixes are reused for both text and multimodal histories unless the server starts with
`--no-prefix-reuse`. A multimodal hit additionally requires matching model-specific token/position
metadata and media identity, including the prepared media digest, layout and consumer spans. Media
wholly inside a matched prefix skips Vision execution, while new suffix media is encoded normally. The pretty completion record
shows `cache N (P%, path)` using readable path labels; JSONL retains the exact
`prefix_cache_hit_tokens` and `prefix_reuse_path` fields (`root` or `checkpoint`). Reuse requires
matching KV, recurrent state, hidden state, selected-backend state and exact prefix identity.

Completed conversation endpoints serve direct continuations. A separate input checkpoint preserves
the stable boundary before a response that a later prompt may normalize or replace. With
`preserve_thinking=true`, that boundary precedes the response's generation prologue; with `false`,
it precedes the assistant turn whose closed reasoning may be omitted. The next request can therefore
recompute the changed suffix while retaining the preceding conversation. Capture follows these
semantic boundaries and shared-prefix hints.

Changing `preserve_thinking` or reasoning effort changes the rendered prompt where applicable;
already retained exact prefixes remain usable. An appended mid-conversation system message is an
ordinary suffix. Modifying, removing or moving a historical message changes the prefix and may
require an earlier checkpoint or a root prefill.

Speculative backends preserve protocol output shapes, stop behavior, and usage accounting. If a stop
truncates a multi-token MTP, DFlash or DFlash2 round, the Engine commits the exact accepted target prefix so
a following compatible turn can reuse it. Output-limit and context-capacity finishes map to
`length`/ `max_tokens`; ordinary model or string stops map to `stop`/ `end_turn`.

Function tools are rendered into the model prompt and generated calls are parsed into protocol
responses. NInfer does not execute tools. Tool framing and argument constraints follow the
[Tool constraints](#tool-constraints) contract.

Prompt-token usage includes chat-template and expanded media tokens. Generated-token usage comes
from accepted output token IDs, including a stop token whose decoded text may be withheld.
