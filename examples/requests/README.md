# Request Fixtures for `ninfer-serve` and `ninfer-router`

Curated, self-contained request fixtures covering short smoke tests, multi-turn chat, code review,
reasoning/thinking, structured output, long-context needle-in-a-haystack (8K / 64K), images,
multi-image comparison, video, and mixed multimodal turns.

All media assets under `media/` are project-authored deterministic fixtures. `send_request.py`
uses only the Python standard library and encodes local relative media paths as OpenAI data URIs
before posting to `/v1/chat/completions`.

## Quick Start

Start `ninfer-serve` (port `8000` by default) or `ninfer-router` (port `8080` by default), then
submit any fixture from the repository root:

```bash
# 1. Text smoke test (expected answer: 42)
python3 examples/requests/send_request.py \
  examples/requests/messages/text_smoke_zh.json \
  --no-thinking --max-tokens 16

# 2. Streaming reasoning request
python3 examples/requests/send_request.py \
  examples/requests/messages/thinking_logic_grid.json \
  --stream --max-tokens 4096

# 3. Vision / video fixture (requires ninfer-serve with --vision 1)
python3 examples/requests/send_request.py \
  examples/requests/messages/image_chart.json \
  --no-thinking --max-tokens 64

python3 examples/requests/send_request.py \
  examples/requests/messages/video_temporal.json \
  --no-thinking --max-tokens 64

# 4. Inspect the exact OpenAI JSON payload without calling a server
python3 examples/requests/send_request.py \
  examples/requests/messages/mixed_image_video.json --dry-run
```

If `--model` is omitted, `send_request.py` queries `GET /v1/models` automatically. Pass
`--base-url http://127.0.0.1:8080` when targeting `ninfer-router`.

## Fixture Index

| Fixture | Category | Reference Observation |
|---|---|---|
| `messages/text_smoke_zh.json` | Text smoke | `42` |
| `messages/text_chat_history.json` | Multi-turn recall | `Cedar\|2041-09-17\|37` |
| `messages/text_code_review.json` | Code diagnosis | Empty input divides by zero; handle empty input explicitly |
| `messages/thinking_logic_grid.json` | Reasoning | Logic grid deduction (enable thinking) |
| `messages/long_decode_aime26_01.json` | Math reasoning | AIME problem (`277`) |
| `messages/scenario_structured_jsonl.json` | Structured output | 160 strict JSONL records (`RUN-0001`…) |
| `messages/scenario_structured_sql.json` | Structured SQL | PostgreSQL schema, 80 rows, 2 views, 6 queries |
| `messages/scenario_translation_markdown.json` | Bilingual Markdown | Markdown table, JSON block, bilingual glossary |
| `messages/long_niah_8k.json` | Long context (8K) | Needle retrieval inside 8K haystack |
| `messages/long_niah_64k.json` | Long context (64K) | Needle retrieval inside 64K haystack |
| `messages/image_chart.json` | Single image | `NIFER VISION 731`; 3 red circles; blue square left of green triangle |
| `messages/image_natural.json` | Single image scene | Mailbox `24`; sun on the right |
| `messages/multi_image_compare.json` | Multi-image diff | Left count 2, right count 3, added yellow star |
| `messages/video_temporal.json` | Video | Red circle moves; green `3`; blue square visible; ending `9` |
| `messages/mixed_image_video.json` | Image + video | `NIFER-9` |
| `messages/thinking_multimodal_checksum.json` | Multimodal reasoning | Cross-asset checksum with thinking enabled |
