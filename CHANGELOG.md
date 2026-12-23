# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.6.0] - 2026-12-23

Model catalog sync: the ZeroGPU API now serves `ergo-1.0`, Amazon's open-weight
Ergo, and the package gains a tool for it. Because Ergo now costs the most per
token, `ZeroGPUReasonGPTMiniTool` no longer calls itself the priciest tool.
Tool names and outputs are unchanged apart from the notes below.

### Added

- `ZeroGPUReasonErgoTool` (`zerogpu_reason_ergo`) calls `ergo-1.0`, an
  open-weight 1.1T-parameter mixture-of-experts model (55B active) for
  long-horizon agentic and software work that always reasons, with a 1M-token
  context. It is the priciest reasoning tool per token. The toolkit now
  returns thirty-eight tools instead of thirty-seven.

### Changed

- `ZeroGPUReasonGPTMiniTool`: its description said it was the priciest tool
  per token; `zerogpu_reason_ergo` now costs more, so it says only that tool
  costs more. The advice to prefer `zerogpu_reason_glm` for large inputs is
  unchanged.

## [1.5.0] - 2026-12-21

Model catalog sync: the ZeroGPU API now serves `deepseek-v4.1-flash-1214`,
DeepSeek's December 14 update of V4.1 Flash, and the package gains a tool for
it. Tool names and outputs are unchanged apart from the notes below.

### Added

- `ZeroGPUReasonDeepseek1214Tool` (`zerogpu_reason_deepseek_1214`) calls
  `deepseek-v4.1-flash-1214`, a pinned snapshot of DeepSeek V4.1 Flash updated
  for coding agents and computer use, with the same 1M-token context and price
  per token as `ZeroGPUReasonDeepseekTool`. The toolkit now returns
  thirty-seven tools instead of thirty-six.

## [1.4.0] - 2026-12-18

Model catalog sync. The ZeroGPU API no longer serves the two LFM2.5 nano chat
models. `ZeroGPUChatTool` stays as the general chat entry point and now calls
`deepseek-v4.1-flash`, and `ZeroGPUChatThinkingTool` is gone. The client
learns three endpoints the SDK does not model — `/v1/systemone`,
`/v1/audio/speech`, and file content parts on Chat Completions — so the package
now covers the `d1.2` decision model, `unlimited-ocr` document parsing, and
Chatterbox text-to-speech, alongside seven new chat and summarization models.
Several cost comparisons that agents route on no longer held and have been
corrected. Tool names and outputs are unchanged apart from the notes below.

### Added

- `ZeroGPUDecideD1Tool` (`zerogpu_decide_d1`) calls `d1.2` on
  `POST /v1/systemone`, the only endpoint it serves. Send the content as
  `state` (a string, object, or array) with 1 to 16 named `questions` — `noul`
  (yes/no), `choice`, or `score` — and get calibrated answers back under each
  question's name. No text is generated, so only input is billed.
- `ZeroGPUParseDocumentTool` (`zerogpu_parse_document`) calls
  `unlimited-ocr` to turn a PDF, scan, or image (PNG, JPEG, WebP, GIF, TIFF,
  BMP; up to 100 pages; an https URL, data URL, or base64) into Markdown, with
  tables as HTML and formulas as LaTeX. The document is sent as a `file`
  content part, with a 100-second timeout for this call only, and is billed at
  $0.001 per page.
- `ZeroGPUSynthesizeSpeechTool` (`zerogpu_synthesize_speech`) and
  `ZeroGPUSynthesizeSpeechChatterboxTool`
  (`zerogpu_synthesize_speech_chatterbox`) call `chatterbox-nano` (110M) and
  `chatterbox` (0.5B) on `POST /v1/audio/speech`. Each returns a short summary
  as the tool content and the MP3 bytes as `ToolMessage.artifact`, so the audio
  never enters the model's context.
- `ZeroGPUReasonDeepseek1017Tool` (`zerogpu_reason_deepseek_1017`) calls
  `deepseek-v4.1-flash-1017`, a pinned snapshot of DeepSeek V4.1 Flash so
  outputs stay stable, with the same 1M-token context and price per token as
  `ZeroGPUReasonDeepseekTool`.
- `ZeroGPUReasonMimoTool` (`zerogpu_reason_mimo`) calls `mimo-v2.6-flash`,
  Xiaomi's open-source 309B foundation model, for everyday chat, long-document
  analysis, and agentic tool use over a 1M-token context.
- `ZeroGPUReasonInklingTool` (`zerogpu_reason_inkling`) calls
  `inkling-2-mini`, an open-weight multimodal mixture-of-experts model (3.4B of
  26.4B parameters active) with a 1M-token context. It is now the cheapest
  reasoning tool per token, at half `glm-5.3-flash`'s price per input token.
- `ZeroGPUReasonBonsaiTool` (`zerogpu_reason_bonsai`) calls
  `ternary-bonsai-2-27b`, PrismML's 27B reasoning model for coding,
  mathematics, and tool calling over a 262K-token context.
- `ZeroGPUReasonGemmaTool` (`zerogpu_reason_gemma`) calls `gemma-4-31b-it`,
  Google DeepMind's 31B dense multimodal Gemma 4 model, over a 262K-token
  context.
- `ZeroGPUReasonGemma26BTool` (`zerogpu_reason_gemma_26b`) calls
  `gemma-4-26b-a4b-it`, the instruction-tuned Gemma 4 mixture-of-experts model
  (25.2B parameters), at half `gemma-4-31b-it`'s price per input token with the
  same 262K-token context.
- `ZeroGPUSummarize20BTool` (`zerogpu_summarize_20b`) calls `gpt-oss-20b`,
  OpenAI's open-weight mixture-of-experts model (21B parameters, 3.6B active)
  with a 131K-token context. It is the cheapest summarizer in the package.

### Changed

- `ZeroGPUChatTool` now calls `deepseek-v4.1-flash` (1M-token context,
  function calling) on Chat Completions. The API no longer serves
  `LFM2.5-1.2B-Instruct`, so the tool failed on every call; it stays as the
  general chat entry point and the fallback when no task-specific tool fits.
- `ZeroGPUReasonDeepseekTool`: its description said `deepseek-v4.1-flash`
  costs about three times as much per input token and three and a half times as
  much per output token as `glm-5.3-flash`. It now costs the same per input
  token and about two-thirds more per output token, and the description says
  so.
- `ZeroGPUReasonGLMTool`: its description called it the cheapest tool with a
  1M-token context. `inkling-2-mini` is now cheaper per token at the same
  context, and the description points agents at `ZeroGPUReasonInklingTool`.
- `ZeroGPUReasonTool` and `ZeroGPUReasonGPTNanoTool`: their descriptions
  pointed agents at the nano chat tools. `ZeroGPUReasonTool` now points at
  `ZeroGPUReasonInklingTool` for simple prompts, and `ZeroGPUReasonGPTNanoTool`
  points only at the purpose-built classifiers.

### Removed

- `ZeroGPUChatThinkingTool` (`zerogpu_chat_thinking`). The ZeroGPU API no
  longer serves `LFM2.5-1.2B-Thinking`, so the tool failed on every call.
  Remove it from your imports. Models that reason, such as `gpt-oss-120b`
  (`ZeroGPUReasonTool`), return their trace separately from the answer. With
  the tools added above, the toolkit now returns thirty-six tools instead of
  twenty-six.

## [1.3.0] - 2026-10-29

Model catalog sync. The ZeroGPU API no longer serves `glm-5.2`, so
`ZeroGPUReasonLongContextTool` — which failed on every call — is gone, and the
GLiNER models behind the structured-extraction and PII tools have moved to the
GLiNER2.5 generation. Five models the API has added since the last sync now
have tools: a multimodal Qwen reasoner, OpenAI's GPT-6 Luna, a cheaper 3B
summarizer, and two decision models for routing work. Tool names and outputs
are unchanged apart from the notes below.

### Added

- `ZeroGPUReasonQwenTool` (`zerogpu_reason_qwen`) calls `qwen3.6-35b-a3b`, a
  fast 35B mixture-of-experts model for document, screenshot, and content
  understanding, with structured output support over a 16K-token context — the
  smallest context of the reasoning tools.
- `ZeroGPUReasonGPT6LunaTool` (`zerogpu_reason_gpt6_luna`) calls `gpt-6-luna`,
  the most efficient model of OpenAI's GPT-6 family, with adjustable reasoning
  effort, function calling, and structured outputs over a 272K-token context.
  It costs half as much per input token as `ZeroGPUReasonGPTLunaTool` at the
  same context window.
- `ZeroGPUSummarize3BTool` (`zerogpu_summarize_3b`) calls
  `llama-3.2-3b-instruct-fast`, which shares `llama-3.1-8b-instruct-fast`'s
  summarization pipeline and 131K-token context at a third of its input price.
- `ZeroGPUDecideTool` (`zerogpu_decide`) calls `gliner2.5-decide-v1`, a
  zero-shot decision model for intent classification, agent and tool routing,
  triage, moderation decisions, and human handoff, answering several decisions
  in one call against options supplied at request time. It is the cheapest
  model in the package per input token.
- `ZeroGPUDecideToolsTool` (`zerogpu_decide_tools`) calls
  `zlm-v1-tool-decisions`, which picks the tool a request needs and generates
  the query or arguments to call it with in a single inference step, returning
  `NO_TOOL` when no tool is needed.

### Changed

- `ZeroGPUClassifyStructuredTool`, `ZeroGPUExtractEntitiesTool`, and
  `ZeroGPUExtractJSONTool` now call `gliner2.5-base-v1`. The ZeroGPU API no
  longer serves `gliner2-base-v1`, and `gliner2.5-base-v1` is the schema-based
  extraction model it serves in its place.
- `ZeroGPUExtractPIITool` and `ZeroGPURedactPIITool` now call
  `gliner2.5-multi-v1`, the multilingual GLiNER2.5 extraction model. The API no
  longer serves `gliner-multi-pii-v1`.
- `ZeroGPUReasonDeepseekTool`: the cost comparison in the tool description
  agents route on no longer held. `deepseek-v4.1-flash` costs about three times
  as much per input token and three and a half times as much per output token
  as `glm-5.3-flash` — not 40% and 60% more — so the preference for
  `ZeroGPUReasonGLMTool` at the same 1M-token context is now a wide one.
- `ZeroGPUReasonGPTMiniTool`: its description named the removed
  `ZeroGPUReasonLongContextTool` as the only pricier tool. `gpt-4.1-mini` is
  now the priciest model in the package per token, and the description says so.
- `ZeroGPUReasonGPTLunaTool`: its description now points agents at the cheaper
  `ZeroGPUReasonGPT6LunaTool`, which has the same 272K-token context.

### Removed

- `ZeroGPUReasonLongContextTool` (`zerogpu_reason_long_context`). The ZeroGPU
  API no longer serves `glm-5.2`, so the tool failed on every call. Remove it
  from your imports; `ZeroGPUReasonGLMTool` handles very large inputs at a
  1M-token context. With the five tools added above, the toolkit now returns
  twenty-six tools instead of twenty-two.

## [1.2.0] - 2026-09-21

Model catalog sync. The ZeroGPU API no longer serves `deepseek-v4-flash-0731`,
so `ZeroGPUReasonCodeTool` — which failed on every call — is gone, and the four
text-generation models the API has added since the last sync now have tools:
`glm-5.3-flash` picks up the coding and agentic work at a 1M-token context,
alongside three OpenAI models. Tool names and outputs are unchanged apart from
the notes below.

### Added

- `ZeroGPUReasonGLMTool` (`zerogpu_reason_glm`) calls `glm-5.3-flash`, Z.ai's
  efficient open-weight model for coding and long-horizon agent tasks, whose
  hybrid sparse and linear attention keeps long-context behaviour accurate
  across a 1M-token window, with function calling and adjustable reasoning
  effort. It is the cheapest tool with a 1M-token context.
- `ZeroGPUReasonGPTLunaTool` (`zerogpu_reason_gpt_luna`) calls `gpt-5.6-luna`,
  the cost-optimized model of OpenAI's GPT-5.6 family, with adjustable
  reasoning effort, function calling, and structured outputs over a 272K-token
  context.
- `ZeroGPUReasonGPTMiniTool` (`zerogpu_reason_gpt_mini`) calls `gpt-4.1-mini`,
  OpenAI's fast, cost-efficient GPT-4.1 model for instruction following and
  tool calling across a 1M-token context.
- `ZeroGPUReasonGPTNanoTool` (`zerogpu_reason_gpt_nano`) calls `gpt-5.4-nano`,
  the most cost-efficient model of OpenAI's GPT-5.4 family, built for
  high-volume, latency-sensitive classification, extraction, routing, and
  sub-agent work over a 400K-token context.

### Changed

- `ZeroGPUReasonDeepseekTool`: the cost comparison in the tool description
  agents route on pointed at the removed `ZeroGPUReasonCodeTool`. It now points
  at `ZeroGPUReasonGLMTool`, the tool that keeps the same 1M-token context —
  `deepseek-v4.1-flash` costs about 40% more per input token and 60% more per
  output token than `glm-5.3-flash`.

### Removed

- `ZeroGPUReasonCodeTool` (`zerogpu_reason_code`). The ZeroGPU API no longer
  serves `deepseek-v4-flash-0731`, so the tool failed on every call. Remove it
  from your imports; `ZeroGPUReasonGLMTool` covers the same coding and agentic
  work at the same 1M-token context. The toolkit now returns twenty-two tools
  instead of nineteen.

## [1.1.0] - 2026-09-17

Model catalog sync. Three models the ZeroGPU API now serves had no tool, so the
toolkit returns nineteen tools instead of sixteen: a second DeepSeek Flash
reasoning tool, a Llama Guard moderation tool, and a signal-extraction tool for
topics, keywords, and intent. Because `deepseek-v4.1-flash` matches
`deepseek-v4-flash-0731`'s 1M-token context window, `ZeroGPUReasonCodeTool` no
longer claims that window outright. Tool names and outputs are unchanged apart
from the notes below.

### Added

- `ZeroGPUReasonDeepseekTool` (`zerogpu_reason_deepseek`) calls
  `deepseek-v4.1-flash`, a sparse mixture-of-experts model with a 1M-token
  context window, function calling, and both fast and higher-effort reasoning
  modes. It costs about twice as much per input token as
  `ZeroGPUReasonCodeTool`, which has the same context window.
- `ZeroGPUModerateTool` (`zerogpu_moderate`) calls `llama-guard-4-12b` (12B
  parameters, 160K-token context) and returns a safe / unsafe verdict plus the
  policy categories a violation matched — for chat moderation, prompt and
  response filtering, policy enforcement, and agent guardrails.
- `ZeroGPUExtractSignalsTool` (`zerogpu_extract_signals`) calls
  `zlm-v1-signal-extract` (80M parameters), which turns a passage into
  structured contextual signals — topics, keywords, intent — in one call, for
  content enrichment, ad targeting, agent routing, and analytics pipelines.
- The toolkit now returns nineteen tools instead of sixteen.

### Changed

- `ZeroGPUReasonCodeTool`: `deepseek-v4-flash-0731` no longer has the largest
  context window on the platform on its own — `deepseek-v4.1-flash` matches its
  1M tokens. The tool description agents route on now says the two tie on
  context and that this tool is the cheaper of them, instead of pointing at a
  single long-context alternative.

## [1.0.0] - 2026-09-16

Model catalog sync. `ZeroGPUFollowUpQuestionsTool` is gone — the ZeroGPU API no
longer serves the model behind it, so every call it made was already failing.
`ZeroGPUReasonCodeTool` follows its model to a version-pinned id, and the
long-context tool had been advertising a context window four times larger than
`glm-5.2` actually has, which was steering agents toward the most expensive
model on the platform for inputs that never needed it. Tool names and outputs
are unchanged apart from the notes below.

### Changed

- `ZeroGPUReasonCodeTool` now calls `deepseek-v4-flash-0731`. The API renamed
  `deepseek-v4-flash`, and the old id no longer resolves. The model's 284B
  parameters and 1,048,576-token context window are unchanged.
- `ZeroGPUReasonLongContextTool`: `glm-5.2`'s context window is 262K, not 1M.
  Corrected in the tool description agents route on, its docstring, and the
  README. It remains the most capable and priciest ZeroGPU model, but at roughly
  six to seven times `zerogpu_reason` per token rather than twenty. Because
  `deepseek-v4-flash-0731` now has the largest context window in the catalog,
  `ZeroGPUReasonCodeTool` no longer defers to this tool on sheer input size.
- `ZeroGPUReasonTool`: `gpt-oss-120b` has 120B parameters, not 117B.
- `ZeroGPUReasonMultilingualTool`: `qwen3-30b-a3b-fp8` has 30B parameters, not
  30.5B.

### Removed

- `ZeroGPUFollowUpQuestionsTool` (`zerogpu_followup_questions`).
  `zlm-v1-followup-questions-edge` is no longer served by the ZeroGPU API, so
  the tool failed on every call. Remove it from your imports; the toolkit now
  returns sixteen tools instead of seventeen.

## [0.2.4] - 2026-07-30

Catches the package up with the ZeroGPU API spec. Four models published in the
API reference had no tool — the two large open-weight reasoning models, the
follow-up question generator, and the domain-level IAB classifier — and the
enriched IAB classifier had moved to a `v2` model id that the package was not
sending. All four are now first-class tools and the stale id is fixed.

The catalog then gained two more open-weight text-generation models, `glm-5.2`
and `deepseek-v4-flash`, both with a 1,048,576-token context window. Those are
wrapped too, taking the toolkit from eleven tools to seventeen.

The spec also made `x-project-id` optional, so the project id is no longer
required here either. Testing the new models against the live API turned up two
bugs on the existing surface: summarization had stopped working entirely, and
reasoning models would have returned their scratchpad instead of their answer.
Both are fixed.

### Added

- `ZeroGPUReasonTool` (`gpt-oss-120b`) — a 117B open-weight model with a 131K
  context window, for prompts that need more reasoning headroom than the nano
  edge models.
- `ZeroGPUReasonMultilingualTool` (`qwen3-30b-a3b-fp8`) — reasoning across
  100+ languages. Served on the Chat Completions endpoint only, so it does not
  route through the Responses API.
- `ZeroGPUReasonLongContextTool` (`glm-5.2`) — a 753B MoE model with a
  1,048,576-token context, for inputs that do not fit `zerogpu_reason`'s 131K:
  whole repositories, book-length documents, long agent transcripts. The most
  capable model on the platform and by a wide margin the most expensive —
  \$1.10 / \$3.50 per 1M input/output tokens, roughly twenty times
  `gpt-oss-120b` — so the tool description steers agents away from it unless
  the input genuinely requires the context. Chat Completions only.
- `ZeroGPUReasonCodeTool` (`deepseek-v4-flash`) — a 284B MoE model (13B active
  per token) with the same 1M context, tuned for coding and agentic workflows,
  at \$0.07 / \$0.14 per 1M. Chat Completions only. Note that this model is
  published in the API reference but not yet served: it currently returns
  `404 model_not_found`. The tool is correct per the spec and will work once
  the platform enables it.
- `ZeroGPUFollowUpQuestionsTool` (`zlm-v1-followup-questions-edge`) — returns
  the questions a reader would naturally ask next, as a `list[str]` (the model
  emits a JSON array; newline-delimited output is accepted as a fallback).
- `ZeroGPUClassifyDomainTool` (`zlm-v1-iab-domain-classifier`) — maps a bare
  domain name (e.g. `nytimes.com`) to IAB categories, topics, keywords, and
  user intent without fetching the page. Takes a `domain` argument rather than
  `text`, via the new `DomainInput` schema.
- `ZeroGPUClient.chat()` / `ZeroGPUClient.achat()`, reinstating the Chat
  Completions path (removed in 0.2.0) because `qwen3-30b-a3b-fp8` is not served
  on `/v1/responses`, and `llama-3.1-8b-instruct-fast` is no longer reachable
  there. Like the Responses path, it recovers the reply from the response body
  when the SDK raises `ParsingError` on a 2xx.
- `tests/unit_tests/test_models.py`, pinning every tool to the model id listed
  in the API spec's `model` enum so a server-side rename fails in CI rather
  than at request time.
- HTTP `402 Payment Required` from the ZeroGPU API now maps to a clear
  `ZeroGPUError` ("payment required … check your plan and billing details")
  instead of the generic "request failed" message.

### Changed

- The project id is now **optional**, matching the API spec, which documents
  `x-project-id` as an optional header that scopes a request to a project.
  Constructing a tool or toolkit without `ZEROGPU_PROJECT_ID` no longer raises;
  requests simply go out unscoped. The API key is still required.

### Fixed

- `ZeroGPUSummarizeTool` works again. `llama-3.1-8b-instruct-fast` rejects the
  Responses API's plain-string `input` with `invalid_prompt` ("required
  properties at '/' are 'prompt' ... 'messages'"), so every summarize call was
  failing; it now goes through Chat Completions, where that model is served. It
  also sends a short summarize instruction, without which the model replies
  conversationally to the passage and truncates mid-sentence at the completion
  cap.
- `ZeroGPUClient` no longer returns a reasoning model's scratchpad in place of
  its answer. `gpt-oss-120b` prepends a `reasoning` output item whose block
  also carries a `text` field, and the old "first text block wins" extraction
  would have returned that trace; the `output_text` block is now selected by
  type, with the previous behaviour kept as a fallback for models that do not
  tag their blocks.
- `ZeroGPUClassifyIABEnrichedTool` now calls
  `zlm-v2-iab-classify-edge-enriched`, the id published in the API spec. The
  package was still sending `zlm-v1-iab-classify-edge-enriched`, which the API
  currently still serves as an alias but no longer documents.
- `ZeroGPUClassifyIABEnrichedTool`'s docstring still named the `v1` id after
  the constant had moved to `v2`, so the rendered API documentation contradicted
  what the tool actually sent.
- `tests/integration_tests/test_compile.py` asserted a hard-coded tool count of
  eleven and had been failing since the count moved to fifteen. CI runs only the
  unit tests, so nothing caught it. It now tracks `ALL_TOOL_CLASSES`.

## [0.2.3] - 2026-06-08

Bug-fix release. Every tool call failed against the current ZeroGPU API
because of a response-schema mismatch, and chat tools rejected a `system`
prompt. Both are fixed; no public API changes.

### Fixed

- Tool calls no longer fail when the API response shape drifts from the
  `zerogpu-api` SDK's model (the server returns `created_at` while the pinned
  SDK expects `created`). `ZeroGPUClient` now recovers the output text from the
  response body when the SDK raises `ParsingError` on an otherwise successful
  (2xx) response, so all tools work again out of the box.
- The `system` argument on `ZeroGPUChatTool` and `ZeroGPUChatThinkingTool` no
  longer triggers a `400 invalid_request_error`. The passage is sent as a
  plain-string `input` and the system prompt is carried as the Responses API
  `instructions` field, instead of a system/user message list that the
  endpoint rejects.

## [0.2.2] - 2026-06-03

Documentation-only release: adds the ZeroGPU logo to the README so it renders
on the PyPI project page. The library is unchanged since 0.2.1.

### Changed

- `README.md` now opens with the ZeroGPU logo (`assets/logo.png`, referenced
  by absolute URL so PyPI renders it).

## [0.2.1] - 2026-06-03

First release published to PyPI. The library is unchanged since 0.2.0 — this
release establishes the automated release pipeline: tagged versions are built,
published to PyPI via Trusted Publishing (OIDC), and turned into GitHub
releases whose notes come straight from this changelog.

### Added

- CI `changelog` job that fails pull requests changing package code without a
  matching `CHANGELOG.md` update.

### Changed

- The `Release` workflow now creates the GitHub release from the matching
  `## [X.Y.Z]` section of this changelog (titled `langchain-zerogpu X.Y.Z`,
  with an install block and the built artifacts attached) instead of
  auto-generated notes, and publishes to PyPI via Trusted Publishing.

## [0.2.0] - 2026-06-02

### Changed

- All eleven tools now route through the ZeroGPU Responses API. `ZeroGPUChatTool`
  and `ZeroGPUChatThinkingTool` were migrated off chat completions onto
  `responses.create_response`, so every tool shares one SDK surface; a system
  prompt is carried as a system/user message pair.
- `__version__` is now derived from the installed distribution metadata via
  `importlib.metadata`, making `pyproject.toml` the single source of truth for
  the version.
- Adopted the canonical ZeroGPU product description across the package metadata,
  README, and docstrings.

### Removed

- `ZeroGPUClient.chat()` / `ZeroGPUClient.achat()` and the chat-completions
  response handling, superseded by the Responses API path.

### Fixed

- Corrected the summarize model identifier to `llama-3.1-8b-instruct-fast`
  (previously the hyphenated `llama-3-1-8b-instruct-fast`).

## [0.1.0] - 2026-06-01

### Added

- Initial release of `langchain-zerogpu`.
- Eleven LangChain `BaseTool` subclasses wrapping ZeroGPU small/nano language model tasks:
  - `ZeroGPUChatTool` (`LFM2.5-1.2B-Instruct`)
  - `ZeroGPUChatThinkingTool` (`LFM2.5-1.2B-Thinking`)
  - `ZeroGPUSummarizeTool` (`llama-3.1-8b-instruct-fast`)
  - `ZeroGPUClassifyIABTool` (`zlm-v1-iab-classify-edge`)
  - `ZeroGPUClassifyIABEnrichedTool` (`zlm-v1-iab-classify-edge-enriched`)
  - `ZeroGPUClassifyZeroShotTool` (`deberta-v3-small`)
  - `ZeroGPUClassifyStructuredTool` (`gliner2-base-v1`)
  - `ZeroGPUExtractEntitiesTool` (`gliner2-base-v1`)
  - `ZeroGPUExtractPIITool` (`gliner-multi-pii-v1`)
  - `ZeroGPURedactPIITool` (`gliner-multi-pii-v1`)
  - `ZeroGPUExtractJSONTool` (`gliner2-base-v1`)
- `ZeroGPUToolkit` bundling all eleven tools behind a single shared client.
- Credential resolution from constructor arguments or the `ZEROGPU_API_KEY` /
  `ZEROGPU_PROJECT_ID` environment variables, with the API key stored as a
  `pydantic.SecretStr`.
- Synchronous and asynchronous execution for every tool via the official
  `zerogpu-api` SDK.
- Clear error messages for authentication (401), access (403), rate-limit
  (429), server (5xx), and network failures.

[1.6.0]: https://github.com/zerogpu/langchain-zerogpu/compare/v1.5.0...v1.6.0
[1.5.0]: https://github.com/zerogpu/langchain-zerogpu/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/zerogpu/langchain-zerogpu/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/zerogpu/langchain-zerogpu/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/zerogpu/langchain-zerogpu/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/zerogpu/langchain-zerogpu/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/zerogpu/langchain-zerogpu/compare/v0.2.4...v1.0.0
[0.2.4]: https://github.com/zerogpu/langchain-zerogpu/compare/v0.2.3...v0.2.4
[0.2.3]: https://github.com/zerogpu/langchain-zerogpu/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/zerogpu/langchain-zerogpu/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/zerogpu/langchain-zerogpu/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/zerogpu/langchain-zerogpu/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/zerogpu/langchain-zerogpu/releases/tag/v0.1.0
