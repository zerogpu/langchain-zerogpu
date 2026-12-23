"""Pin every tool to the model id published in the ZeroGPU API spec.

Model identifiers are versioned server-side (the enriched IAB classifier moved
from `zlm-v1-...` to `zlm-v2-...`), and a stale id fails only at request time
with a 403/404. Pinning them here catches the drift in CI instead.
"""

from langchain_zerogpu.tools import ALL_TOOL_CLASSES

# Model ids as listed in the `model` enum of the ZeroGPU OpenAPI spec.
EXPECTED_MODELS = {
    "zerogpu_chat": "deepseek-v4.1-flash",
    "zerogpu_reason": "gpt-oss-120b",
    "zerogpu_reason_multilingual": "qwen3-30b-a3b-fp8",
    "zerogpu_reason_qwen": "qwen3.6-35b-a3b",
    "zerogpu_reason_glm": "glm-5.3-flash",
    "zerogpu_reason_deepseek": "deepseek-v4.1-flash",
    "zerogpu_reason_deepseek_1017": "deepseek-v4.1-flash-1017",
    "zerogpu_reason_deepseek_1214": "deepseek-v4.1-flash-1214",
    "zerogpu_reason_mimo": "mimo-v2.6-flash",
    "zerogpu_reason_inkling": "inkling-2-mini",
    "zerogpu_reason_bonsai": "ternary-bonsai-2-27b",
    "zerogpu_reason_gemma": "gemma-4-31b-it",
    "zerogpu_reason_gemma_26b": "gemma-4-26b-a4b-it",
    "zerogpu_reason_gpt_luna": "gpt-5.6-luna",
    "zerogpu_reason_gpt6_luna": "gpt-6-luna",
    "zerogpu_reason_gpt_mini": "gpt-4.1-mini",
    "zerogpu_reason_gpt_nano": "gpt-5.4-nano",
    "zerogpu_reason_ergo": "ergo-1.0",
    "zerogpu_moderate": "llama-guard-4-12b",
    "zerogpu_summarize": "llama-3.1-8b-instruct-fast",
    "zerogpu_summarize_3b": "llama-3.2-3b-instruct-fast",
    "zerogpu_summarize_20b": "gpt-oss-20b",
    "zerogpu_classify_iab": "zlm-v1-iab-classify-edge",
    "zerogpu_classify_iab_enriched": "zlm-v2-iab-classify-edge-enriched",
    "zerogpu_classify_domain": "zlm-v1-iab-domain-classifier",
    "zerogpu_extract_signals": "zlm-v1-signal-extract",
    "zerogpu_decide_tools": "zlm-v1-tool-decisions",
    "zerogpu_classify_zero_shot": "deberta-v3-small",
    "zerogpu_classify_structured": "gliner2.5-base-v1",
    "zerogpu_decide": "gliner2.5-decide-v1",
    "zerogpu_decide_d1": "d1.2",
    "zerogpu_extract_entities": "gliner2.5-base-v1",
    "zerogpu_extract_pii": "gliner2.5-multi-v1",
    "zerogpu_redact_pii": "gliner2.5-multi-v1",
    "zerogpu_extract_json": "gliner2.5-base-v1",
    "zerogpu_parse_document": "unlimited-ocr",
    "zerogpu_synthesize_speech": "chatterbox-nano",
    "zerogpu_synthesize_speech_chatterbox": "chatterbox",
}


def test_every_tool_has_a_pinned_model() -> None:
    tool_names = {
        tool_cls.model_fields["name"].default for tool_cls in ALL_TOOL_CLASSES
    }
    assert tool_names == set(EXPECTED_MODELS)


def test_model_constants_match_the_api_spec() -> None:
    from langchain_zerogpu import tools

    assert tools.MODEL_CHAT == EXPECTED_MODELS["zerogpu_chat"]
    assert tools.MODEL_REASON == EXPECTED_MODELS["zerogpu_reason"]
    assert (
        tools.MODEL_REASON_MULTILINGUAL
        == EXPECTED_MODELS["zerogpu_reason_multilingual"]
    )
    assert tools.MODEL_REASON_QWEN == EXPECTED_MODELS["zerogpu_reason_qwen"]
    assert tools.MODEL_REASON_GLM == EXPECTED_MODELS["zerogpu_reason_glm"]
    assert tools.MODEL_REASON_DEEPSEEK == EXPECTED_MODELS["zerogpu_reason_deepseek"]
    assert (
        tools.MODEL_REASON_DEEPSEEK_1017
        == EXPECTED_MODELS["zerogpu_reason_deepseek_1017"]
    )
    assert (
        tools.MODEL_REASON_DEEPSEEK_1214
        == EXPECTED_MODELS["zerogpu_reason_deepseek_1214"]
    )
    assert tools.MODEL_REASON_MIMO == EXPECTED_MODELS["zerogpu_reason_mimo"]
    assert tools.MODEL_REASON_INKLING == EXPECTED_MODELS["zerogpu_reason_inkling"]
    assert tools.MODEL_REASON_BONSAI == EXPECTED_MODELS["zerogpu_reason_bonsai"]
    assert tools.MODEL_REASON_GEMMA == EXPECTED_MODELS["zerogpu_reason_gemma"]
    assert tools.MODEL_REASON_GEMMA_26B == EXPECTED_MODELS["zerogpu_reason_gemma_26b"]
    assert tools.MODEL_REASON_GPT_LUNA == EXPECTED_MODELS["zerogpu_reason_gpt_luna"]
    assert tools.MODEL_REASON_GPT6_LUNA == EXPECTED_MODELS["zerogpu_reason_gpt6_luna"]
    assert tools.MODEL_REASON_GPT_MINI == EXPECTED_MODELS["zerogpu_reason_gpt_mini"]
    assert tools.MODEL_REASON_GPT_NANO == EXPECTED_MODELS["zerogpu_reason_gpt_nano"]
    assert tools.MODEL_REASON_ERGO == EXPECTED_MODELS["zerogpu_reason_ergo"]
    assert tools.MODEL_MODERATE == EXPECTED_MODELS["zerogpu_moderate"]
    assert tools.MODEL_SUMMARIZE == EXPECTED_MODELS["zerogpu_summarize"]
    assert tools.MODEL_SUMMARIZE_3B == EXPECTED_MODELS["zerogpu_summarize_3b"]
    assert tools.MODEL_SUMMARIZE_20B == EXPECTED_MODELS["zerogpu_summarize_20b"]
    assert tools.MODEL_IAB == EXPECTED_MODELS["zerogpu_classify_iab"]
    assert tools.MODEL_IAB_ENRICHED == EXPECTED_MODELS["zerogpu_classify_iab_enriched"]
    assert tools.MODEL_IAB_DOMAIN == EXPECTED_MODELS["zerogpu_classify_domain"]
    assert tools.MODEL_EXTRACT_SIGNALS == EXPECTED_MODELS["zerogpu_extract_signals"]
    assert tools.MODEL_DECIDE_TOOLS == EXPECTED_MODELS["zerogpu_decide_tools"]
    assert tools.MODEL_ZERO_SHOT == EXPECTED_MODELS["zerogpu_classify_zero_shot"]
    assert tools.MODEL_GLINER == EXPECTED_MODELS["zerogpu_classify_structured"]
    assert tools.MODEL_DECIDE == EXPECTED_MODELS["zerogpu_decide"]
    assert tools.MODEL_DECIDE_D1 == EXPECTED_MODELS["zerogpu_decide_d1"]
    assert tools.MODEL_PII == EXPECTED_MODELS["zerogpu_extract_pii"]
    assert tools.MODEL_PARSE_DOCUMENT == EXPECTED_MODELS["zerogpu_parse_document"]
    assert tools.MODEL_SPEECH == EXPECTED_MODELS["zerogpu_synthesize_speech"]
    assert (
        tools.MODEL_SPEECH_CHATTERBOX
        == EXPECTED_MODELS["zerogpu_synthesize_speech_chatterbox"]
    )
