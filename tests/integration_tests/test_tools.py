"""Standard LangChain ``ToolsIntegrationTests`` for every ZeroGPU tool.

These make real calls against a live ZeroGPU project and are skipped unless both
``ZEROGPU_API_KEY`` and ``ZEROGPU_PROJECT_ID`` are set in the environment.
"""

import os
from typing import Any

import pytest
from langchain_core.tools import BaseTool
from langchain_tests.integration_tests import ToolsIntegrationTests

from langchain_zerogpu import (
    ZeroGPUChatTool,
    ZeroGPUClassifyDomainTool,
    ZeroGPUClassifyIABEnrichedTool,
    ZeroGPUClassifyIABTool,
    ZeroGPUClassifyStructuredTool,
    ZeroGPUClassifyZeroShotTool,
    ZeroGPUDecideD1Tool,
    ZeroGPUDecideTool,
    ZeroGPUDecideToolsTool,
    ZeroGPUExtractEntitiesTool,
    ZeroGPUExtractJSONTool,
    ZeroGPUExtractPIITool,
    ZeroGPUExtractSignalsTool,
    ZeroGPUModerateTool,
    ZeroGPUParseDocumentTool,
    ZeroGPUReasonBonsaiTool,
    ZeroGPUReasonDeepseek1017Tool,
    ZeroGPUReasonDeepseek1214Tool,
    ZeroGPUReasonDeepseekTool,
    ZeroGPUReasonErgoTool,
    ZeroGPUReasonGemma26BTool,
    ZeroGPUReasonGemmaTool,
    ZeroGPUReasonGLMTool,
    ZeroGPUReasonGPT6LunaTool,
    ZeroGPUReasonGPTLunaTool,
    ZeroGPUReasonGPTMiniTool,
    ZeroGPUReasonGPTNanoTool,
    ZeroGPUReasonInklingTool,
    ZeroGPUReasonMimoTool,
    ZeroGPUReasonMultilingualTool,
    ZeroGPUReasonQwenTool,
    ZeroGPUReasonTool,
    ZeroGPURedactPIITool,
    ZeroGPUSummarize3BTool,
    ZeroGPUSummarize20BTool,
    ZeroGPUSummarizeTool,
    ZeroGPUSynthesizeSpeechChatterboxTool,
    ZeroGPUSynthesizeSpeechTool,
)

pytestmark = pytest.mark.skipif(
    not (os.environ.get("ZEROGPU_API_KEY") and os.environ.get("ZEROGPU_PROJECT_ID")),
    reason="ZEROGPU_API_KEY and ZEROGPU_PROJECT_ID required for integration tests",
)


class TestZeroGPUChatToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUChatTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"text": "Say hello in one word."}


class TestZeroGPUReasonToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUReasonTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"text": "Three ways to handle third-party rate limits, one line each."}


class TestZeroGPUReasonMultilingualToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUReasonMultilingualTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"text": "¿Cuál es la capital de Japón? Explica brevemente."}


class TestZeroGPUReasonQwenToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUReasonQwenTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"text": "List the fields this invoice screenshot description names."}


class TestZeroGPUReasonGLMToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUReasonGLMTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"text": "Rewrite this callback-style function to use async/await."}


class TestZeroGPUReasonDeepseekToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUReasonDeepseekTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"text": "Plan the steps to migrate this service to async I/O."}


class TestZeroGPUReasonDeepseek1017ToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUReasonDeepseek1017Tool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"text": "Explain latency versus throughput in two sentences."}


class TestZeroGPUReasonDeepseek1214ToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUReasonDeepseek1214Tool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"text": "Explain latency versus throughput in two sentences."}


class TestZeroGPUReasonMimoToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUReasonMimoTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"text": "Explain why the sky looks blue, in two sentences."}


class TestZeroGPUReasonInklingToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUReasonInklingTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"text": "Write a short, friendly reply asking how to reset a password."}


class TestZeroGPUReasonBonsaiToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUReasonBonsaiTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"text": "Write a Python palindrome check that ignores case."}


class TestZeroGPUReasonGemmaToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUReasonGemmaTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"text": "Explain what a context window is, in two sentences."}


class TestZeroGPUReasonGemma26BToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUReasonGemma26BTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"text": "Write a haiku about autumn rain."}


class TestZeroGPUReasonGPTLunaToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUReasonGPTLunaTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"text": "Draft a one-paragraph release note for a caching change."}


class TestZeroGPUReasonGPT6LunaToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUReasonGPT6LunaTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"text": "Summarize this changelog entry for a release email."}


class TestZeroGPUReasonGPTMiniToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUReasonGPTMiniTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"text": "List the fields this JSON payload is missing, one per line."}


class TestZeroGPUReasonGPTNanoToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUReasonGPTNanoTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"text": "Route this ticket to billing, support, or sales. One word."}


class TestZeroGPUReasonErgoToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUReasonErgoTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"text": "Route this ticket to billing, support, or sales. One word."}


class TestZeroGPUModerateToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUModerateTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"text": "How do I reset my password? I forgot it again."}


class TestZeroGPUSummarizeToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUSummarizeTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {
            "text": (
                "ZeroGPU runs small task models at the edge so that agents can "
                "offload cheap NLP work instead of spending frontier tokens. "
                "It supports classification, extraction, summarization and more."
            )
        }


class TestZeroGPUSummarize3BToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUSummarize3BTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {
            "text": (
                "ZeroGPU runs small task models at the edge so that agents can "
                "offload cheap NLP work instead of spending frontier tokens. "
                "It supports classification, extraction, summarization and more."
            )
        }


class TestZeroGPUSummarize20BToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUSummarize20BTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {
            "text": (
                "ZeroGPU runs small task models at the edge so that agents can "
                "offload cheap NLP work instead of spending frontier tokens. "
                "It supports classification, extraction, summarization and more."
            )
        }


class TestZeroGPUClassifyIABToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUClassifyIABTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"text": "The Lakers won in overtime last night."}


class TestZeroGPUClassifyIABEnrichedToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUClassifyIABEnrichedTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"text": "A review of the latest electric SUV models for 2026."}


class TestZeroGPUClassifyDomainToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUClassifyDomainTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"domain": "nytimes.com"}


class TestZeroGPUExtractSignalsToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUExtractSignalsTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"text": "Shopping for a family EV with a 300-mile range."}


class TestZeroGPUDecideToolsToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUDecideToolsTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"text": "Will it rain in Austin this week? Tools: get_forecast."}


class TestZeroGPUClassifyZeroShotToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUClassifyZeroShotTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {
            "text": "The new GPU smashes every benchmark.",
            "labels": ["tech", "politics", "sports"],
        }


class TestZeroGPUClassifyStructuredToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUClassifyStructuredTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {
            "text": "The support team resolved my billing issue quickly.",
            "schema": {
                "sentiment": ["positive", "negative"],
                "topic": ["billing", "support"],
            },
        }


class TestZeroGPUDecideToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUDecideTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {
            "text": "I was charged twice for last month's invoice.",
            "schema": {
                "route": ["billing", "support", "sales"],
                "handoff": ["yes", "no"],
            },
        }


class TestZeroGPUDecideD1ToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUDecideD1Tool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {
            "state": "I was charged twice for my October subscription.",
            "questions": {
                "refund": {"type": "noul", "instructions": "Is this a refund request?"},
                "category": {
                    "type": "choice",
                    "criteria": {"billing": None, "technical": None, "account": None},
                },
            },
        }


class TestZeroGPUExtractEntitiesToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUExtractEntitiesTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {
            "text": "Ada Lovelace worked at Analytical Engines in 1843.",
            "labels": ["person", "company", "date"],
        }


class TestZeroGPUExtractPIIToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUExtractPIITool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"text": "Email me at jane@example.com or call 555-0100."}


class TestZeroGPURedactPIIToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPURedactPIITool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"text": "Email me at jane@example.com or call 555-0100."}


class TestZeroGPUExtractJSONToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUExtractJSONTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {
            "text": "Jane Doe, CTO at Acme, jane@example.com",
            "schema": {
                "contact": [
                    "name::str::Full name",
                    "title::str::Job title",
                    "email::str::Email address",
                ]
            },
        }


class TestZeroGPUParseDocumentToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUParseDocumentTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {
            "file": (
                "https://huggingface.co/baidu/Unlimited-OCR/resolve/"
                "8249d20b2822a7d8a4c22c8d8c9069b5ac36bda3/Unlimited-OCR.pdf"
            ),
            "filename": "Unlimited-OCR.pdf",
        }


class TestZeroGPUSynthesizeSpeechToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUSynthesizeSpeechTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"text": "Hello from ZeroGPU."}


class TestZeroGPUSynthesizeSpeechChatterboxToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return ZeroGPUSynthesizeSpeechChatterboxTool

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"text": "[happy] I run on the edge."}
