"""Confirm every public class is importable from the package root."""

from langchain_zerogpu import __all__

EXPECTED = [
    "ZeroGPUChatTool",
    "ZeroGPUReasonTool",
    "ZeroGPUReasonMultilingualTool",
    "ZeroGPUReasonQwenTool",
    "ZeroGPUReasonGLMTool",
    "ZeroGPUReasonDeepseekTool",
    "ZeroGPUReasonDeepseek1017Tool",
    "ZeroGPUReasonDeepseek1214Tool",
    "ZeroGPUReasonMimoTool",
    "ZeroGPUReasonInklingTool",
    "ZeroGPUReasonBonsaiTool",
    "ZeroGPUReasonGemmaTool",
    "ZeroGPUReasonGemma26BTool",
    "ZeroGPUReasonGPTLunaTool",
    "ZeroGPUReasonGPT6LunaTool",
    "ZeroGPUReasonGPTMiniTool",
    "ZeroGPUReasonGPTNanoTool",
    "ZeroGPUReasonErgoTool",
    "ZeroGPUModerateTool",
    "ZeroGPUSummarizeTool",
    "ZeroGPUSummarize3BTool",
    "ZeroGPUSummarize20BTool",
    "ZeroGPUClassifyIABTool",
    "ZeroGPUClassifyIABEnrichedTool",
    "ZeroGPUClassifyDomainTool",
    "ZeroGPUExtractSignalsTool",
    "ZeroGPUDecideToolsTool",
    "ZeroGPUClassifyZeroShotTool",
    "ZeroGPUClassifyStructuredTool",
    "ZeroGPUDecideTool",
    "ZeroGPUDecideD1Tool",
    "ZeroGPUExtractEntitiesTool",
    "ZeroGPUExtractPIITool",
    "ZeroGPURedactPIITool",
    "ZeroGPUExtractJSONTool",
    "ZeroGPUParseDocumentTool",
    "ZeroGPUSynthesizeSpeechTool",
    "ZeroGPUSynthesizeSpeechChatterboxTool",
    "ZeroGPUToolkit",
]


def test_all_public_names_exported() -> None:
    for name in EXPECTED:
        assert name in __all__, f"{name} missing from __all__"


def test_all_tool_classes_importable() -> None:
    import langchain_zerogpu as pkg

    tool_names = [name for name in EXPECTED if name != "ZeroGPUToolkit"]
    assert len(tool_names) == 38
    for name in tool_names:
        assert hasattr(pkg, name), f"{name} not importable from package root"


def test_toolkit_importable() -> None:
    from langchain_zerogpu import ZeroGPUToolkit

    assert ZeroGPUToolkit is not None
