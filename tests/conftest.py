"""conftest.py — inject vllm mocks before any plugin module is imported."""
import sys
import logging
from dataclasses import dataclass, field
from typing import Optional, List, Any
from unittest.mock import MagicMock


# ---------------------------------------------------------------------------
# Concrete mock classes used as base classes or data holders
# ---------------------------------------------------------------------------

class MockToolParser:
    def __init__(self, *args, **kwargs):
        pass


class MockReasoningParser:
    def __init__(self, *args, **kwargs):
        pass


@dataclass
class MockDeltaMessage:
    content: Optional[str] = None
    reasoning: Optional[str] = None
    tool_calls: Optional[List[Any]] = None


@dataclass
class MockDeltaFunctionCall:
    name: Optional[str] = None
    arguments: Optional[str] = None


@dataclass
class MockDeltaToolCall:
    id: Optional[str] = None
    type: Optional[str] = None
    index: Optional[int] = None
    function: Optional[Any] = None


@dataclass
class MockExtractedToolCallInformation:
    tools_called: bool = False
    tool_calls: List[Any] = field(default_factory=list)
    content: Optional[str] = None


@dataclass
class MockFunctionCall:
    name: str = ""
    arguments: str = ""


@dataclass
class MockToolCall:
    id: str = ""
    function: Optional[Any] = None
    type: str = "function"


class MockChatCompletionRequest:
    pass


class MockResponsesRequest:
    pass


# ---------------------------------------------------------------------------
# Build per-module mocks
# ---------------------------------------------------------------------------

# vllm top-level
vllm_mock = MagicMock()
vllm_mock.ModelRegistry = MagicMock()
vllm_mock.ModelRegistry.get_supported_archs.return_value = []

# vllm.entrypoints.openai.protocol  — real dataclasses so they're constructable
protocol_mock = MagicMock()
protocol_mock.ChatCompletionRequest = MockChatCompletionRequest
protocol_mock.ResponsesRequest = MockResponsesRequest
protocol_mock.DeltaMessage = MockDeltaMessage
protocol_mock.DeltaFunctionCall = MockDeltaFunctionCall
protocol_mock.DeltaToolCall = MockDeltaToolCall
protocol_mock.ExtractedToolCallInformation = MockExtractedToolCallInformation
protocol_mock.ToolCall = MockToolCall
protocol_mock.FunctionCall = MockFunctionCall

# vllm.entrypoints.openai.tool_parsers.abstract_tool_parser
abstract_tool_parser_mock = MagicMock()
abstract_tool_parser_mock.ToolParser = MockToolParser

# vllm.entrypoints.openai.tool_parsers  (package-level attr)
tool_parsers_pkg_mock = MagicMock()
tool_parsers_pkg_mock.abstract_tool_parser = abstract_tool_parser_mock

# vllm.reasoning
reasoning_mock = MagicMock()
reasoning_mock.ReasoningParser = MockReasoningParser
reasoning_mock.ReasoningParserManager = MagicMock()

# vllm.logger
logger_mock = MagicMock()
logger_mock.init_logger = lambda name: logging.getLogger(name)

# ---------------------------------------------------------------------------
# Register all mocks into sys.modules (setdefault so tests can override)
# ---------------------------------------------------------------------------

sys.modules.setdefault("vllm", vllm_mock)
sys.modules.setdefault("vllm.model_executor", MagicMock())
sys.modules.setdefault("vllm.model_executor.models", MagicMock())
sys.modules.setdefault("vllm.model_executor.layers", MagicMock())
sys.modules.setdefault("vllm.model_executor.layers.activation", MagicMock())
sys.modules.setdefault("vllm.model_executor.layers.linear", MagicMock())
sys.modules.setdefault("vllm.model_executor.layers.rotary_embedding", MagicMock())
sys.modules.setdefault("vllm.model_executor.layers.vocab_parallel_embedding", MagicMock())
sys.modules.setdefault("vllm.model_executor.layers.quantization", MagicMock())
sys.modules.setdefault("vllm.model_executor.layers.logits_processor", MagicMock())
sys.modules.setdefault("vllm.model_executor.layers.sampler", MagicMock())
sys.modules.setdefault("vllm.distributed", MagicMock())
sys.modules.setdefault("vllm.config", MagicMock())
sys.modules.setdefault("vllm.sequence", MagicMock())
sys.modules.setdefault("vllm.attention", MagicMock())
sys.modules.setdefault("vllm.reasoning", reasoning_mock)
sys.modules.setdefault("vllm.logger", logger_mock)
sys.modules.setdefault("vllm.entrypoints", MagicMock())
sys.modules.setdefault("vllm.entrypoints.openai", MagicMock())
sys.modules.setdefault("vllm.entrypoints.openai.protocol", protocol_mock)
sys.modules.setdefault("vllm.entrypoints.openai.tool_parsers", tool_parsers_pkg_mock)
sys.modules.setdefault(
    "vllm.entrypoints.openai.tool_parsers.abstract_tool_parser",
    abstract_tool_parser_mock,
)
sys.modules.setdefault("torch", MagicMock())
sys.modules.setdefault("torch.nn", MagicMock())
