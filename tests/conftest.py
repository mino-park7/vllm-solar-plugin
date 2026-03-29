"""
Inject mock vLLM modules so tests run without installing vLLM.
All sys.modules entries must be set BEFORE any vllm_solar_plugin imports.

Key design decision: base classes (ToolParser, ReasoningParser) must be
*real Python classes*, not MagicMock instances. Using a MagicMock as a base
class causes Python to invoke __mro_entries__ which corrupts the subclass
definition, making the subclass itself appear as a MagicMock.
"""
import sys
from unittest.mock import MagicMock


# ── Stub base classes (must be real classes for proper inheritance) ───────────
class _StubToolParser:
    """Minimal ToolParser stub."""
    def __init__(self, *args, **kwargs):
        pass


class _StubReasoningParser:
    """Minimal ReasoningParser stub."""
    def __init__(self, *args, **kwargs):
        pass


# ── vllm.logger ───────────────────────────────────────────────────────────────
_logger_mock = MagicMock()
_logger_mock.init_logger = MagicMock(return_value=MagicMock())

# ── vllm.entrypoints.openai.protocol ─────────────────────────────────────────
_protocol_mock = MagicMock()
for _attr in (
    "ChatCompletionRequest", "ResponsesRequest", "DeltaMessage",
    "DeltaFunctionCall", "DeltaToolCall", "ExtractedToolCallInformation",
    "ToolCall", "FunctionCall",
):
    setattr(_protocol_mock, _attr, MagicMock())

# ── vllm.entrypoints.openai.tool_parsers.abstract_tool_parser ────────────────
_abstract_parser_mock = MagicMock()
_abstract_parser_mock.ToolParser = _StubToolParser
_abstract_parser_mock.ToolParserManager = MagicMock()

_tool_parsers_mock = MagicMock()
_tool_parsers_mock.abstract_tool_parser = _abstract_parser_mock

# ── vllm.entrypoints.openai ───────────────────────────────────────────────────
_openai_mock = MagicMock()
_openai_mock.protocol = _protocol_mock
_openai_mock.tool_parsers = _tool_parsers_mock

# ── vllm.reasoning ────────────────────────────────────────────────────────────
_reasoning_mock = MagicMock()
_reasoning_mock.ReasoningParser = _StubReasoningParser
_reasoning_mock.ReasoningParserManager = MagicMock()

# ── vllm (root) ───────────────────────────────────────────────────────────────
vllm_mock = MagicMock()
vllm_mock.ModelRegistry = MagicMock()
vllm_mock.ModelRegistry.get_supported_archs.return_value = []
vllm_mock.logger = _logger_mock
vllm_mock.reasoning = _reasoning_mock
vllm_mock.entrypoints = MagicMock()
vllm_mock.entrypoints.openai = _openai_mock

# ── Register everything in sys.modules ────────────────────────────────────────
_mocks = {
    "vllm": vllm_mock,
    "vllm.logger": _logger_mock,
    "vllm.model_executor": MagicMock(),
    "vllm.model_executor.models": MagicMock(),
    "vllm.model_executor.models.interfaces": MagicMock(),
    "vllm.model_executor.layers": MagicMock(),
    "vllm.model_executor.layers.activation": MagicMock(),
    "vllm.model_executor.layers.linear": MagicMock(),
    "vllm.model_executor.layers.rotary_embedding": MagicMock(),
    "vllm.model_executor.layers.vocab_parallel_embedding": MagicMock(),
    "vllm.model_executor.layers.quantization": MagicMock(),
    "vllm.model_executor.layers.logits_processor": MagicMock(),
    "vllm.model_executor.layers.sampler": MagicMock(),
    "vllm.model_executor.layers.pooling_functions": MagicMock(),
    "vllm.model_executor.layers.moe": MagicMock(),
    "vllm.model_executor.layers.moe.fused_moe": MagicMock(),
    "vllm.distributed": MagicMock(),
    "vllm.distributed.parallel_state": MagicMock(),
    "vllm.config": MagicMock(),
    "vllm.sequence": MagicMock(),
    "vllm.attention": MagicMock(),
    "vllm.attention.backends": MagicMock(),
    "vllm.attention.backends.abstract": MagicMock(),
    "vllm.reasoning": _reasoning_mock,
    "vllm.entrypoints": MagicMock(),
    "vllm.entrypoints.openai": _openai_mock,
    "vllm.entrypoints.openai.protocol": _protocol_mock,
    "vllm.entrypoints.openai.tool_parsers": _tool_parsers_mock,
    "vllm.entrypoints.openai.tool_parsers.abstract_tool_parser": _abstract_parser_mock,
    "vllm.outputs": MagicMock(),
    "vllm.sampling_params": MagicMock(),
    "torch": MagicMock(),
    "torch.nn": MagicMock(),
    "torch.nn.functional": MagicMock(),
    "pyjson5": MagicMock(),
}

for mod_name, mock in _mocks.items():
    sys.modules[mod_name] = mock
