"""Tests for vllm_solar_plugin.register()."""
import sys
from unittest.mock import MagicMock


def _make_mocks(already_registered: bool = False):
    mock_registry = MagicMock()
    mock_registry.get_supported_archs.return_value = (
        ["SolarOpenForCausalLM"] if already_registered else []
    )
    sys.modules["vllm"].ModelRegistry = mock_registry

    mock_reasoning_mgr = MagicMock()
    sys.modules["vllm.reasoning"].ReasoningParserManager = mock_reasoning_mgr

    return mock_registry, mock_reasoning_mgr


def test_register_calls_model_registry():
    mock_registry, mock_reasoning_mgr = _make_mocks(already_registered=False)

    from vllm_solar_plugin import register
    register()

    mock_registry.register_model.assert_called_once_with(
        "SolarOpenForCausalLM",
        "vllm_solar_plugin.models.solar_open:SolarOpenForCausalLM",
    )


def test_register_calls_reasoning_parser_manager():
    mock_registry, mock_reasoning_mgr = _make_mocks(already_registered=False)

    from vllm_solar_plugin import register
    register()

    mock_reasoning_mgr.register_lazy_module.assert_called_once_with(
        name="solar_open",
        module_path="vllm_solar_plugin.reasoning_parser",
        class_name="SolarOpenReasoningParser",
    )


def test_register_idempotent():
    """Already-registered arch must not trigger a second register_model call."""
    mock_registry, _ = _make_mocks(already_registered=True)

    from vllm_solar_plugin import register
    register()

    mock_registry.register_model.assert_not_called()
