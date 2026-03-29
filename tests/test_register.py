"""Test register() function behaviour."""
import sys
from unittest.mock import MagicMock, call
import pytest


def _fresh_registry(already_registered=False):
    """Return a fresh ModelRegistry mock."""
    registry = MagicMock()
    registry.get_supported_archs.return_value = (
        ["SolarOpenForCausalLM"] if already_registered else []
    )
    sys.modules["vllm"].ModelRegistry = registry
    return registry


def test_register_adds_model_to_registry():
    """register() must call ModelRegistry.register_model for SolarOpenForCausalLM."""
    registry = _fresh_registry(already_registered=False)
    # Force reimport so register() picks up the fresh mock
    import importlib
    import vllm_solar_plugin
    importlib.reload(vllm_solar_plugin)

    vllm_solar_plugin.register()

    registry.register_model.assert_called_once_with(
        "SolarOpenForCausalLM",
        "vllm_solar_plugin.models.solar_open:SolarOpenForCausalLM",
    )


def test_register_skips_if_already_registered():
    """register() must NOT call register_model when model is already present."""
    registry = _fresh_registry(already_registered=True)

    import importlib
    import vllm_solar_plugin
    importlib.reload(vllm_solar_plugin)

    vllm_solar_plugin.register()

    registry.register_model.assert_not_called()


def test_register_calls_reasoning_parser_manager():
    """register() must register the reasoning parser via ReasoningParserManager."""
    _fresh_registry(already_registered=False)

    reasoning_mock = MagicMock()
    sys.modules["vllm.reasoning"] = reasoning_mock
    sys.modules["vllm"].reasoning = reasoning_mock

    import importlib
    import vllm_solar_plugin
    importlib.reload(vllm_solar_plugin)

    vllm_solar_plugin.register()

    reasoning_mock.ReasoningParserManager.register_lazy_module.assert_called_once_with(
        name="solar_open",
        module_path="vllm_solar_plugin.reasoning_parser",
        class_name="SolarOpenReasoningParser",
    )
