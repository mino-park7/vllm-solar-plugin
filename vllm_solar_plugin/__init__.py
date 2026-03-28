# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 Upstage Corp.
"""vLLM plugin for Solar Open model (Upstage).

This package registers the SolarOpenForCausalLM model, reasoning parser,
and tool parser into vLLM's plugin system via the entry point:
    vllm.general_plugins = solar_open -> vllm_solar_plugin:register
"""

from __future__ import annotations


def register() -> None:
    """Entry point called by vLLM's plugin loader at startup.

    Registers:
      - SolarOpenForCausalLM into ModelRegistry (lazy, avoids import overhead
        when the model is not used)
      - SolarOpenReasoningParser into ReasoningParserManager
    """
    from vllm import ModelRegistry

    if "SolarOpenForCausalLM" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(
            "SolarOpenForCausalLM",
            "vllm_solar_plugin.models.solar_open:SolarOpenForCausalLM",
        )

    # ReasoningParserManager uses a lazy-module registry; the parser class is
    # imported only when --reasoning-parser solar_open is requested.
    from vllm.reasoning import ReasoningParserManager

    ReasoningParserManager.register_lazy_module(
        name="solar_open",
        module_path="vllm_solar_plugin.reasoning_parser",
        class_name="SolarOpenReasoningParser",
    )
