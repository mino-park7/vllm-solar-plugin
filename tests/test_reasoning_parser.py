"""Test SolarOpenReasoningParser import and interface."""


def test_reasoning_parser_importable():
    from vllm_solar_plugin.reasoning_parser import SolarOpenReasoningParser
    assert SolarOpenReasoningParser is not None
    assert isinstance(SolarOpenReasoningParser, type), (
        f"Expected a class, got {type(SolarOpenReasoningParser)}"
    )


def test_reasoning_parser_has_extract_reasoning():
    from vllm_solar_plugin.reasoning_parser import SolarOpenReasoningParser
    assert hasattr(SolarOpenReasoningParser, "extract_reasoning"), (
        "SolarOpenReasoningParser missing extract_reasoning method"
    )


def test_reasoning_parser_has_extract_reasoning_streaming():
    from vllm_solar_plugin.reasoning_parser import SolarOpenReasoningParser
    assert hasattr(SolarOpenReasoningParser, "extract_reasoning_streaming"), (
        "SolarOpenReasoningParser missing extract_reasoning_streaming method"
    )
