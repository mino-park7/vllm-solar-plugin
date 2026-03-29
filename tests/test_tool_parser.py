"""Test SolarOpenToolParser import and interface."""


def test_tool_parser_importable():
    from vllm_solar_plugin.tool_parser import SolarOpenToolParser
    assert SolarOpenToolParser is not None
    assert isinstance(SolarOpenToolParser, type), (
        f"Expected a class, got {type(SolarOpenToolParser)}"
    )


def test_tool_parser_has_extract_tool_calls():
    from vllm_solar_plugin.tool_parser import SolarOpenToolParser
    assert hasattr(SolarOpenToolParser, "extract_tool_calls"), (
        "SolarOpenToolParser missing extract_tool_calls method"
    )


def test_tool_parser_has_extract_tool_calls_streaming():
    from vllm_solar_plugin.tool_parser import SolarOpenToolParser
    assert hasattr(SolarOpenToolParser, "extract_tool_calls_streaming"), (
        "SolarOpenToolParser missing extract_tool_calls_streaming method"
    )
