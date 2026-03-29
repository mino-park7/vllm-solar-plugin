"""Tests for SolarOpenToolParser (pure string logic — no real vllm needed)."""
import json
import pytest


def _make_parser():
    """Instantiate SolarOpenToolParser bypassing __init__ (no tokenizer needed)."""
    from vllm_solar_plugin.tool_parser import SolarOpenToolParser
    return SolarOpenToolParser.__new__(SolarOpenToolParser)


# ---------------------------------------------------------------------------
# Import / interface tests
# ---------------------------------------------------------------------------

def test_tool_parser_import():
    from vllm_solar_plugin.tool_parser import SolarOpenToolParser
    assert SolarOpenToolParser is not None


def test_tool_parser_has_extract_methods():
    from vllm_solar_plugin.tool_parser import SolarOpenToolParser
    assert hasattr(SolarOpenToolParser, "extract_tool_calls")
    assert hasattr(SolarOpenToolParser, "extract_tool_calls_streaming")


# ---------------------------------------------------------------------------
# _parse_content
# ---------------------------------------------------------------------------

def test_parse_content_flush_marker():
    p = _make_parser()
    assert p._parse_content("hello<|flush|>rest") == "hello"


def test_parse_content_end_marker():
    p = _make_parser()
    assert p._parse_content("hello<|end|>rest") == "hello"


def test_parse_content_first_marker_wins():
    p = _make_parser()
    # flush comes first
    assert p._parse_content("a<|flush|>b<|end|>c") == "a"
    # end comes first
    assert p._parse_content("a<|end|>b<|flush|>c") == "a"


def test_parse_content_no_marker_returns_none():
    p = _make_parser()
    assert p._parse_content("plain text with no markers") is None


def test_parse_content_empty_before_marker():
    p = _make_parser()
    assert p._parse_content("<|flush|>after") == ""


# ---------------------------------------------------------------------------
# _parse_tool_call_args
# ---------------------------------------------------------------------------

def test_parse_tool_call_args_valid_json():
    p = _make_parser()
    result = p._parse_tool_call_args('{"a": 1, "b": "hello"}')
    data = json.loads(result)
    assert data == {"a": 1, "b": "hello"}


def test_parse_tool_call_args_json5():
    p = _make_parser()
    result = p._parse_tool_call_args("{a: 1, b: 'hello'}")
    data = json.loads(result)
    assert data["a"] == 1
    assert data["b"] == "hello"


def test_parse_tool_call_args_python_literal():
    p = _make_parser()
    result = p._parse_tool_call_args("{'key': True}")
    data = json.loads(result)
    assert data["key"] is True


def test_parse_tool_call_args_fallback_string():
    p = _make_parser()
    garbage = "not valid json at all !!!"
    result = p._parse_tool_call_args(garbage)
    assert result == garbage


# ---------------------------------------------------------------------------
# _parse_tool_calls
# ---------------------------------------------------------------------------

_SINGLE_TOOL_CALL = (
    "<|tool_call:begin|>id001"
    "<|tool_call:name|>my_func"
    "<|tool_call:args|>{\"x\": 1}"
    "<|tool_call:end|>"
)

_TWO_TOOL_CALLS = (
    "<|tool_call:begin|>id001<|tool_call:name|>func_a<|tool_call:args|>{\"n\": 1}<|tool_call:end|>"
    "<|tool_call:begin|>id002<|tool_call:name|>func_b<|tool_call:args|>{\"n\": 2}<|tool_call:end|>"
)


def test_parse_tool_calls_single():
    p = _make_parser()
    calls = p._parse_tool_calls(_SINGLE_TOOL_CALL)
    assert len(calls) == 1
    assert calls[0].id == "id001"
    assert calls[0].function.name == "my_func"
    assert json.loads(calls[0].function.arguments) == {"x": 1}


def test_parse_tool_calls_two():
    p = _make_parser()
    calls = p._parse_tool_calls(_TWO_TOOL_CALLS)
    assert len(calls) == 2
    assert calls[0].function.name == "func_a"
    assert calls[1].function.name == "func_b"


def test_parse_tool_calls_empty():
    p = _make_parser()
    assert p._parse_tool_calls("no tool calls here") == []


def test_parse_tool_calls_with_wrapper_tags():
    p = _make_parser()
    text = "<|tool_calls|>" + _SINGLE_TOOL_CALL + "<|calls|>"
    calls = p._parse_tool_calls(text)
    assert len(calls) == 1


def test_parse_tool_calls_stops_at_calls_tag():
    """Tool calls after <|calls|> are ignored."""
    p = _make_parser()
    text = _SINGLE_TOOL_CALL + "<|calls|>" + _SINGLE_TOOL_CALL
    calls = p._parse_tool_calls(text)
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# extract_tool_calls (full integration of _parse_text)
# ---------------------------------------------------------------------------

def test_extract_tool_calls_no_tools():
    p = _make_parser()
    result = p.extract_tool_calls("hello<|end|>", None)
    assert result.tools_called is False
    assert result.tool_calls == []
    assert result.content == "hello"


def test_extract_tool_calls_with_tool():
    p = _make_parser()
    text = "pre<|flush|><|tool_calls|>" + _SINGLE_TOOL_CALL + "<|calls|>"
    result = p.extract_tool_calls(text, None)
    assert result.tools_called is True
    assert len(result.tool_calls) == 1
    assert result.content == "pre"


def test_extract_tool_calls_content_none_when_no_marker():
    p = _make_parser()
    result = p.extract_tool_calls(_SINGLE_TOOL_CALL, None)
    assert result.content is None


# ---------------------------------------------------------------------------
# ToolCallID
# ---------------------------------------------------------------------------

def test_tool_call_id_random():
    from vllm_solar_plugin.tool_parser import ToolCallID
    tid = ToolCallID.random(validation=True)
    s = tid.to_string()
    assert len(s) == 10
    assert s.isalnum()
    assert s == s.lower()


def test_tool_call_id_str():
    from vllm_solar_plugin.tool_parser import ToolCallID
    tid = ToolCallID("abc1234567")
    assert str(tid) == "abc1234567"
