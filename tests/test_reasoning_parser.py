"""Tests for SolarOpenReasoningParser (pure string logic — no real vllm needed)."""
import pytest


def _make_parser():
    """Instantiate SolarOpenReasoningParser without needing a real tokenizer."""
    from vllm_solar_plugin.reasoning_parser import SolarOpenReasoningParser
    return SolarOpenReasoningParser.__new__(SolarOpenReasoningParser)


# ---------------------------------------------------------------------------
# Import / interface tests
# ---------------------------------------------------------------------------

def test_reasoning_parser_import():
    from vllm_solar_plugin.reasoning_parser import SolarOpenReasoningParser
    assert SolarOpenReasoningParser is not None


def test_reasoning_parser_has_required_methods():
    from vllm_solar_plugin.reasoning_parser import SolarOpenReasoningParser
    assert hasattr(SolarOpenReasoningParser, "extract_reasoning")
    assert hasattr(SolarOpenReasoningParser, "extract_reasoning_streaming")


# ---------------------------------------------------------------------------
# _parse_reasoning
# ---------------------------------------------------------------------------

def test_parse_reasoning_basic():
    p = _make_parser()
    assert p._parse_reasoning("<|think|>thinking...<|end|>content") == "thinking..."


def test_parse_reasoning_no_think_tag():
    p = _make_parser()
    assert p._parse_reasoning("no think tag here") is None


def test_parse_reasoning_empty_block():
    p = _make_parser()
    assert p._parse_reasoning("<|think|><|end|>") == ""


def test_parse_reasoning_multiline():
    p = _make_parser()
    text = "<|think|>line1\nline2\nline3<|end|><|content|>answer"
    assert p._parse_reasoning(text) == "line1\nline2\nline3"


def test_parse_reasoning_truncated_no_end_tag():
    """When max_tokens is hit before <|end|>, reasoning is still returned."""
    p = _make_parser()
    result = p._parse_reasoning("<|think|>partial reasoning")
    assert result == "partial reasoning"


def test_parse_reasoning_truncated_with_content_phase():
    """If content phase started without <|end|>, reasoning is None."""
    p = _make_parser()
    result = p._parse_reasoning("<|think|>thinking<|content|>content")
    assert result is None


# ---------------------------------------------------------------------------
# _parse_content_or_calls
# ---------------------------------------------------------------------------

def test_parse_content_or_calls_content_tag():
    p = _make_parser()
    assert p._parse_content_or_calls("<|content|>hello world") == "hello world"


def test_parse_content_or_calls_tool_calls_tag():
    p = _make_parser()
    assert p._parse_content_or_calls("<|tool_calls|>tool_data") == "tool_data"


def test_parse_content_or_calls_content_wins_over_tool_calls():
    """<|content|> takes precedence when it appears first."""
    p = _make_parser()
    result = p._parse_content_or_calls("<|content|>ans<|tool_calls|>tools")
    assert result == "ans<|tool_calls|>tools"


def test_parse_content_or_calls_no_tag():
    p = _make_parser()
    assert p._parse_content_or_calls("no tags here") is None


def test_parse_content_or_calls_empty_after_tag():
    p = _make_parser()
    assert p._parse_content_or_calls("<|content|>") == ""


# ---------------------------------------------------------------------------
# _has_content_phase helpers
# ---------------------------------------------------------------------------

def test_has_content_tag():
    p = _make_parser()
    assert p._has_content_tag("<|content|>text") is True
    assert p._has_content_tag("no tag") is False


def test_has_tool_calls_tag():
    p = _make_parser()
    assert p._has_tool_calls_tag("<|tool_calls|>data") is True
    assert p._has_tool_calls_tag("no tag") is False


def test_has_content_phase():
    p = _make_parser()
    assert p._has_content_phase("<|content|>") is True
    assert p._has_content_phase("<|tool_calls|>") is True
    assert p._has_content_phase("plain") is False


# ---------------------------------------------------------------------------
# _parse_reasoning_prefix
# ---------------------------------------------------------------------------

def test_parse_reasoning_prefix_basic():
    p = _make_parser()
    assert p._parse_reasoning_prefix("<|think|>thinking<|end|>") == "thinking"


def test_parse_reasoning_prefix_no_think():
    p = _make_parser()
    assert p._parse_reasoning_prefix("no think tag") is None


def test_parse_reasoning_prefix_stops_at_content():
    p = _make_parser()
    assert p._parse_reasoning_prefix("<|think|>abc<|content|>xyz") == "abc"


def test_parse_reasoning_prefix_stops_at_tool_calls():
    p = _make_parser()
    assert p._parse_reasoning_prefix("<|think|>abc<|tool_calls|>xyz") == "abc"


# ---------------------------------------------------------------------------
# extract_reasoning (end-to-end)
# ---------------------------------------------------------------------------

def test_extract_reasoning_full():
    p = _make_parser()
    text = "<|think|>my reasoning<|end|><|content|>my answer"
    r, c = p.extract_reasoning(text, None)
    assert r == "my reasoning"
    assert c == "my answer"


def test_extract_reasoning_tool_calls_path():
    p = _make_parser()
    text = "<|think|>thinking<|end|><|tool_calls|>call_data"
    r, c = p.extract_reasoning(text, None)
    assert r == "thinking"
    assert c == "call_data"


def test_extract_reasoning_json_fallback():
    p = _make_parser()
    text = '{"foo": "bar"}'
    r, c = p.extract_reasoning(text, None)
    assert c == text


def test_extract_reasoning_json_array_fallback():
    p = _make_parser()
    text = '[{"name": "func"}]'
    r, c = p.extract_reasoning(text, None)
    assert c == text


def test_extract_reasoning_no_tags_plain_text():
    p = _make_parser()
    r, c = p.extract_reasoning("plain text", None)
    # No markers: both reasoning and content are empty strings
    assert r == ""
    assert c == ""


# ---------------------------------------------------------------------------
# extract_reasoning_streaming
# ---------------------------------------------------------------------------

def test_streaming_emits_content_tag_transition():
    """When <|content|> first appears, emit DeltaMessage(content='')."""
    p = _make_parser()
    result = p.extract_reasoning_streaming(
        previous_text="<|think|>thinking<|end|>",
        current_text="<|think|>thinking<|end|><|content|>",
        delta_text="<|content|>",
        previous_token_ids=[],
        current_token_ids=[],
        delta_token_ids=[],
    )
    assert result is not None
    assert result.content == ""


def test_streaming_emits_content_delta():
    """After content phase started, new content characters are emitted."""
    p = _make_parser()
    result = p.extract_reasoning_streaming(
        previous_text="<|think|>thinking<|end|><|content|>",
        current_text="<|think|>thinking<|end|><|content|>ans",
        delta_text="ans",
        previous_token_ids=[],
        current_token_ids=[],
        delta_token_ids=[],
    )
    assert result is not None
    assert result.content == "ans"


def test_streaming_emits_reasoning_delta():
    """Within reasoning phase, deltas are emitted as reasoning."""
    p = _make_parser()
    result = p.extract_reasoning_streaming(
        previous_text="<|think|>abc",
        current_text="<|think|>abcdef",
        delta_text="def",
        previous_token_ids=[],
        current_token_ids=[],
        delta_token_ids=[],
    )
    assert result is not None
    assert result.reasoning == "def"


def test_streaming_returns_none_for_boundary_token():
    """The <|think|> tag itself should not produce a delta."""
    p = _make_parser()
    result = p.extract_reasoning_streaming(
        previous_text="",
        current_text="<|think|>",
        delta_text="<|think|>",
        previous_token_ids=[],
        current_token_ids=[],
        delta_token_ids=[],
    )
    assert result is None


def test_streaming_raw_json_before_think():
    """If no think tag and text looks like JSON, emit as content."""
    p = _make_parser()
    result = p.extract_reasoning_streaming(
        previous_text="",
        current_text="{",
        delta_text="{",
        previous_token_ids=[],
        current_token_ids=[],
        delta_token_ids=[],
    )
    assert result is not None
    assert result.content == "{"
