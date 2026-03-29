"""Test that the vllm.general_plugins entry point is correctly registered."""
import pytest


def test_entry_point_group_exists():
    """solar_open entry point must appear in vllm.general_plugins."""
    from importlib.metadata import entry_points
    eps = entry_points(group="vllm.general_plugins")
    names = [ep.name for ep in eps]
    assert "solar_open" in names, (
        f"'solar_open' not found in vllm.general_plugins. Found: {names}"
    )


def test_entry_point_value():
    """Entry point must point to vllm_solar_plugin:register."""
    from importlib.metadata import entry_points
    eps = entry_points(group="vllm.general_plugins")
    solar_ep = next((ep for ep in eps if ep.name == "solar_open"), None)
    assert solar_ep is not None
    assert solar_ep.value == "vllm_solar_plugin:register", (
        f"Unexpected value: {solar_ep.value}"
    )


def test_entry_point_loadable():
    """Entry point must be loadable and return a callable."""
    from importlib.metadata import entry_points
    eps = entry_points(group="vllm.general_plugins")
    solar_ep = next(ep for ep in eps if ep.name == "solar_open")
    func = solar_ep.load()
    assert callable(func), f"Entry point loaded {type(func)}, expected callable"
