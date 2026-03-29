"""Tests for the vllm.general_plugins entry point registration."""


def test_entry_point_registered():
    from importlib.metadata import entry_points

    eps = entry_points(group="vllm.general_plugins")
    names = [ep.name for ep in eps]
    assert "solar_open" in names, f"solar_open not in {names}"


def test_entry_point_loads():
    from importlib.metadata import entry_points

    eps = entry_points(group="vllm.general_plugins")
    solar_ep = next(ep for ep in eps if ep.name == "solar_open")
    func = solar_ep.load()
    assert callable(func)
