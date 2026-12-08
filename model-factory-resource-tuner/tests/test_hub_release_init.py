"""hub_release.py authenticates with FLYTE_API_KEY when it is set (CI), and from the config otherwise.

``flyte.init_from_config`` ignores FLYTE_API_KEY (only the CLI reads it), so in CI the script fell
back to the browser login and hung (hub-release run 48168708990).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import flyte
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(monkeypatch, api_key: str | None) -> list[tuple[str, dict]]:
    calls: list[tuple[str, dict]] = []
    monkeypatch.setattr(flyte, "init_from_config", lambda *a, **k: calls.append(("config", {"args": a, **k})))
    monkeypatch.setattr(flyte, "init_from_api_key", lambda *a, **k: calls.append(("api_key", k)))
    if api_key is None:
        monkeypatch.delenv("FLYTE_API_KEY", raising=False)
    else:
        monkeypatch.setenv("FLYTE_API_KEY", api_key)
    monkeypatch.chdir(ROOT)
    spec = importlib.util.spec_from_file_location("hub_release_under_test", ROOT / "hub_release.py")
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    return calls


def test_api_key_in_env_skips_the_browser_login(monkeypatch):
    calls = _load(monkeypatch, "not-a-real-key")
    assert calls == [("api_key", {"project": "resource-tuner-model-factory", "domain": "development",
                                  "image_builder": "remote"})]


@pytest.mark.parametrize("key", [None, ""])
def test_without_api_key_uses_the_config(monkeypatch, key):
    calls = _load(monkeypatch, key)
    assert calls == [("config", {"args": (".flyte/config.yaml",)})]
