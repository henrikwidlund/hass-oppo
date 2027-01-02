"""Checks that the translation, service, manifest and code lists agree."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from custom_components.oppo_udp.config_flow import _SSDP_MODEL_MAP
from custom_components.oppo_udp.media_player import _ENTITY_SERVICES
import yaml

COMPONENT = Path(__file__).parent.parent / "custom_components" / "oppo_udp"


def load_json(name: str) -> dict[str, Any]:
    """Load a JSON file of the integration."""
    return json.loads((COMPONENT / name).read_text(encoding="utf-8"))


def test_english_translation_equals_strings() -> None:
    """translations/en.json is a copy of strings.json."""
    assert load_json("translations/en.json") == load_json("strings.json")


def test_config_flow_keys_have_strings() -> None:
    """Each error and abort reason that config_flow.py uses has a string in strings.json."""
    source = (COMPONENT / "config_flow.py").read_text(encoding="utf-8")
    errors = set(re.findall(r'(?:"base"|CONF_[A-Z]+): "(\w+)"', source))
    # Reasons given in the code, and the reasons of the Home Assistant helpers
    # that use the translations of the integration.
    aborts = set(re.findall(r'reason="(\w+)"', source))
    if "_abort_if_unique_id_configured()" in source:
        aborts.add("already_configured")
    # A second flow with the same unique ID aborts with this reason. Home
    # Assistant 2026.12 raises it with the translation domain
    # "homeassistant", so its own string is shown. The integration string is
    # kept for cores that look the reason up in the integration translations.
    if "async_set_unique_id(" in source:
        aborts.add("already_in_progress")
    # The default reason of a saved reconfigure. The same rule as above:
    # 2026.12 uses the "homeassistant" domain for it, and the integration
    # string is kept for other cores.
    if "async_update_reload_and_abort(" in source:
        aborts.add("reconfigure_successful")
    assert errors
    assert aborts
    config = load_json("strings.json")["config"]
    assert errors <= set(config["error"])
    assert aborts <= set(config["abort"])


def test_config_flow_steps_have_strings() -> None:
    """Each form step of config_flow.py has a step method and a string in strings.json, and no string is unused."""
    source = (COMPONENT / "config_flow.py").read_text(encoding="utf-8")
    form_steps = set(re.findall(r'step_id="(\w+)"', source))
    assert form_steps
    assert form_steps <= set(re.findall(r"async def async_step_(\w+)\(", source))
    assert form_steps == set(load_json("strings.json")["config"]["step"])


def test_ssdp_matchers_equal_model_map() -> None:
    """The SSDP matchers of manifest.json name the models that ``async_step_ssdp`` knows, each once."""
    matchers: list[dict[str, str]] = load_json("manifest.json")["ssdp"]
    assert all(matcher == {"manufacturer": "OPPO", "modelName": matcher["modelName"]} for matcher in matchers)
    names = [matcher["modelName"] for matcher in matchers]
    assert len(names) == len(set(names))
    assert set(names) == set(_SSDP_MODEL_MAP)


def test_service_lists_agree() -> None:
    """services.yaml, the registered entity services and the service strings name the same services."""
    services_yaml: dict[str, Any] = yaml.safe_load((COMPONENT / "services.yaml").read_text(encoding="utf-8"))
    registered = [name for name, _ in _ENTITY_SERVICES]
    assert len(registered) == len(set(registered))
    assert set(services_yaml) == set(registered)
    assert set(load_json("strings.json")["services"]) == set(registered)
